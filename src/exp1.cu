#include <algorithm>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../include/benchmark.h"
#include "../include/data_loader.h"
#include "../include/verify.h"
#include "../include/wrappers/msm/arkworks.h"
#include "../include/wrappers/msm/bellperson.h"
#include "../include/wrappers/msm/icicle.h"
#include "../include/wrappers/msm/sppark.cuh"
#include "../include/wrappers/ntt/arkworks.h"
#include "../include/wrappers/ntt/bellperson.h"
#include "../include/wrappers/ntt/icicle.h"
#include "../include/wrappers/ntt/sppark.cuh"

#if defined(YUKI_ENABLE_CUZK)
#include "../include/wrappers/msm/cuzk.cuh"
#endif

#include "icicle/runtime.h"

static void init_icicle() {
  if (icicle_load_backend_from_env_or_default() != eIcicleError::SUCCESS) {
#ifdef BACKEND_BUILD_DIR
    icicle_load_backend(BACKEND_BUILD_DIR, true);
#endif
  }
  ICICLE_CHECK(icicle_set_device(icicle::Device{"CUDA", 0}));
}

struct RunOptions {
  bool verify_mode = false;
  std::vector<size_t> scales{20, 21, 22, 23, 24, 25, 26};
  std::string data_dir = "../data_gen/data";
  std::string csv_out;
  int runs = 5;
  int warmup = 1;
};

static std::string join_path(const std::string &dir, const std::string &file) {
  if (dir.empty())
    return file;
  if (dir.back() == '/')
    return dir + file;
  return dir + "/" + file;
}

static bool verify_msm_at_scale(size_t scale, size_t N,
                                const std::vector<Point> &bases,
                                const std::vector<Scalar> &scalars,
                                const std::string &data_dir) {
  std::cout << "\n--- MSM correctness @ 2^" << scale << " ---\n";

  auto bell = std::make_unique<BellpersonMSMWrapper>();
  bell->setup(bases.data(), scalars.data(), N);
  bell->run_msm();
  Point ref{};
  if (!bell->get_msm_result(ref)) {
    std::cerr << "Bellperson MSM did not produce a result\n";
    return false;
  }
  bell->cleanup();

  bool all_ok = true;
  auto check = [&](MSMWrapper &w, const char *name) {
    w.setup(bases.data(), scalars.data(), N);
    w.run_msm();
    Point got{};
    if (!w.get_msm_result(got)) {
      std::cerr << "[SKIP] " << name << " (no result export)\n";
      w.cleanup();
      return;
    }
    if (!compare_points(got, ref, name))
      all_ok = false;
    w.cleanup();
  };

  {
    IcicleMSMWrapper w;
    check(w, "Icicle");
  }
  {
    SpparkMSMWrapper w;
    check(w, "Sppark");
  }
#if defined(YUKI_ENABLE_CUZK)
  {
    CuZKMSMWrapper w;
    check(w, "cuZK");
  }
#endif
  {
    BellpersonMSMWrapper w;
    check(w, "Bellperson (repeat)");
  }
  {
    ArkworksMSMWrapper w;
    check(w, "Arkworks (CPU)");
  }

  // Optional arkworks reference file from data_gen --write-ref
  std::string ref_path =
      join_path(data_dir, "msm_ref_scale" + std::to_string(scale) + ".bin");
  FILE *f = fopen(ref_path.c_str(), "rb");
  if (f) {
    Point ark_ref{};
    if (fread(&ark_ref, sizeof(Point), 1, f) != 1) {
      std::cerr << "Failed to read arkworks MSM ref at scale " << scale
                << std::endl;
      fclose(f);
      return false;
    }
    fclose(f);
    if (!compare_points(ref, ark_ref, "Bellperson vs arkworks ref"))
      all_ok = false;
  }

  return all_ok;
}

static bool verify_ntt_at_scale(size_t scale, size_t N,
                                const std::vector<Scalar> &ntt_data,
                                const std::string &data_dir) {
  std::cout << "\n--- NTT correctness @ 2^" << scale << " ---\n";

  auto bell = std::make_unique<BellpersonNTTWrapper>();
  bell->setup(ntt_data.data(), N);
  bell->run_ntt();
  std::vector<Scalar> ref(N);
  if (!bell->get_ntt_result(ref.data(), N)) {
    std::cerr << "Bellperson NTT did not produce a result\n";
    return false;
  }
  bell->cleanup();

  bool all_ok = true;
  auto check = [&](NTTWrapper &w, const char *name) {
    w.setup(ntt_data.data(), N);
    w.run_ntt();
    std::vector<Scalar> got(N);
    if (!w.get_ntt_result(got.data(), N)) {
      std::cerr << "[SKIP] " << name << " (no result export)\n";
      w.cleanup();
      return;
    }
    if (!compare_scalars(got, ref, name))
      all_ok = false;
    w.cleanup();
  };

  {
    IcicleNTTWrapper w;
    check(w, "Icicle");
  }
  {
    SpparkNTTWrapper w;
    check(w, "Sppark");
  }
  {
    BellpersonNTTWrapper w;
    check(w, "Bellperson (repeat)");
  }
  {
    ArkworksNTTWrapper w;
    check(w, "Arkworks (CPU)");
  }

  std::string ref_path =
      join_path(data_dir, "ntt_ref_scale" + std::to_string(scale) + ".bin");
  FILE *f = fopen(ref_path.c_str(), "rb");
  if (f) {
    std::vector<Scalar> ark_ref(N);
    if (fread(ark_ref.data(), sizeof(Scalar), N, f) != N) {
      std::cerr << "Failed to read arkworks NTT ref at scale " << scale
                << std::endl;
      fclose(f);
      return false;
    }
    fclose(f);
    if (!compare_scalars(ref, ark_ref, "Bellperson vs arkworks ref"))
      all_ok = false;
  }

  return all_ok;
}

static double run_msm_benchmark(std::unique_ptr<MSMWrapper> wrapper,
                                const std::vector<Point> &bases,
                                const std::vector<Scalar> &scalars,
                                const RunOptions &opts, size_t scale, size_t N,
                                CsvWriter *csv) {
  wrapper->setup(bases.data(), scalars.data(), N);
  for (int i = 0; i < opts.warmup; ++i)
    wrapper->run_msm();
  std::vector<double> samples;
  samples.reserve(opts.runs);
  for (int i = 0; i < opts.runs; ++i)
    samples.push_back(wrapper->run_msm());
  const double med = median_ms(samples);

  std::cout << "Scale 2^" << scale << " | MSM | " << std::setw(25)
            << wrapper->get_name() << " | " << std::fixed << std::setprecision(3)
            << med << " ms (median)" << std::endl;
  if (csv)
    csv->append(scale, "MSM", wrapper->get_name(), med);

  wrapper->cleanup();
  return med;
}

static double run_ntt_benchmark(std::unique_ptr<NTTWrapper> wrapper,
                                const std::vector<Scalar> &data,
                                const RunOptions &opts, size_t scale, size_t N,
                                CsvWriter *csv) {
  wrapper->setup(data.data(), N);
  for (int i = 0; i < opts.warmup; ++i)
    wrapper->run_ntt();
  std::vector<double> samples;
  samples.reserve(opts.runs);
  for (int i = 0; i < opts.runs; ++i)
    samples.push_back(wrapper->run_ntt());
  const double med = median_ms(samples);

  std::cout << "Scale 2^" << scale << " | NTT | " << std::setw(25)
            << wrapper->get_name() << " | " << std::fixed << std::setprecision(3)
            << med << " ms (median)" << std::endl;
  if (csv)
    csv->append(scale, "NTT", wrapper->get_name(), med);

  wrapper->cleanup();
  return med;
}

static int run_verify_mode(const RunOptions &opts) {
  init_icicle();
  bool ok = true;
  for (size_t scale : opts.scales) {
    size_t N = 1ULL << scale;
    std::vector<Scalar> ntt_data;
    std::vector<Scalar> msm_scalars;
    std::vector<Point> msm_bases;
    try {
      ntt_data = DataLoader::load_scalars(
          join_path(opts.data_dir, "ntt_scalars_scale" + std::to_string(scale) + ".bin"),
          N);
      msm_scalars =
          DataLoader::load_scalars(
              join_path(opts.data_dir, "scalars_scale" + std::to_string(scale) + "_dense.bin"),
              N);
      msm_bases =
          DataLoader::load_bases(join_path(opts.data_dir, "bases_scale" + std::to_string(scale) + ".bin"), N);
    } catch (const std::exception &e) {
      std::cerr << "Skip scale " << scale << ": " << e.what() << std::endl;
      continue;
    }
    ok &= verify_ntt_at_scale(scale, N, ntt_data, opts.data_dir);
    ok &= verify_msm_at_scale(scale, N, msm_bases, msm_scalars, opts.data_dir);
  }
  return ok ? 0 : 1;
}

static int run_benchmark_mode(const RunOptions &opts) {
  init_icicle();

  std::cout << "=========================================================="
            << std::endl;
  std::cout << "            GPU ZKP Benchmark for NTT and MSM             "
            << std::endl;
  std::cout << "=========================================================="
            << std::endl;

  std::optional<CsvWriter> csv_writer;
  if (!opts.csv_out.empty())
    csv_writer.emplace(opts.csv_out);
  CsvWriter *csv = csv_writer ? &(*csv_writer) : nullptr;

  for (size_t scale : opts.scales) {
    size_t N = 1ULL << scale;
    std::cout << "\nLoading data for Scale 2^" << scale << "..." << std::flush;

    try {
      auto ntt_data = DataLoader::load_scalars(
          join_path(opts.data_dir, "ntt_scalars_scale" + std::to_string(scale) + ".bin"),
          N);
      auto msm_scalars = DataLoader::load_scalars(
          join_path(opts.data_dir, "scalars_scale" + std::to_string(scale) + "_dense.bin"),
          N);
      auto msm_bases =
          DataLoader::load_bases(join_path(opts.data_dir, "bases_scale" + std::to_string(scale) + ".bin"), N);

      std::cout << " OK!\n";

      run_ntt_benchmark(std::make_unique<IcicleNTTWrapper>(), ntt_data, opts, scale, N, csv);
      run_ntt_benchmark(std::make_unique<SpparkNTTWrapper>(), ntt_data, opts, scale, N, csv);
      run_ntt_benchmark(std::make_unique<BellpersonNTTWrapper>(), ntt_data, opts, scale, N, csv);
      run_ntt_benchmark(std::make_unique<ArkworksNTTWrapper>(), ntt_data, opts, scale, N, csv);

      run_msm_benchmark(std::make_unique<IcicleMSMWrapper>(), msm_bases, msm_scalars,
                        opts, scale, N, csv);
      //n_msm_benchmark(std::make_unique<SpparkMSMWrapper>(), msm_bases, msm_scalars, opts, scale, N, csv);
#if defined(YUKI_ENABLE_CUZK)
      run_msm_benchmark(std::make_unique<CuZKMSMWrapper>(), msm_bases, msm_scalars,
                        opts, scale, N, csv);
#endif
      run_msm_benchmark(std::make_unique<BellpersonMSMWrapper>(), msm_bases,
                        msm_scalars, opts, scale, N, csv);
      run_msm_benchmark(std::make_unique<ArkworksMSMWrapper>(), msm_bases,
                        msm_scalars, opts, scale, N, csv);
    } catch (const std::exception &e) {
      std::cerr << "\nSkipping scale " << scale << ": " << e.what() << std::endl;
    }
  }
  return 0;
}

int main(int argc, char **argv) {
  RunOptions opts;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--verify") {
      opts.verify_mode = true;
      opts.scales = {16};
    } else if (arg.rfind("--scale=", 0) == 0) {
      opts.scales = {static_cast<size_t>(std::stoul(arg.substr(8)))};
    } else if (arg.rfind("--runs=", 0) == 0) {
      opts.runs = std::max(1, std::stoi(arg.substr(7)));
    } else if (arg.rfind("--warmup=", 0) == 0) {
      opts.warmup = std::max(0, std::stoi(arg.substr(9)));
    } else if (arg.rfind("--data-dir=", 0) == 0) {
      opts.data_dir = arg.substr(11);
    } else if (arg.rfind("--csv=", 0) == 0) {
      opts.csv_out = arg.substr(6);
    }
  }

  if (opts.verify_mode) {
    std::cout << "Running correctness verification (default scale 2^16)\n";
    return run_verify_mode(opts);
  }
  return run_benchmark_mode(opts);
}
