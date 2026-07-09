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
  std::vector<size_t> scales{20, 22, 24};
  std::vector<int> sparsities{50, 70, 90};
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

static double run_msm_benchmark(std::unique_ptr<MSMWrapper> wrapper,
                                const std::vector<Point> &bases,
                                const std::vector<Scalar> &scalars,
                                const RunOptions &opts,
                                size_t scale, int sparsity,
                                size_t N, CsvWriter *csv) {
  wrapper->setup(bases.data(), scalars.data(), N);
  for (int i = 0; i < opts.warmup; ++i)
    wrapper->run_msm();
  std::vector<double> samples;
  samples.reserve(opts.runs);
  for (int i = 0; i < opts.runs; ++i)
    samples.push_back(wrapper->run_msm());
  const double med = median_ms(samples);

  std::cout << "Scale 2^" << scale
            << " sparse=" << std::setw(2) << sparsity << "%"
            << " | MSM | " << std::setw(25) << wrapper->get_name()
            << " | " << std::fixed << std::setprecision(3)
            << med << " ms (median)" << std::endl;

  if (csv)
    csv->append(scale, sparsity, "MSM", wrapper->get_name(), med);

  wrapper->cleanup();
  return med;
}

static int run_benchmark_mode(const RunOptions &opts) {
  init_icicle();

  std::cout << "=========================================================="
            << std::endl;
  std::cout << "     GPU MSM Sparse Benchmark (cuZK / Icicle / Bellperson)"
            << std::endl;
  std::cout << "=========================================================="
            << std::endl;

  std::optional<CsvWriter> csv_writer;
  if (!opts.csv_out.empty())
    csv_writer.emplace(opts.csv_out);
  CsvWriter *csv = csv_writer ? &(*csv_writer) : nullptr;

  for (int sparsity : opts.sparsities) {
    for (size_t scale : opts.scales) {
      size_t N = 1ULL << scale;
      std::cout << "\n--- Scale 2^" << scale
                << "  sparsity=" << sparsity << "%  (N=" << N << ") ---"
                << std::endl;

      try {
        // Load bases (always dense)
        auto msm_bases = DataLoader::load_bases(
            join_path(opts.data_dir,
                      "bases_scale" + std::to_string(scale) + ".bin"),
            N);

        // Load sparse scalars
        std::string scalar_file = "scalars_scale" + std::to_string(scale)
                                + "_sparse" + std::to_string(sparsity) + ".bin";
        auto msm_scalars = DataLoader::load_scalars(
            join_path(opts.data_dir, scalar_file), N);

        run_msm_benchmark(std::make_unique<IcicleMSMWrapper>(),
                          msm_bases, msm_scalars, opts, scale, sparsity, N, csv);
#if defined(YUKI_ENABLE_CUZK)
        run_msm_benchmark(std::make_unique<CuZKMSMWrapper>(),
                          msm_bases, msm_scalars, opts, scale, sparsity, N, csv);
#endif
        run_msm_benchmark(std::make_unique<BellpersonMSMWrapper>(),
                          msm_bases, msm_scalars, opts, scale, sparsity, N, csv);
        run_msm_benchmark(std::make_unique<ArkworksMSMWrapper>(),
                          msm_bases, msm_scalars, opts, scale, sparsity, N, csv);

      } catch (const std::exception &e) {
        std::cerr << "Skip scale " << scale << " sparsity " << sparsity
                  << ": " << e.what() << std::endl;
      }
    }
  }
  return 0;
}

int main(int argc, char **argv) {
  RunOptions opts;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg.rfind("--scale=", 0) == 0) {
      opts.scales = {static_cast<size_t>(std::stoul(arg.substr(8)))};
    } else if (arg.rfind("--sparsity=", 0) == 0) {
      opts.sparsities = {std::stoi(arg.substr(11))};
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

  return run_benchmark_mode(opts);
}
