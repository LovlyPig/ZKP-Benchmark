#include <iostream>

#include "../../benchmark.h"
#include "msm_interface.h"

#include "libstl-cuda/memory.cuh"
#include "libstl-cuda/utility.cuh"
#include "libstl-cuda/vector.cuh"

#include "libff-cuda/curves/bls12_381/bls12_381_g1_host.cuh"
#include "libff-cuda/curves/bls12_381/bls12_381_init_host.cuh"
#include "libff-cuda/curves/bls12_381/bls12_381_pp_host.cuh"
#include "libff-cuda/fields/bigint_host.cuh"
#include "libff-cuda/fields/fp_host.cuh"
#include "libff-cuda/scalar_multiplication/multiexp.cuh"

#include "libff-cuda/curves/bls12_381/bls12_381_init.cuh"
#include "libff-cuda/curves/bls12_381/bls12_381_pp.cuh"

using namespace libff;

struct cuzk_instance_params {
  bls12_381_Fr instance;
  bls12_381_G1 g1_instance;
};

struct cuzk_h_instance_params {
  bls12_381_Fr_host h_instance;
  bls12_381_G1_host h_g1_instance;
};

template <typename ppT> struct cuzk_MSM_params {
  libstl::vector<libff::Fr<ppT>> vf;
  libstl::vector<libff::G1<ppT>> vg;
};

__global__ void cuzk_init_params() {
  gmp_init_allocator_();
  bls12_381_pp::init_public_params();
}

__global__ void cuzk_instance_init(cuzk_instance_params *ip) {
  ip->instance = bls12_381_Fr(&bls12_381_fp_params_r);
  ip->g1_instance = bls12_381_G1(&g1_params);
}

__global__ void cuzk_init_mp(cuzk_MSM_params<bls12_381_pp> *mp, size_t size) {
  new ((void *)mp) cuzk_MSM_params<bls12_381_pp>();
  mp->vf.presize(size, 512, 32);
  mp->vg.presize(size, 512, 32);
}

__global__ void cuzk_batch_to_special(cuzk_MSM_params<bls12_381_pp> *mp,
                                      cuzk_instance_params *ip) {
  ip->g1_instance.p_batch_to_special(mp->vg, 160, 32);
}

__global__ void cuzk_prepare_data(cuzk_MSM_params<bls12_381_pp> *mp,
                                  cuzk_instance_params *ip, const Point *bases,
                                  const Scalar *scalars, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t tnum = blockDim.x * gridDim.x;
  while (idx < size) {
    libff::bigint<4> s_val;
    for (int i = 0; i < 4; i++)
      s_val.data[i] = scalars[idx].val[i];

    libff::Fr<bls12_381_pp> f(ip->instance.params, s_val);

    libff::bigint<6> x_val, y_val;
    for (int i = 0; i < 6; i++) {
      x_val.data[i] = bases[idx].x[i];
      y_val.data[i] = bases[idx].y[i];
    }

    libff::Fp_model<6> X(ip->g1_instance.params->fq_params, x_val);
    libff::Fp_model<6> Y(ip->g1_instance.params->fq_params, y_val);
    libff::Fp_model<6> Z = ip->g1_instance.Z.one();

    libff::G1<bls12_381_pp> g(ip->g1_instance.params);
    g.X = X;
    g.Y = Y;
    g.Z = Z;

    mp->vf[idx] = f;
    mp->vg[idx] = g;

    idx += tnum;
  }
}

class CuZKMSMWrapper : public MSMWrapper {
  void *mem = nullptr;
  cuzk_instance_params *ip = nullptr;
  cuzk_MSM_params<bls12_381_pp> *mp = nullptr;
  Point *bases_d = nullptr;
  Scalar *scalars_d = nullptr;
  size_t size = 0;
  cuzk_h_instance_params hip;
  libff::G1<bls12_381_pp> *last_result = nullptr;

public:
  std::string get_name() const override { return "cuZK"; }

  void setup(const Point *bases, const Scalar *scalars, size_t N) override {
    size = N;
    size_t init_size =
        1024ULL * 1024ULL * 1024ULL * 8ULL; // 8 GB pool for arrays
    CUDA_CHECK(cudaMalloc(&mem, init_size));
    libstl::initAllocator(mem, init_size);
    cuzk_init_params<<<1, 1>>>();
    CUDA_CHECK(cudaDeviceSynchronize());

    bls12_381_pp_host::init_public_params();

    CUDA_CHECK(cudaMalloc(&ip, sizeof(cuzk_instance_params)));
    cuzk_instance_init<<<1, 1>>>(ip);
    CUDA_CHECK(cudaDeviceSynchronize());

    hip.h_instance = bls12_381_Fr_host(&bls12_381_fp_params_r_host);
    hip.h_g1_instance = bls12_381_G1_host(&g1_params_host);

    CUDA_CHECK(cudaMalloc(&mp, sizeof(cuzk_MSM_params<bls12_381_pp>)));
    cuzk_init_mp<<<1, 1>>>(mp, size);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMalloc(&bases_d, sizeof(Point) * N));
    CUDA_CHECK(cudaMalloc(&scalars_d, sizeof(Scalar) * N));

    CUDA_CHECK(
        cudaMemcpy(bases_d, bases, sizeof(Point) * N, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(scalars_d, scalars, sizeof(Scalar) * N,
                          cudaMemcpyHostToDevice));

    // Launch preparation kernel (using similar threads as generate_MP in cuZK)
    cuzk_prepare_data<<<512, 32>>>(mp, ip, bases_d, scalars_d, size);
    CUDA_CHECK(cudaDeviceSynchronize());

    // p_batch_to_special requires execution on device if we want to run
    // naive_plain? Wait, cuZK's test does:
    // ip->g1_instance.p_batch_to_special(mp->vg, 160, 32); inside generate_MP!
    // We will call it here. Wait, p_batch_to_special is a host function?
    // No, in cuZK test `generate_MP` is a global kernel that ends with:
    // ip->g1_instance.p_batch_to_special(mp->vg, 160, 32);
    // We should add another small kernel or just do it inside
    // cuzk_prepare_data? We will do it in a small kernel.
    cuzk_batch_to_special<<<1, 1>>>(mp, ip);
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  double run_msm() override {
    if (size == 0)
      return 0.0;

    CudaTimer timer;
    timer.start();

    // Host lock and run cuZK multiexp
    size_t lockMem;
    libstl::lock_host(lockMem);

    libff::G1<bls12_381_pp> *res;
    last_result = libff::p_multi_exp_faster_multi_GPU_host<
        libff::G1<bls12_381_pp>, libff::Fr<bls12_381_pp>,
        libff::multi_exp_method_naive_plain>(mp->vg, mp->vf, ip->instance,
                                             ip->g1_instance, 512, 32);

    cudaDeviceSynchronize();
    double elapsed = timer.stop();

    libstl::resetlock_host(lockMem);
    return elapsed;
  }

  bool get_msm_result(Point &out_pt) override {
    if (!last_result)
      return false;
    bls12_381_G1_host g_host;
    cudaMemcpy(&g_host, last_result, sizeof(bls12_381_G1), cudaMemcpyDeviceToHost);
    g_host.set_params(hip.h_g1_instance.params);
    g_host.to_affine_coordinates();
    for (int i = 0; i < 6; ++i) {
      out_pt.x[i] = g_host.X.mont_repr.data[i];
      out_pt.y[i] = g_host.Y.mont_repr.data[i];
    }
    return true;
  }

  void cleanup() override {
    if (scalars_d) {
      cudaFree(scalars_d);
      scalars_d = nullptr;
    }
    if (bases_d) {
      cudaFree(bases_d);
      bases_d = nullptr;
    }
    if (mp) {
      cudaFree(mp);
      mp = nullptr;
    }
    if (ip) {
      cudaFree(ip);
      ip = nullptr;
    }
    if (mem) {
      cudaFree(mem);
      mem = nullptr;
    }
    last_result = nullptr;
    cudaDeviceReset(); // Standard cuZK tear down
  }
};
