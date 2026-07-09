// Instantiate sppark MSM kernels for BLS12-381 G1 only (avoids fp2 MSM link bloat).
#include <cuda.h>

#include <ff/bls12-381.hpp>
#include <ec/jacobian_t.hpp>
#include <ec/xyzz_t.hpp>

typedef jacobian_t<fp_t> point_t;
typedef xyzz_t<fp_t> bucket_t;
typedef Affine_t<fp_t> affine_t;
typedef fr_t scalar_t;

#include <msm/pippenger.cuh>
