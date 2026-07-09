// Host-only export of sppark MSM jacobian results (uses blst field arithmetic).
#include <cstdint>

#include <ec/affine_t.hpp>
#include <ec/jacobian_t.hpp>
#include <ff/bls12-381.hpp>

using sppark_fp_t = bls12_381::fp_t;
using sppark_point_t = jacobian_t<sppark_fp_t>;
using sppark_g1_affine_t = Affine_t<sppark_fp_t>;

static void fp_to_limbs(sppark_fp_t f, uint64_t out[6]) {
  unsigned long long limbs[6];
  f.from();
  f.store(limbs);
  for (int i = 0; i < 6; ++i)
    out[i] = limbs[i];
}

extern "C" void yuki_sppark_export_g1(const sppark_point_t *p, uint64_t *xy96) {
  if (!p || !xy96)
    return;
  const sppark_g1_affine_t aff = static_cast<sppark_g1_affine_t>(*p);
  const sppark_fp_t *fields = reinterpret_cast<const sppark_fp_t *>(&aff);
  fp_to_limbs(fields[0], xy96);
  fp_to_limbs(fields[1], xy96 + 6);
}
