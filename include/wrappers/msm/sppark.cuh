#pragma once

#include "msm_interface.h"
#include "../../benchmark.h"
#include <cstring>
#include <iostream>

#include "ff/bls12-381.hpp"
#include "ec/jacobian_t.hpp"
#include "ec/xyzz_t.hpp"

// Kernel instantiations and sort() live in src/sppark_msm_inst.cu only.
#define __MSM_SORT_DONT_IMPLEMENT__
#define SPPARK_DONT_INSTANTIATE_TEMPLATES
#include "msm/pippenger.cuh"

using sppark_fp_t = bls12_381::fp_t;
using sppark_fr_t = bls12_381::fr_t;
using sppark_bucket_t = xyzz_t<sppark_fp_t>;
using sppark_point_t = jacobian_t<sppark_fp_t>;
using sppark_affine_t = Affine_t<sppark_fp_t>;
using sppark_g1_affine_t = sppark_affine_t;

extern "C" void yuki_sppark_export_g1(const sppark_point_t *p, uint64_t *xy96);

class SpparkMSMWrapper : public MSMWrapper {
    const Point* bases_ptr = nullptr;
    const Scalar* scalars_ptr = nullptr;
    sppark_point_t out{};
    size_t size = 0;
    bool has_result = false;

public:
    std::string get_name() const override {
        return "Sppark";
    }

    void setup(const Point* bases, const Scalar* scalars, size_t N) override {
        bases_ptr = bases;
        scalars_ptr = scalars;
        size = N;
        has_result = false;
    }

    double run_msm() override {
        if (size == 0 || !bases_ptr || !scalars_ptr) return 0.0;

        CudaTimer timer;
        timer.start();

        // mont=false: inputs are in canonical form (as stored in file)
        mult_pippenger<sppark_bucket_t, sppark_point_t, sppark_affine_t, sppark_fr_t>(
            &out,
            reinterpret_cast<const sppark_affine_t*>(bases_ptr),
            size,
            reinterpret_cast<const sppark_fr_t*>(scalars_ptr),
            false);

        cudaDeviceSynchronize();

        has_result = true;
        return timer.stop();
    }

    bool get_msm_result(Point& out_pt) override {
        if (!has_result) return false;
        yuki_sppark_export_g1(&out, reinterpret_cast<uint64_t *>(&out_pt));
        return true;
    }

    void cleanup() override {
        bases_ptr = nullptr;
        scalars_ptr = nullptr;
        has_result = false;
        size = 0;
    }
};
