#pragma once

#include "msm_interface.h"
#include "../../benchmark.h"
#include <cstring>
#include <iostream>

#include "icicle/runtime.h"
#include "icicle/msm.h"
#include "icicle/curves/params/bls12_381.h"

// Define namespaces for types
using scalar_t = bls12_381::scalar_t;
using affine_t = bls12_381::affine_t;
using projective_t = bls12_381::projective_t;

class IcicleMSMWrapper : public MSMWrapper {
    scalar_t* scalars_d = nullptr;
    affine_t* points_d = nullptr;
    projective_t* result_d = nullptr;
    size_t size = 0;
    
    icicle::MSMConfig config;

public:
    std::string get_name() const override {
        return "Icicle";
    }

    void setup(const Point* bases, const Scalar* scalars, size_t N) override {
        size = N;
        
        // initialize icicle device (assume already loaded/set by main)

        // Allocate device memory
        ICICLE_CHECK(icicle_malloc(reinterpret_cast<void**>(&scalars_d), sizeof(scalar_t) * N));
        ICICLE_CHECK(icicle_malloc(reinterpret_cast<void**>(&points_d), sizeof(affine_t) * N));
        ICICLE_CHECK(icicle_malloc(reinterpret_cast<void**>(&result_d), sizeof(projective_t)));

        // Both Point and Scalar represent their limbs natively like affine_t/scalar_t
        // We can just copy them
        ICICLE_CHECK(icicle_copy(scalars_d, scalars, sizeof(Scalar) * N));
        ICICLE_CHECK(icicle_copy(points_d, bases, sizeof(Point) * N));

        config = icicle::default_msm_config();
        config.are_results_on_device = true;
        config.are_scalars_on_device = true;
        config.are_points_on_device = true;
        
        // The input scalars & bases from testing framework are non-Montgomery by default
        config.are_scalars_montgomery_form = false;
        config.are_points_montgomery_form = false;
    }

    double run_msm() override {
        if (size == 0) return 0.0;
        
        CudaTimer timer;
        timer.start();
        
        ICICLE_CHECK(icicle::msm(scalars_d, points_d, size, config, result_d));
        
        // To force synchronization
        cudaDeviceSynchronize();
        
        return timer.stop();
    }

    bool get_msm_result(Point& out) override {
        if (!result_d) return false;
        projective_t host_result;
        ICICLE_CHECK(icicle_copy(&host_result, result_d, sizeof(projective_t)));
        affine_t affine_result = host_result.to_affine();
        std::memcpy(out.x, affine_result.x.limbs_storage.limbs64, sizeof(out.x));
        std::memcpy(out.y, affine_result.y.limbs_storage.limbs64, sizeof(out.y));
        return true;
    }

    void cleanup() override {
        if (scalars_d) { icicle_free(scalars_d); scalars_d = nullptr; }
        if (points_d) { icicle_free(points_d); points_d = nullptr; }
        if (result_d) { icicle_free(result_d); result_d = nullptr; }
    }
};
