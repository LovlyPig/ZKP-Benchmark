#pragma once

#include "msm_interface.h"
#include <cstring>
#include <iostream>

extern "C" {
    double bellperson_msm_bls12_381(const uint8_t* bases, const uint8_t* scalars, size_t n, uint8_t* result);
}

class BellpersonMSMWrapper : public MSMWrapper {
    const Point* bases_ptr = nullptr;
    const Scalar* scalars_ptr = nullptr;
    size_t size = 0;
    Point last_result{};
    bool has_result = false;

public:
    std::string get_name() const override {
        return "Bellperson (Rust FFI)";
    }

    void setup(const Point* bases, const Scalar* scalars, size_t N) override {
        bases_ptr = bases;
        scalars_ptr = scalars;
        size = N;
    }

    double run_msm() override {
        if (!bases_ptr || !scalars_ptr) return 0.0;
        uint8_t result[96];
        double ms = bellperson_msm_bls12_381(
            reinterpret_cast<const uint8_t*>(bases_ptr),
            reinterpret_cast<const uint8_t*>(scalars_ptr),
            size,
            result
        );
        std::memcpy(&last_result, result, sizeof(Point));
        has_result = true;
        return ms;
    }

    bool get_msm_result(Point& out) override {
        if (!has_result) return false;
        out = last_result;
        return true;
    }

    void cleanup() override {
        has_result = false;
    }
};
