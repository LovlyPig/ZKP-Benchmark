#pragma once

#include "ntt_interface.h"
#include <iostream>
#include <vector>
#include <cstring>

extern "C" {
    double bellperson_ntt_bls12_381(uint8_t* data, size_t n, bool inverse);
}

class BellpersonNTTWrapper : public NTTWrapper {
    std::vector<Scalar> data_copy;
    size_t size = 0;

public:
    std::string get_name() const override {
        return "Bellperson (Rust FFI)";
    }

    void setup(const Scalar* data, size_t N) override {
        size = N;
        data_copy.resize(N);
        std::memcpy(data_copy.data(), data, N * sizeof(Scalar));
    }

    double run_ntt() override {
        if (size == 0) return 0.0;
        // The data is passed as mutable and operated in-place
        double ms = bellperson_ntt_bls12_381(
            reinterpret_cast<uint8_t*>(data_copy.data()),
            size,
            false // Forward NTT
        );
        return ms;
    }

    bool get_ntt_result(Scalar* out, size_t n) override {
        if (!out || n != size) return false;
        std::memcpy(out, data_copy.data(), n * sizeof(Scalar));
        return true;
    }

    void cleanup() override {
        data_copy.clear();
        size = 0;
    }
};
