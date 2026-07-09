#pragma once

#include "ntt_interface.h"
#include "../../benchmark.h"
#include <cstring>
#include <iostream>
#include <vector>

#include "ff/bls12-381.hpp"
#include "ntt/ntt.cuh"
#include "util/gpu_t.cuh"

// Determine Sppark NTT configuration
using sppark_fr_t = bls12_381::fr_t;

class SpparkNTTWrapper : public NTTWrapper {
    sppark_fr_t* data_d = nullptr;
    size_t size = 0;
    int log2_n = 0;

public:
    std::string get_name() const override {
        return "Sppark";
    }

    void setup(const Scalar* data, size_t N) override {
        size = N;
        log2_n = 0;
        size_t temp = N;
        while (temp >>= 1) log2_n++;

        CUDA_CHECK(cudaMalloc(&data_d, sizeof(sppark_fr_t) * N));
        // Sppark's NTT can take device pointers and process them in-place
        CUDA_CHECK(cudaMemcpy(data_d, data, sizeof(Scalar) * N, cudaMemcpyHostToDevice));
    }

    double run_ntt() override {
        if (size == 0) return 0.0;
        
        CudaTimer timer;
        timer.start();

        // Parameter interpretation: 
        // gpu_ptr (implied by execution context or passing), in_out array, log2_size
        // InputType::Normal, OutputType::Normal indicates bit-reversed / order logic or similar
        // NTT::Base requires specifying the NTT implementation. We use `NTT::Base` default
        // The implementation in sppark/ntt/ntt.cuh has:
        // void NTT::Base(const stream_t& stream, fr_t* inout, uint32_t lg_domain_size, InputOutputOrder order, Direction dir, Type type)
        // Let's use `NTT::Base(inout, lg_n, ...)` or similar API

        // Wait, sppark's NTT is just an object.
        const gpu_t& gpu = select_gpu(0);
        auto err = NTT::Base(gpu, data_d, log2_n, NTT::InputOutputOrder::NN,
                             NTT::Direction::forward, NTT::Type::standard);
        if (err.code != cudaSuccess) {
            std::cerr << "Sppark NTT failed: " << err.code << std::endl;
            return 0.0;
        }

        cudaDeviceSynchronize();
        
        return timer.stop();
    }

    bool get_ntt_result(Scalar* out, size_t n) override {
        if (!out || n != size || !data_d) return false;
        CUDA_CHECK(cudaMemcpy(out, data_d, sizeof(Scalar) * n, cudaMemcpyDeviceToHost));
        return true;
    }

    void cleanup() override {
        if (data_d) { cudaFree(data_d); data_d = nullptr; }
    }
};
