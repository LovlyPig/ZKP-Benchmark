#pragma once

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

class CudaTimer {
    cudaEvent_t start_evt, stop_evt;
public:
    CudaTimer() {
        cudaEventCreate(&start_evt);
        cudaEventCreate(&stop_evt);
    }
    ~CudaTimer() {
        cudaEventDestroy(start_evt);
        cudaEventDestroy(stop_evt);
    }
    void start() {
        cudaEventRecord(start_evt, 0);
    }
    double stop() {
        cudaEventRecord(stop_evt, 0);
        cudaEventSynchronize(stop_evt);
        float ms = 0;
        cudaEventElapsedTime(&ms, start_evt, stop_evt);
        return static_cast<double>(ms);
    }
};

inline double median_ms(std::vector<double> samples) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const size_t mid = samples.size() / 2;
    if (samples.size() % 2 == 1) return samples[mid];
    return 0.5 * (samples[mid - 1] + samples[mid]);
}

class CsvWriter {
    std::ofstream out_;
public:
    explicit CsvWriter(const std::string& path) {
        out_.open(path, std::ios::out | std::ios::trunc);
        if (!out_) {
            throw std::runtime_error("Failed to open CSV: " + path);
        }
        out_ << "scale,sparsity,task,library,time_ms\n";
    }

    void append(size_t scale, const std::string& task, const std::string& lib, double ms) {
        out_ << scale << "," << 0 << "," << task << "," << lib << "," << ms << "\n";
        out_.flush();
    }

    void append(size_t scale, int sparsity, const std::string& task,
                const std::string& lib, double ms) {
        out_ << scale << "," << sparsity << "," << task << "," << lib << "," << ms << "\n";
        out_.flush();
    }
};

// Helper macro to check CUDA errors
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " code=" << err << " \"" << cudaGetErrorString(err) << "\"" << std::endl; \
            exit(-1); \
        } \
    } while (0)
