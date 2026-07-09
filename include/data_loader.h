#ifndef DATA_LOADER_H
#define DATA_LOADER_H

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <stdexcept>
#include <iostream>

struct Point{
    uint64_t x[6];
    uint64_t y[6];
};

struct Scalar{
    uint64_t val[4];
};

const std::string path_prefix = "../data_gen/data/";

class DataLoader {
public:

    static std::vector<Point> load_bases(const std::string &path, size_t N) {
        std::vector<Point> base(N);
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            throw std::runtime_error("Failed to open file: " + path);
        }

        size_t read_count = fread(base.data(), sizeof(Point), N, f);
        if (read_count != N) {
            fclose(f);
            throw std::runtime_error("Bases file size mismatch. Expected " + std::to_string(N) + " points from ." + path);
        }

        fclose(f);
        return base;
    }

    static std::vector<Scalar> load_scalars(const std::string &path, size_t N) {
        std::vector<Scalar> scalars(N);
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            throw std::runtime_error("Failed to open file: " + path);
        }

        size_t read_count = fread(scalars.data(), sizeof(Scalar), N, f);
        if (read_count != N) {
            fclose(f);
            throw std::runtime_error("Scalars file size mismatch. Expected " + std::to_string(N) + " scalars from " + path);
        }

        fclose(f);
        return scalars;
    }

    static std::pair<std::vector<Point>, std::vector<Scalar>> load_dense_data(size_t N, const std::string &data_dir = path_prefix) {
        std::string base_path = data_dir + "bases_scale" + std::to_string(N) + ".bin";
        std::string scalar_path = data_dir + "scalars_scale" + std::to_string(N) + "_dense.bin";

        return {load_bases(base_path, 1ULL << N), load_scalars(scalar_path, 1ULL << N)};
    }

    static std::pair<std::vector<Point>, std::vector<Scalar>> 
    load_sparse_data(size_t N, int sparsity, const std::string& data_dir = path_prefix) {
        // 基点依然用同一套密集的，因为真实的 ZKP 应用中基点(Proving Key)通常是固定的、密集的
        std::string base_path = data_dir + "bases_scale" + std::to_string(N) + ".bin";
        // 标量读取带有稀疏度后缀的文件
        std::string scalar_path = data_dir + "scalars_scale" + std::to_string(N) + "_sparse" + std::to_string(sparsity) + ".bin";
        
        return {load_bases(base_path, 1ULL << N), load_scalars(scalar_path, 1ULL << N)};
    }
};

#endif // DATA_LOADER_H
