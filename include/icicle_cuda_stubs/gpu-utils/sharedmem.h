#pragma once

// Minimal stub so ICICLE frontend headers compile when the CUDA backend
// is linked at runtime but backend headers are not vendored in-tree.
template <typename T>
struct SharedMemory {
  __device__ T *getPointer() {
    extern __shared__ T s_mem_[];
    return s_mem_;
  }
};
