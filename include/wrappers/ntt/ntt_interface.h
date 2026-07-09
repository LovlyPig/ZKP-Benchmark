#pragma once

#include <cstddef>
#include <string>
#include "../../data_loader.h"

class NTTWrapper {
public:
    virtual ~NTTWrapper() = default;

    virtual std::string get_name() const = 0;

    // setup domain and twiddles and inputs
    virtual void setup(const Scalar* data, size_t N) = 0;

    // execute Forward NTT and return time in ms.
    virtual double run_ntt() = 0;

    // Copy N forward NTT outputs (32-byte Scalar each) after run_ntt().
    virtual bool get_ntt_result(Scalar *out, size_t n) { return false; }

    virtual void cleanup() = 0;
};
