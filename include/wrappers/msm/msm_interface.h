#pragma once

#include <cstddef>
#include <string>

#include "../../data_loader.h"

class MSMWrapper {
public:
  virtual ~MSMWrapper() = default;

  virtual std::string get_name() const = 0;

  // setup all necessary contexts and initialize GPU allocators/caches.
  virtual void setup(const Point *bases, const Scalar *scalars, size_t N) = 0;

  // execute MSM end to end and return time in ms.
  virtual double run_msm() = 0;

  // Copy affine result (96-byte Point layout) after run_msm(); false if unsupported.
  virtual bool get_msm_result(Point &out) { return false; }

  virtual void cleanup() = 0;
};