#pragma once

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "data_loader.h"

inline bool scalars_equal(const Scalar &a, const Scalar &b) {
  return std::memcmp(a.val, b.val, sizeof(a.val)) == 0;
}

inline bool points_equal(const Point &a, const Point &b) {
  return std::memcmp(&a, &b, sizeof(Point)) == 0;
}

inline bool compare_scalars(const std::vector<Scalar> &got,
                            const std::vector<Scalar> &ref,
                            const std::string &label, size_t max_report = 3) {
  if (got.size() != ref.size()) {
    std::cerr << "[FAIL] " << label << ": size mismatch got=" << got.size()
              << " ref=" << ref.size() << std::endl;
    return false;
  }
  size_t mismatches = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!scalars_equal(got[i], ref[i])) {
      if (mismatches < max_report) {
        std::cerr << "[FAIL] " << label << " scalar[" << i << "] differs"
                  << std::endl;
      }
      ++mismatches;
    }
  }
  if (mismatches) {
    std::cerr << "[FAIL] " << label << ": " << mismatches << "/"
              << got.size() << " scalars differ" << std::endl;
    return false;
  }
  std::cout << "[PASS] " << label << " NTT (" << got.size() << " elements)"
            << std::endl;
  return true;
}

inline bool compare_points(const Point &got, const Point &ref,
                          const std::string &label) {
  if (points_equal(got, ref)) {
    std::cout << "[PASS] " << label << " MSM" << std::endl;
    return true;
  }
  std::cerr << "[FAIL] " << label << " MSM result mismatch" << std::endl;
  return false;
}
