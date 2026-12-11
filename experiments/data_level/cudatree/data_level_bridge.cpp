#include "pp/split.hpp"

#include <algorithm>
#include <exception>
#include <memory>
#include <stdexcept>

namespace {
thread_local std::string error;

struct Context {
  pp::Dataset data;
  pp::Node node;
  std::unique_ptr<pp::CudaSplitter> splitter;
  std::vector<pp::Index> left, right;

  Context(const double* x, const pp::Index* y, std::size_t rows, std::size_t cols, pp::Index classes)
      : data{rows, cols, classes, {x, x + rows * cols}, {y, y + rows}}, left(classes), right(classes) {
    splitter = std::make_unique<pp::CudaSplitter>(data);
  }
};

double weighted_impurity(const std::vector<pp::Index>& counts, pp::Index size, std::size_t total) {
  const double denominator = double(size) * size;
  double squared_counts = 0;
  for (pp::Index count : counts) squared_counts += double(count) * count;
  return (1.0 - squared_counts / denominator) * (double(size) / total);
}
}

extern "C" {

const char* pp_cudatree_error() { return error.c_str(); }

void* pp_cudatree_create(const double* x, const pp::Index* y, std::size_t rows, std::size_t cols,
                         pp::Index classes) {
  try {
    return new Context(x, y, rows, cols, classes);
  } catch (const std::exception& exception) {
    error = exception.what();
    return nullptr;
  }
}

void pp_cudatree_destroy(void* handle) { delete static_cast<Context*>(handle); }

int pp_cudatree_split(void* handle, const pp::Index* samples, std::size_t size,
                      const pp::Index* features, std::size_t feature_count, pp::Index* feature,
                      pp::Index* left_size, double* left_impurity, double* right_impurity,
                      double* threshold) {
  try {
    auto& context = *static_cast<Context*>(handle);
    context.node.samples.assign(samples, samples + size);
    context.node.features.assign(features, features + feature_count);
    const auto result = context.splitter->split(context.node);
    if (!result.valid) return 0;

    std::fill(context.left.begin(), context.left.end(), 0);
    std::fill(context.right.begin(), context.right.end(), 0);
    const auto offset = result.feature * context.data.rows;
    pp::Index count = 0;
    for (pp::Index sample : context.node.samples) {
      if (context.data.x[offset + sample] <= result.threshold) {
        ++context.left[context.data.y[sample]];
        ++count;
      } else {
        ++context.right[context.data.y[sample]];
      }
    }
    if (count != result.left_size || !count || count >= size)
      throw std::runtime_error("split boundary disagrees with the CudaTree partition size");
    *feature = result.feature;
    *left_size = count;
    *left_impurity = weighted_impurity(context.left, count, size);
    *right_impurity = weighted_impurity(context.right, size - count, size);
    *threshold = result.threshold;
    return 1;
  } catch (const std::exception& exception) {
    error = exception.what();
    return -1;
  }
}

int pp_cudatree_split_device(void* handle, const void* samples, bool wide_ids, pp::Index size,
                             const std::uint16_t* device_features, const pp::Index* features,
                             std::size_t feature_count, pp::Index* feature, pp::Index* left_size,
                             double* left_impurity, double* right_impurity) {
  try {
    auto& context = *static_cast<Context*>(handle);
    context.node.features.assign(features, features + feature_count);
    const auto result = context.splitter->split_device(samples, wide_ids, size, device_features,
                                                        context.node.features);
    if (!result.split.valid) return 0;
    *feature = result.split.feature;
    *left_size = result.split.left_size;
    *left_impurity = result.left_impurity;
    *right_impurity = result.right_impurity;
    return 1;
  } catch (const std::exception& exception) {
    error = exception.what();
    return -1;
  }
}

}
