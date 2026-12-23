#include "pp/ranger_node.hpp"

#include <chrono>
#include <exception>
#include <string>

namespace {
thread_local std::string error;
struct Context {
  pp::Dataset data;
  pp::RangerNodeBenchmark ranger;
  pp::Node node;

  Context(const double* x, const pp::Index* y, std::size_t rows, std::size_t cols, pp::Index classes)
      : data{rows, cols, classes, {x, x + rows * cols}, {y, y + rows}}, ranger(data) {}
};
}

extern "C" {

const char* pp_ranger_node_error() { return error.c_str(); }

void* pp_ranger_node_create(const double* x, const pp::Index* y, std::size_t rows,
                            std::size_t cols, pp::Index classes) {
  try {
    return new Context(x, y, rows, cols, classes);
  } catch (const std::exception& exception) {
    error = exception.what();
    return nullptr;
  }
}

void pp_ranger_node_destroy(void* handle) { delete static_cast<Context*>(handle); }

double pp_ranger_node_split_ms(void* handle, const pp::Index* samples, std::size_t size,
                               const pp::Index* features, std::size_t feature_count) {
  try {
    auto& context = *static_cast<Context*>(handle);
    context.node.samples.assign(samples, samples + size);
    context.node.features.assign(features, features + feature_count);
    context.ranger.prepare(context.node);
    const auto start = std::chrono::steady_clock::now();
    context.ranger.search();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  } catch (const std::exception& exception) {
    error = exception.what();
    return -1;
  }
}

}
