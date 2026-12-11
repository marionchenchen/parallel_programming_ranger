#include "pp/split.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

void require(bool good, const char* message) {if (!good) throw std::runtime_error(message);}
void rejected(std::function<void()> operation) {
  bool caught = false;
  try {operation();} catch (const std::invalid_argument&) {caught = true;}
  require(caught, "invalid input was accepted");
}
void equal(pp::Split a, pp::Split b) {
  require(a.valid == b.valid, "validity differs");
  if (a.valid) require(a.feature == b.feature && a.threshold == b.threshold && a.left_size == b.left_size &&
    std::abs(a.score - b.score) < 1e-10 * std::max(1., std::abs(a.score)), "split differs");
}
int main() {
  try {
    std::string reason;
    if (!pp::cuda_available(reason)) {std::cout << "SKIP CUDA: " << reason << '\n'; return 77;}
    pp::Dataset data{513, 3, 7, {}, {}};
    for (std::size_t f = 0; f < data.cols; ++f)
      for (std::size_t i = 0; i < data.rows; ++i) data.x.push_back(f == 0 ? i % 2 : f == 1 ? i % 31 : 513 - i);
    for (std::size_t i = 0; i < data.rows; ++i) data.y.push_back(i % data.classes);
    for (bool profile : {false, true}) {
      pp::CudaSplitter gpu(data, profile);
      pp::Node node; node.features = {2, 0, 1};
      for (pp::Index i = 0; i < 513; ++i) node.samples.push_back(i);
      node.samples.push_back(0); node.samples.push_back(512);
      for (auto bad : {pp::Index(513), std::numeric_limits<pp::Index>::max()}) {
        for (auto position : {std::size_t(0), node.samples.size() - 1}) {
          auto invalid = node; invalid.samples[position] = bad;
          rejected([&] {gpu.split(invalid);});
          rejected([&] {gpu.class_counts(invalid);});
          equal(pp::cpu_split(data, node), gpu.split(node));
          require(gpu.class_counts(node) == pp::cpu_class_counts(data, node), "error flag/histogram was not reset");
          invalid.features.clear(); rejected([&] {gpu.split(invalid);});
          invalid.features = {0}; invalid.min_leaf = 1000; rejected([&] {gpu.split(invalid);});
        }
      }
      rejected([&] {gpu.split({{513}, {0}, 1});});
      // Same shape and allocation, different IDs. Plans may be cached, data may not.
      for (int repeat = 0; repeat < 6; ++repeat) {
        std::rotate(node.samples.begin(), node.samples.begin() + 17, node.samples.end());
        if (repeat % 2) node.samples[0] = 100;
        else node.samples[0] = 400;
        if (repeat % 3) node.features = {0, 2}; else node.features = {2, 1, 0};
        equal(pp::cpu_split(data, node), gpu.split(node));
        equal(pp::cpu_split(data, node), gpu.split(node)); // exact plan hit
      }
    }
    std::cout << "PASS GPU/CPU ID bounds, recovery after errors, terminal/empty-feature validation, changing inputs, plan hits and profiling\n";
  } catch (const std::exception& error) {std::cerr << "FAIL: " << error.what() << '\n'; return 1;}
}
