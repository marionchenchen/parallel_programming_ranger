#include "pp/gpu_prepared_split.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

void require(bool value, const char* message) {if (!value) throw std::runtime_error(message);}
void equal(pp::Split a, pp::Split b) {
  require(a.valid == b.valid, "validity differs");
  if (a.valid) require(a.feature == b.feature && a.threshold == b.threshold && a.left_size == b.left_size &&
    std::abs(a.score - b.score) < 1e-10 * std::max(1., std::abs(a.score)), "split differs");
}
void rejected(std::function<void()> operation) {
  bool caught = false;
  try {operation();} catch (const std::invalid_argument&) {caught = true;}
  require(caught, "invalid device input accepted");
}
int main() {
  try {
    std::string reason;
    if (!pp::cuda_available(reason)) {std::cout << "SKIP CUDA: " << reason << '\n'; return 77;}
    std::mt19937 rng(53);
    pp::Dataset data{4097, 5, 7, {}, {}};
    for (std::size_t i = 0; i < data.rows * data.cols; ++i) data.x.push_back(int(rng() % 31) - 15);
    for (std::size_t i = 0; i < data.rows; ++i) data.y.push_back(rng() % data.classes);
    std::size_t checked = 0;
    for (bool profile : {false, true}) {
      pp::GpuPreparedSplitter gpu(data, profile);
      pp::Node root; root.features = {4, 0, 4, 2, 1}; // duplicate feature, ordered ties
      for (std::size_t i = 0; i < 5000; ++i) root.samples.push_back(rng() % data.rows);
      using Entry = std::pair<pp::Node, pp::GpuPreparedSplitter::DeviceNode>;
      std::vector<Entry> pending;
      pending.emplace_back(root, gpu.upload_node(root.samples));
      while (!pending.empty() && checked < (profile ? 150 : 75)) {
        auto entry = std::move(pending.back()); pending.pop_back();
        auto& node = entry.first; auto& resident = entry.second;
        require(gpu.download_node(resident) == node.samples, "device IDs/order/multiplicity differ");
        auto expected = pp::cpu_split(data, node);
        auto actual = gpu.split(resident, node.features, node.min_leaf);
        equal(expected, actual); ++checked;
        if (actual.valid && node.samples.size() >= 4) {
          pp::Node left, right; left.features = right.features = node.features;
          std::reverse(left.features.begin(), left.features.end());
          for (auto id : node.samples)
            (data.x[actual.feature * data.rows + id] <= actual.threshold ? left.samples : right.samples).push_back(id);
          auto children = gpu.partition(resident, actual);
          require(gpu.download_node(children.first) == left.samples, "left stable partition differs");
          require(gpu.download_node(children.second) == right.samples, "right stable partition differs");
          // Parent remains valid after children allocate their buffers.
          require(gpu.download_node(resident) == node.samples, "parent overwritten");
          pending.emplace_back(std::move(left), std::move(children.first));
          pending.emplace_back(std::move(right), std::move(children.second));
        }
      }
      rejected([&] {gpu.upload_node({0, 4097});});
      rejected([&] {gpu.split({}, {0});});
      auto resident = gpu.upload_node(root.samples);
      rejected([&] {gpu.split(resident, {5});});
      rejected([&] {gpu.split(resident, {0}, 0);});
      auto actual = gpu.split(resident, root.features);
      ++actual.left_size;
      rejected([&] {gpu.partition(resident, actual);});
      pp::GpuPreparedSplitter other(data);
      rejected([&] {other.split(resident, {0});});
      auto empty = gpu.upload_node({});
      require(!gpu.split(empty, {0}).valid && gpu.download_node(empty).empty(), "empty node differs");
    }
    pp::GpuPreparedSplitter::DeviceNode orphan;
    {pp::GpuPreparedSplitter temporary(data); orphan = temporary.upload_node({1, 1, 2});}
    require(orphan.size() == 3, "node lifetime tied to splitter");
    std::cout << "PASS " << checked << " resident splits; stable recursive partition, bootstrap duplicates, profiling, ownership, invalid inputs and node lifetime\n";
  } catch (const std::exception& error) {std::cerr << "FAIL: " << error.what() << '\n'; return 1;}
}
