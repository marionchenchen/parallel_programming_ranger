#include "HybridBackend.h"
#include "Run.h"
#include "pp/split.hpp"

#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ranger {
namespace hybrid {
namespace {

using namespace node_level;

void check(cudaError_t error, const char* action) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(error));
  }
}

class HybridBackend final : public Backend {
public:
  explicit HybridBackend(std::unique_ptr<Backend> node_api) : node_api(std::move(node_api)) {}
  ~HybridBackend() override { cudaFree(device_features); }

  std::size_t loadResident(const IndexCache& cache, const std::vector<unsigned>& response) override {
    const auto bytes = node_api->loadResident(cache, response);
    if (cache.x_rows == 0) {
      throw std::logic_error("The data-level API needs the column-major feature values");
    }
    pp::Dataset dataset;
    dataset.rows = cache.x_rows;
    dataset.cols = cache.x_columns.size() / cache.x_rows;
    if (dataset.cols > std::numeric_limits<std::uint16_t>::max()) {
      throw std::invalid_argument("The data-level API supports at most 65535 features");
    }
    dataset.classes = *std::max_element(response.begin(), response.end()) + 1;
    dataset.x = cache.x_columns;
    dataset.y.assign(response.begin(), response.end());
    data_api = std::make_unique<pp::CudaSplitter>(dataset);
    return bytes + dataset.x.size() * sizeof(double) + dataset.y.size() * sizeof(pp::Index);
  }

  std::vector<Split> search(const Batch& batch, Timing& timing) override {
    std::vector<std::size_t> large, small;
    for (std::size_t n = 0; n < batch.nodes.size(); ++n) {
      (usesDataLevel(batch, batch.nodes[n]) ? large : small).push_back(n);
    }

    // Node-level API: all small nodes of the level in one call.
    std::vector<Split> output(batch.nodes.size(), no_split);
    if (!small.empty()) {
      const auto results = node_api->search(select(batch, small), timing);
      for (std::size_t i = 0; i < small.size(); ++i) output[small[i]] = results[i];
    }

    // Data-level API: one call per large node.
    if (!large.empty()) {
      const auto start = Clock::now();
      if (batch.device_samples) uploadFeatures(batch, large);
      std::size_t offset = 0;
      for (const auto n : large) {
        output[n] = searchLarge(batch, batch.nodes[n], offset);
        offset += batch.nodes[n].feature_count;
      }
      timing.data_level_calls += large.size();
      timing.data_level_search += elapsed(start);
    }
    return output;
  }

  void release() override {
    data_api.reset();
    check(cudaFree(device_features), "release data-level features");
    device_features = nullptr;
    feature_capacity = 0;
    node_api->release();
  }

  // Samples belong to the node-level backend, so partitioning does too.
  void beginTree(const std::vector<unsigned>& rows) override { node_api->beginTree(rows); }
  std::vector<unsigned> partition(const std::vector<PartitionTask>& tasks, std::size_t classes, Timing& timing) override {
    return node_api->partition(tasks, classes, timing);
  }
  void setPartitionThreshold(std::size_t threshold) override { node_api->setPartitionThreshold(threshold); }
  const unsigned* deviceSamples() const override { return node_api->deviceSamples(); }

private:
  // With host samples, nodes below 64 samples carry packed values instead of sample rows: they stay node-level.
  static bool usesDataLevel(const Batch& batch, const Node& node) {
    if (!node.chunked || node.feature_count == 0) return false;
    const auto& feature = batch.features[node.first_feature];
    return batch.device_samples || feature.sorted || feature.resident;
  }

  // The batch restricted to some of its nodes, as if only those had been appended.
  static Batch select(const Batch& batch, const std::vector<std::size_t>& chosen) {
    Batch part;
    part.classes = batch.classes;
    part.device_samples = batch.device_samples;
    part.values = batch.values;
    part.labels = batch.labels;
    part.histogram_values = batch.histogram_values;
    part.histogram_counts = batch.histogram_counts;
    part.sample_rows = batch.sample_rows;
    // Sort segments are stored in feature order, one per GPU-sorted feature.
    std::vector<std::size_t> first_segment(batch.nodes.size() + 1, 0);
    for (std::size_t n = 0; n < batch.nodes.size(); ++n) {
      const auto& node = batch.nodes[n];
      first_segment[n + 1] = first_segment[n];
      for (std::size_t rank = 0; rank < node.feature_count; ++rank) {
        first_segment[n + 1] += batch.features[node.first_feature + rank].sorted;
      }
    }
    for (const auto n : chosen) {
      auto node = batch.nodes[n];
      auto segment = first_segment[n];
      const auto first_feature = part.features.size();
      for (std::size_t rank = 0; rank < node.feature_count; ++rank) {
        auto feature = batch.features[node.first_feature + rank];
        if (feature.sorted) {
          auto sort = batch.segments[segment++];
          sort.key_offset = feature.offset = part.sorted_total;
          part.sorted_total += sort.samples;
          part.segments.push_back(sort);
        }
        part.features.push_back(feature);
      }
      const auto counts = batch.class_counts.begin() + node.class_offset;
      node.class_offset = part.class_counts.size();
      part.class_counts.insert(part.class_counts.end(), counts, counts + batch.classes);
      node.first_feature = first_feature;
      node.chunked = false;
      part.nodes.push_back(node);
    }
    return part;
  }

  void uploadFeatures(const Batch& batch, const std::vector<std::size_t>& large) {
    std::vector<std::uint16_t> ids;
    for (const auto n : large) {
      const auto& node = batch.nodes[n];
      for (std::size_t rank = 0; rank < node.feature_count; ++rank) {
        ids.push_back(static_cast<std::uint16_t>(batch.features[node.first_feature + rank].id));
      }
    }
    if (ids.size() > feature_capacity) {
      check(cudaFree(device_features), "release data-level features");
      device_features = nullptr;
      feature_capacity = 0;
      check(cudaMalloc(&device_features, ids.size() * sizeof(std::uint16_t)), "allocate data-level features");
      feature_capacity = ids.size();
    }
    check(cudaMemcpy(device_features, ids.data(), ids.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice),
        "upload data-level features");
  }

  Split searchLarge(const Batch& batch, const Node& node, std::size_t feature_offset) {
    std::vector<pp::Index> features(node.feature_count);
    for (std::size_t rank = 0; rank < node.feature_count; ++rank) {
      features[rank] = static_cast<pp::Index>(batch.features[node.first_feature + rank].id);
    }
    pp::Split split;
    if (batch.device_samples) {
      // Zero copy: the API reads the node's samples where the node-level partition left them.
      if (node.min_bucket != 1) {
        throw std::invalid_argument("The data-level API supports only --minbucket 1 with --split-partition device. "
            "Use --split-hybrid-engine chunked or --split-partition host");
      }
      split = data_api->split_device(node_api->deviceSamples() + node.sample_offset, true,
          static_cast<pp::Index>(node.samples), device_features + feature_offset, features).split;
    } else {
      const auto first = batch.sample_rows.begin() + node.sample_offset;
      split = data_api->split({{first, first + node.samples}, features, static_cast<pp::Index>(node.min_bucket)});
    }
    if (!split.valid) return no_split;
    const auto rank = std::find(features.begin(), features.end(), split.feature) - features.begin();
    return {static_cast<std::size_t>(rank), split.left_size - std::size_t(1), split.threshold, split.score};
  }

  std::unique_ptr<Backend> node_api;
  std::unique_ptr<pp::CudaSplitter> data_api;
  std::uint16_t* device_features = nullptr;
  std::size_t feature_capacity = 0;
};

} // namespace

std::unique_ptr<Backend> makeHybridBackend(std::unique_ptr<Backend> node_api) {
  return std::make_unique<HybridBackend>(std::move(node_api));
}

} // namespace hybrid
} // namespace ranger
