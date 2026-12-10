// Scalar search over the same packed candidates that CUDA receives.
#include "SplitBackend.h"

#include <algorithm>
#include <stdexcept>

namespace ranger {
namespace node_level {
namespace {

class CpuBackend final : public Backend {
public:
  std::vector<Split> search(const Batch& batch, Timing&) override {
    std::vector<Split> results(batch.nodes.size(), no_split);
    std::vector<unsigned> left_counts(batch.classes);
    for (std::size_t i = 0; i < batch.nodes.size(); ++i) {
      const auto& node = batch.nodes[i];
      for (std::size_t rank = 0; rank < node.feature_count; ++rank) {
        const auto& feature = batch.features[node.first_feature + rank];
        const auto offset = feature.offset;
        if (feature.bins) {
          std::fill(left_counts.begin(), left_counts.end(), 0);
          std::size_t left_samples = 0;
          for (std::size_t bin = 0; bin + 1 < feature.bins; ++bin) {
            double sum_left = 0, sum_right = 0;
            for (std::size_t label = 0; label < batch.classes; ++label) {
              const auto count = batch.histogram_counts[(offset + bin) * batch.classes + label];
              left_samples += count;
              left_counts[label] += count;
              const double left = left_counts[label];
              const double right = batch.class_counts[node.class_offset + label] - left_counts[label];
              sum_left += left * left;
              sum_right += right * right;
            }
            if (left_samples >= node.min_bucket && node.samples - left_samples >= node.min_bucket) {
              const auto split = candidate(rank, left_samples - 1, batch.histogram_values[offset + bin],
                  batch.histogram_values[offset + bin + 1], sum_left, sum_right, node.samples);
              if (better(split, results[i])) results[i] = split;
            }
          }
          continue;
        }
        std::fill(left_counts.begin(), left_counts.end(), 0);
        for (std::size_t pos = 0; pos + 1 < node.samples; ++pos) {
          ++left_counts[batch.labels[offset + pos]];
          const auto lo = batch.values[offset + pos];
          const auto hi = batch.values[offset + pos + 1];
          if (pos + 1 < node.min_bucket || node.samples - pos - 1 < node.min_bucket || lo == hi) {
            continue;
          }
          double sum_left = 0, sum_right = 0;
          for (std::size_t label = 0; label < batch.classes; ++label) {
            const double left = left_counts[label];
            const double right = batch.class_counts[node.class_offset + label] - left_counts[label];
            sum_left += left * left;
            sum_right += right * right;
          }
          const auto split = candidate(rank, pos, lo, hi, sum_left, sum_right, node.samples);
          if (better(split, results[i])) {
            results[i] = split;
          }
        }
      }
    }
    return results;
  }
};

} // namespace

std::size_t Backend::loadResident(const IndexCache&, const std::vector<unsigned>&) {
  throw std::logic_error("Resident split preparation requires CUDA");
}

void Backend::beginTree(const std::vector<unsigned>&) {
  throw std::logic_error("Device partition requires CUDA");
}

std::vector<unsigned> Backend::partition(const std::vector<PartitionTask>&, std::size_t, Timing&) {
  throw std::logic_error("Device partition requires CUDA");
}

std::unique_ptr<Backend> makeCpuBackend() {
  return std::make_unique<CpuBackend>();
}

#ifndef RANGER_NODE_LEVEL_CUDA
std::unique_ptr<Backend> makeCudaBackend(std::ostream&, int) {
  throw std::runtime_error("CUDA backend is unavailable in this build. Enable RANGER_NODE_LEVEL_CUDA.");
}
#endif

} // namespace node_level
} // namespace ranger
