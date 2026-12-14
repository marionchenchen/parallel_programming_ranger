// Collect a complete ready level, then reuse Ranger's split application.
#include "Run.h"
#include "TreeClassification.h"

#include <algorithm>
#include <stdexcept>

namespace ranger {

void TreeClassification::growBatchedNodes(node_level::Run& run) {
  using namespace node_level;
  if (run.device_partition) {
    growDeviceNodes(run);
    return;
  }
  depth = 0;
  for (std::size_t first = 0, end = 1; first < end; ++depth) {
    const auto started = Clock::now();
    Level profile{run.tree, depth, end - first};
    profile.preparation.profile_cardinality = run.profile_cardinality;
    Batch batch;
    batch.classes = class_values->size();
    std::vector<std::size_t> candidates;
    std::vector<double> fallback_predictions;

    for (auto node = first; node < end; ++node) {
      candidates.clear();
      // Native Ranger draws candidates even for terminal nodes.
      createPossibleSplitVarSubset(candidates);
      if (stopBeforeSearch(node)) {
        continue;
      }
      const auto samples = end_pos[node] - start_pos[node];
      if (samples / 2 < (*min_bucket)[0]) {
        split_values[node] = estimate(node);
      } else {
        appendNode(batch, node, *data, *response_classIDs, sampleIDs,
            start_pos[node], end_pos[node], candidates, (*min_bucket)[0], run.indexed,
            run.profile.empty() ? nullptr : &profile.preparation, run.compressed, run.optimization, &run.cache);
        batch.nodes.back().chunked = run.dataLevel(samples);  //hybrid function
        // A no-split leaf can tie on class counts. Estimate at the original
        // RNG position, immediately after this node draws its candidates.
        auto counts = batch.class_counts.begin() + batch.nodes.back().class_offset;
        auto majority = std::max_element(counts, batch.class_counts.end());
        fallback_predictions.push_back(std::count(counts, batch.class_counts.end(), *majority) > 1
            ? estimate(node) : (*class_values)[majority - counts]);
      }
    }
    profile.prepare = elapsed(started);

    auto start = Clock::now();
    std::vector<Split> results;
    if (!batch.nodes.empty()) {
      results = run.backend->search(batch, profile.device);
    }
    profile.search = elapsed(start);

    if (run.reference && !batch.nodes.empty()) {
      start = Clock::now();
      Timing ignored;
      Batch reference_batch;
      const Batch* reference_input = &batch;
      if (run.optimization != PrepOptimization::none) {
        reference_batch.classes = batch.classes;
        for (const auto& node : batch.nodes) {
          std::vector<std::size_t> features;
          for (std::size_t rank = 0; rank < node.feature_count; ++rank) {
            const auto& feature = batch.features[node.first_feature + rank];
            features.push_back(feature.id);
          }
          appendNode(reference_batch, node.id, *data, *response_classIDs, sampleIDs,
              start_pos[node.id], end_pos[node.id], features, node.min_bucket);
        }
        reference_input = &reference_batch;
      }
      const auto expected = run.reference->search(*reference_input, ignored);
      for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& a = expected[i];
        const auto& b = results[i];
        if (a.score != b.score || (a.score >= 0 &&
            (a.rank != b.rank || a.position != b.position || a.threshold != b.threshold))) {
          throw std::runtime_error("Split mismatch at tree " + std::to_string(run.tree) +
              ", node " + std::to_string(batch.nodes[i].id));
        }
      }
      run.checked += expected.size();
      profile.verify = elapsed(start);
    }

    start = Clock::now();
    for (std::size_t i = 0; i < results.size(); ++i) {
      const auto& node = batch.nodes[i];
      const auto& split = results[i];
      if (split.score < 0) {
        split_values[node.id] = fallback_predictions[i];
      } else {
        split_varIDs[node.id] = batch.features[node.first_feature + split.rank].id;
        split_values[node.id] = split.threshold;
        nan_go_right = false;
        applySplit(node.id);
      }
    }
    profile.apply = elapsed(start);
    if (!run.profile.empty()) {
      profile.searched = batch.nodes.size();
      profile.packed = batch.values.size();
      profile.histogram_values = batch.histogram_values.size();
      if (!batch.nodes.empty()) {
        profile.min_samples = batch.nodes.front().samples;
        for (const auto& node : batch.nodes) {
          run.nodes.push_back({run.tree, depth, node.id, node.samples, batch.nodes.size(), node.chunked});
          profile.data_level_nodes += node.chunked;
          profile.min_samples = std::min(profile.min_samples, node.samples);
          profile.max_samples = std::max(profile.max_samples, node.samples);
        }
      }
      profile.total = elapsed(started);
      run.levels.push_back(profile);
    }
    first = end;
    end = split_varIDs.size();
  }
}

//node-level function
// Samples stay on the GPU. Class counts, child sizes and sample order come back from the device,
// so the host never walks a node's samples after the root counts.
void TreeClassification::growDeviceNodes(node_level::Run& run) {
  using namespace node_level;
  const auto classes = class_values->size();
  if (classes > 32) {
    throw std::invalid_argument("Device partition supports at most 32 classes");
  }
  for (std::size_t id = 0; id < data->getNumCols(); ++id) {
    if (!data->isOrderedVariable(id)) {
      throw std::invalid_argument("Device partition requires ordered features");
    }
  }
  std::vector<unsigned> node_counts(classes, 0);
  for (const auto id : sampleIDs) {
    ++node_counts[(*response_classIDs)[id]];
  }
  run.backend->beginTree(std::vector<unsigned>(sampleIDs.begin(), sampleIDs.end()));

  depth = 0;
  for (std::size_t first = 0, end = 1; first < end; ++depth) {
    const auto started = Clock::now();
    Level profile{run.tree, depth, end - first};
    Batch batch;
    batch.classes = classes;
    batch.device_samples = true;
    std::vector<std::size_t> candidates;
    std::vector<double> fallback_predictions;

    for (auto node = first; node < end; ++node) {
      candidates.clear();
      // Native Ranger draws candidates even for terminal nodes.
      createPossibleSplitVarSubset(candidates);
      const unsigned* counts = node_counts.data() + node * classes;
      if (stopBeforeSearchCounts(node, counts)) {
        continue;
      }
      const auto samples = end_pos[node] - start_pos[node];
      if (samples / 2 < (*min_bucket)[0]) {
        split_values[node] = estimateCounts(counts);
      } else {
        appendNodeDevice(batch, node, *data, counts, start_pos[node], samples, candidates, (*min_bucket)[0], run.cache);
        batch.nodes.back().chunked = run.dataLevel(samples);  //hybrid function
        // A no-split leaf can tie on class counts. Estimate at the original RNG position.
        const auto majority = std::max_element(counts, counts + classes);
        fallback_predictions.push_back(std::count(counts, counts + classes, *majority) > 1
            ? estimateCounts(counts) : (*class_values)[majority - counts]);
      }
    }
    profile.prepare = elapsed(started);

    auto start = Clock::now();
    std::vector<Split> results;
    if (!batch.nodes.empty()) {
      results = run.backend->search(batch, profile.device);
    }
    profile.search = elapsed(start);

    start = Clock::now();
    std::vector<PartitionTask> tasks;
    std::vector<std::size_t> split_nodes;
    for (std::size_t i = 0; i < results.size(); ++i) {
      const auto& node = batch.nodes[i];
      const auto& split = results[i];
      if (split.score < 0) {
        split_values[node.id] = fallback_predictions[i];
      } else {
        const auto column = batch.features[node.first_feature + split.rank].id;
        split_varIDs[node.id] = column;
        split_values[node.id] = split.threshold;
        nan_go_right = false;
        tasks.push_back({start_pos[node.id], node.samples, column, split.threshold, split.position + 1});
        split_nodes.push_back(node.id);
      }
    }
    if (!tasks.empty()) {
      const auto left_counts = run.backend->partition(tasks, classes, profile.device);
      for (std::size_t t = 0; t < tasks.size(); ++t) {
        const auto id = split_nodes[t];
        const std::vector<unsigned> parent(node_counts.begin() + id * classes, node_counts.begin() + (id + 1) * classes);
        std::size_t left_total = 0;
        for (std::size_t c = 0; c < classes; ++c) left_total += left_counts[t * classes + c];
        if (left_total != tasks[t].left) {
          throw std::runtime_error("Device partition disagrees with split search at tree " +
              std::to_string(run.tree) + ", node " + std::to_string(id));
        }
        applySplitCounted(id, tasks[t].left);
        node_counts.resize(split_varIDs.size() * classes);
        const auto left = child_nodeIDs[0][id], right = child_nodeIDs[1][id];
        for (std::size_t c = 0; c < classes; ++c) {
          node_counts[left * classes + c] = left_counts[t * classes + c];
          node_counts[right * classes + c] = parent[c] - left_counts[t * classes + c];
        }
      }
    }
    profile.apply = elapsed(start);
    if (!run.profile.empty()) {
      profile.searched = batch.nodes.size();
      profile.packed = batch.sorted_total;
      if (!batch.nodes.empty()) {
        profile.min_samples = batch.nodes.front().samples;
        for (const auto& node : batch.nodes) {
          run.nodes.push_back({run.tree, depth, node.id, node.samples, batch.nodes.size(), node.chunked});
          profile.data_level_nodes += node.chunked;
          profile.min_samples = std::min(profile.min_samples, node.samples);
          profile.max_samples = std::max(profile.max_samples, node.samples);
        }
      }
      profile.total = elapsed(started);
      run.levels.push_back(profile);
    }
    first = end;
    end = split_varIDs.size();
  }
}

} // namespace ranger
