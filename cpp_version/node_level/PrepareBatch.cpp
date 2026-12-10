// Pack Ranger node spans into the sorted, occurrence-preserving search layout.
#include "Run.h"
#include "Data.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ranger {
namespace node_level {

void IndexCache::build(const Data& data) {
  stride = 0;
  values.clear();
  columns.assign(data.getNumCols(), 0);
  for (std::size_t col = 0; col < data.getNumCols(); ++col) {
    const auto count = data.getNumUniqueDataValues(col);
    if (count <= max_histogram_values) {
      columns[col] = stride++;
      for (std::size_t rank = 0; rank < max_histogram_values; ++rank) {
        values.push_back(rank < count ? data.getUniqueDataValue(col, rank) : 0);
      }
    }
  }
  ranks.resize(data.getNumRows() * stride);
  for (std::size_t row = 0; row < data.getNumRows(); ++row) {
    for (std::size_t col = 0; col < data.getNumCols(); ++col) {
      if (data.getNumUniqueDataValues(col) <= max_histogram_values) {
        ranks[row * stride + columns[col]] = static_cast<unsigned char>(data.getIndex(row, col));
      }
    }
  }
}

void IndexCache::build_sort(const Data& data, bool all_columns) {
  sort_stride = 0;
  max_sort_bits = 0;
  sort_columns.assign(data.getNumCols(), -1);
  sort_value_offsets.assign(data.getNumCols(), 0);
  sort_values.clear();
  for (std::size_t col = 0; col < data.getNumCols(); ++col) {
    const auto count = data.getNumUniqueDataValues(col);
    if (all_columns && count > max_sort_ranks) {
      throw std::invalid_argument("Device partition supports at most 2^24 distinct values per feature");
    }
    if ((all_columns || count > max_histogram_values) && count <= max_sort_ranks) {
      sort_columns[col] = static_cast<long>(sort_stride++);
      sort_value_offsets[col] = sort_values.size();
      for (std::size_t rank = 0; rank < count; ++rank) {
        sort_values.push_back(data.getUniqueDataValue(col, rank));
      }
      std::size_t bits = 1;
      while ((std::size_t(1) << bits) < count) ++bits;
      max_sort_bits = std::max(max_sort_bits, bits);
    }
  }
  sort_ranks.resize(data.getNumRows() * sort_stride);
  for (std::size_t row = 0; row < data.getNumRows(); ++row) {
    for (std::size_t col = 0; col < data.getNumCols(); ++col) {
      if (sort_columns[col] >= 0) {
        sort_ranks[row * sort_stride + sort_columns[col]] = static_cast<unsigned>(data.getIndex(row, col));
      }
    }
  }
}

void IndexCache::build_partition(const Data& data) {
  x_rows = data.getNumRows();
  x_columns.resize(x_rows * data.getNumCols());
  for (std::size_t col = 0; col < data.getNumCols(); ++col) {
    for (std::size_t row = 0; row < x_rows; ++row) {
      x_columns[col * x_rows + row] = data.get_x(row, col);
    }
  }
}

void appendNodeDevice(Batch& batch, std::size_t id, const Data& data, const unsigned* class_counts,
    std::size_t begin, std::size_t samples, const std::vector<std::size_t>& features, std::size_t min_bucket,
    const IndexCache& cache) {
  const auto class_offset = batch.class_counts.size();
  batch.nodes.push_back({id, batch.features.size(), features.size(), samples, min_bucket, class_offset, begin});
  batch.class_counts.insert(batch.class_counts.end(), class_counts, class_counts + batch.classes);
  for (auto feature : features) {
    batch.features.push_back({feature, 0});
    auto& descriptor = batch.features.back();
    const auto unique = data.getNumUniqueDataValues(feature);
    if (unique > 0 && unique <= max_histogram_values && samples >= 64 && unique * batch.classes <= samples) {
      descriptor.offset = cache.columns[feature];
      descriptor.bins = unique;
      descriptor.resident = true;
    } else {
      descriptor.sorted = true;
      descriptor.offset = batch.sorted_total;
      descriptor.value_offset = cache.sort_value_offsets[feature];
      batch.segments.push_back({begin, samples, static_cast<std::size_t>(cache.sort_columns[feature]), batch.sorted_total});
      batch.sorted_total += samples;
    }
  }
}

void appendNode(Batch& batch, std::size_t id, const Data& data,
    const std::vector<unsigned>& response, const std::vector<std::size_t>& samples,
    std::size_t begin, std::size_t end, const std::vector<std::size_t>& features,
    std::size_t min_bucket, bool indexed, PrepareTiming* timing, bool compressed, PrepOptimization optimization, const IndexCache* cache) {
  const auto class_offset = batch.class_counts.size();
  batch.nodes.push_back({id, batch.features.size(), features.size(), end - begin, min_bucket, class_offset});
  batch.class_counts.resize(class_offset + batch.classes);
  for (auto pos = begin; pos < end; ++pos) {
    ++batch.class_counts[class_offset + response[samples[pos]]];
  }

  const auto clock = [timing] { return timing ? Clock::now() : Clock::time_point{}; };
  const auto eligible = [&](std::size_t unique) {
    return unique > 0 && unique <= max_histogram_values && end - begin >= 64 &&
        unique * batch.classes <= end - begin;
  };
  const bool resident = usesResident(optimization) && batch.classes <= 32;
  const bool gpu_sort = (optimization == PrepOptimization::gpusort || optimization == PrepOptimization::chunked) && resident;
  const bool fused = optimization != PrepOptimization::none;
  const bool rank_sort = optimization == PrepOptimization::ranked || usesResident(optimization);
  std::vector<std::pair<double, unsigned>> ordered;
  std::vector<std::pair<std::size_t, unsigned>> ordered_ranks;
  std::vector<unsigned> counts;
  struct CountWork {
    std::size_t column, bins, offset;
  };
  std::vector<CountWork> work;
  std::vector<unsigned> fused_counts;
  if (fused && !resident) {
    const auto start = clock();
    for (auto feature : features) {
      const auto bins = data.getNumUniqueDataValues(feature);
      if (eligible(bins)) {
        work.push_back({cache->columns[feature], bins, fused_counts.size()});
        fused_counts.resize(fused_counts.size() + bins * batch.classes);
      }
    }
    if (!work.empty()) {
      for (auto pos = begin; pos < end; ++pos) {
        const auto row = samples[pos];
        const auto label = response[row];
        const auto* indices = cache->ranks.data() + row * cache->stride;
        for (const auto& task : work) {
          const auto value = indices[task.column];
          if (task.bins == 2) {
            // Count the second value directly; the node totals give the first.
            fused_counts[task.offset + batch.classes + label] += value;
          } else {
            ++fused_counts[task.offset + value * batch.classes + label];
          }
        }
      }
      for (const auto& task : work) {
        if (task.bins == 2) {
          for (std::size_t label = 0; label < batch.classes; ++label) {
            fused_counts[task.offset + label] = batch.class_counts[class_offset + label] -
                fused_counts[task.offset + batch.classes + label];
          }
        }
      }
    }
    if (timing) timing->index += elapsed(start);
  }

  bool mapped = false;
  std::size_t work_index = 0;
  const auto map_samples = [&] {
    if (!mapped) {
      batch.nodes.back().sample_offset = batch.sample_rows.size();
      batch.sample_rows.insert(batch.sample_rows.end(), samples.begin() + begin, samples.begin() + end);
      mapped = true;
    }
  };
  for (auto feature : features) {
    batch.features.push_back({feature, batch.values.size()});
    const auto unique = indexed ? data.getNumUniqueDataValues(feature) : 0;
    // Bound dense histogram work for the first experiment.
    if (eligible(unique)) {
      auto start = clock();
      if (resident) {
        map_samples();
        auto& descriptor = batch.features.back();
        descriptor.offset = cache->columns[feature];
        descriptor.bins = unique;
        descriptor.resident = true;
        if (timing) {
          ++timing->indexed_features;
          timing->pack += elapsed(start);
        }
        continue;
      }
      if (fused) {
        const auto offset = work[work_index++].offset;
        counts.assign(fused_counts.begin() + offset, fused_counts.begin() + offset + unique * batch.classes);
      } else {
        counts.assign(unique * batch.classes, 0);
        for (auto pos = begin; pos < end; ++pos) {
          auto row = samples[pos];
          ++counts[data.getIndex(row, feature) * batch.classes + response[row]];
        }
      }
      if (timing) {
        timing->index += elapsed(start);
        ++timing->indexed_features;
      }
      start = clock();
      if (compressed) {
        auto& descriptor = batch.features.back();
        descriptor.offset = batch.histogram_values.size();
        for (std::size_t value = 0; value < unique; ++value) {
          const auto first = counts.begin() + value * batch.classes;
          const auto last = first + batch.classes;
          if (std::any_of(first, last, [](unsigned count) { return count != 0; })) {
            batch.histogram_values.push_back(data.getUniqueDataValue(feature, value));
            batch.histogram_counts.insert(batch.histogram_counts.end(), first, last);
            ++descriptor.bins;
          }
        }
        if (timing) timing->pack += elapsed(start);
        continue;
      }
      for (std::size_t value = 0; value < unique; ++value) {
        const auto x = data.getUniqueDataValue(feature, value);
        for (std::size_t label = 0; label < batch.classes; ++label) {
          const auto count = counts[value * batch.classes + label];
          if (count > 0) {
            batch.values.insert(batch.values.end(), count, x);
            batch.labels.insert(batch.labels.end(), count, static_cast<unsigned>(label));
          }
        }
      }
      if (timing) timing->pack += elapsed(start);
      continue;
    }

    auto start = clock();
    if (gpu_sort && end - begin >= gpu_sort_min_samples && cache->sort_columns[feature] >= 0) {
      // The GPU gathers, sorts and scans this feature from resident ranks.
      map_samples();
      auto& descriptor = batch.features.back();
      descriptor.sorted = true;
      descriptor.offset = batch.sorted_total;
      descriptor.value_offset = cache->sort_value_offsets[feature];
      batch.segments.push_back({batch.nodes.back().sample_offset, end - begin,
          static_cast<std::size_t>(cache->sort_columns[feature]), batch.sorted_total});
      batch.sorted_total += end - begin;
      if (timing) timing->pack += elapsed(start);
      continue;
    }
    const auto fallback_start = start;
    const auto record_sort = [&] {
      if (timing && timing->profile_cardinality) {
        const auto size_bin = std::upper_bound(node_size_edges, node_size_edges + 5, end - begin) - node_size_edges - 1;
        const auto value_bin = std::upper_bound(cardinality_edges, cardinality_edges + 5, unique) - cardinality_edges - 1;
        auto& bucket = timing->sorting[size_bin * 5 + value_bin];
        ++bucket.features;
        bucket.ms += elapsed(fallback_start);
      }
    };
    if (rank_sort) {
      ordered_ranks.resize(end - begin);
      for (auto pos = begin; pos < end; ++pos) {
        auto row = samples[pos];
        ordered_ranks[pos - begin] = {data.getIndex(row, feature), response[row]};
      }
      if (timing) timing->gather += elapsed(start);
      start = clock();
      std::sort(ordered_ranks.begin(), ordered_ranks.end());
      if (timing) {
        timing->sort += elapsed(start);
        ++timing->sorted_features;
      }
      start = clock();
      for (const auto& value : ordered_ranks) {
        batch.values.push_back(data.getUniqueDataValue(feature, value.first));
        batch.labels.push_back(value.second);
      }
      if (timing) timing->pack += elapsed(start);
      record_sort();
      continue;
    }
    ordered.resize(end - begin);
    for (auto pos = begin; pos < end; ++pos) {
      auto row = samples[pos];
      ordered[pos - begin] = {data.get_x(row, feature), response[row]};
    }
    if (timing) timing->gather += elapsed(start);
    start = clock();
    std::sort(ordered.begin(), ordered.end());
    if (timing) {
      timing->sort += elapsed(start);
      ++timing->sorted_features;
    }
    start = clock();
    for (const auto& value : ordered) {
      batch.values.push_back(value.first);
      batch.labels.push_back(value.second);
    }
    if (timing) timing->pack += elapsed(start);
    record_sort();
  }
}

} // namespace node_level
} // namespace ranger
