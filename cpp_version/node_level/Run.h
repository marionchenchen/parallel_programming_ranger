// Training-run ownership, backend selection and buffered profiling.
#pragma once

#include "SplitBackend.h"
#include <chrono>
#include <string>

namespace ranger {
namespace node_level {

using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

enum class Mode { native, cpu, cuda, verify };

struct Level {
  std::size_t tree, depth, ready, searched = 0, packed = 0, min_samples = 0, max_samples = 0;
  std::size_t data_level_nodes = 0;  //hybrid function
  double prepare = 0, search = 0, verify = 0, apply = 0, total = 0;
  std::size_t histogram_values = 0;
  Timing device;
  PrepareTiming preparation;
};

struct NodeRecord {
  std::size_t tree, depth, id, samples, batch_size;
  bool data_level = false;  //hybrid function
};

struct TreeRecord {
  double ms = 0;
  std::size_t nodes = 0;
};

struct Run {
  Mode mode;
  std::string profile;
  bool profile_cardinality = false;
  bool indexed = false;
  bool compressed = false;
  bool device_partition = false;
  double index_build = 0, rank_cache_build = 0, resident_upload = 0;
  //hybrid function: all cache building and uploads before the first tree, excluding CUDA context warm-up
  double data_setup = 0;
  std::size_t resident_bytes = 0;
  PrepOptimization optimization = PrepOptimization::none;
  //hybrid function: with gpusort, nodes with more than hybrid_threshold samples use data-level
  // (chunked) search, the others stay node-level (one block per node).
  bool hybrid = false;
  std::size_t hybrid_threshold = 0;
  // Data-level nodes go to the pp::CudaSplitter API (cpp_version/hybrid) instead of the built-in chunked scan.
  bool hybrid_api = false;
  //hybrid function: device partition of nodes with more than partition_threshold samples uses many blocks
  bool hybrid_partition = false;
  std::size_t partition_threshold = 0;
  bool dataLevel(std::size_t samples) const {
    return optimization == PrepOptimization::chunked || (hybrid && samples > hybrid_threshold);
  }
  const Data* indexed_data = nullptr;
  const std::vector<unsigned>* labels = nullptr;
  IndexCache cache;
  std::unique_ptr<Backend> backend, reference;
  std::size_t tree = 0;
  std::size_t checked = 0;
  double load = 0, init = 0, tree_init = 0, warmup = 0, validation = 0, grow = 0, cleanup = 0, oob = 0;
  std::vector<TreeRecord> trees;
  std::vector<Level> levels;
  std::vector<NodeRecord> nodes;

  bool batched() const { return mode != Mode::native; }
  void initialize(std::ostream& log);
  void write() const;
};

} // namespace node_level
} // namespace ranger
