// Shared descriptors and search interface for numeric classification splits.
#pragma once

#include <array>
#include <cstddef>
#include <iosfwd>
#include <memory>
#include <vector>

namespace ranger {
class Data;

namespace node_level {

struct Node {
  std::size_t id, first_feature, feature_count, samples, min_bucket, class_offset;
  std::size_t sample_offset = 0;
  //hybrid function: data-level node. Its resident and GPU-sorted features are split into chunks
  // scanned by many blocks; otherwise one block scans the whole node (node-level).
  bool chunked = false;
};

constexpr std::size_t max_histogram_values = 32;

struct Feature {
  std::size_t id, offset;
  // Zero bins selects the sorted occurrence layout. Otherwise offset indexes histogram values.
  std::size_t bins = 0;
  bool resident = false;
  // GPU-sorted high-cardinality feature: offset indexes the level's sorted keys,
  // value_offset indexes the resident unique-value table.
  bool sorted = false;
  std::size_t value_offset = 0;
};

// One GPU sort job: a node's sample rows ordered by one high-cardinality column.
struct SortSegment {
  std::size_t sample_offset, samples, column, key_offset;
};

// One GPU-sorted feature scan, split into fixed chunks that run as separate blocks.
struct SortJob {
  std::size_t key_offset, samples, value_offset, rank, node;
  unsigned chunk_begin;
};
constexpr unsigned scan_threads = 128, scan_items = 8, scan_chunk = scan_threads * scan_items;

// One resident low-cardinality histogram, accumulated by several blocks and then scanned by one warp.
struct HistJob {
  std::size_t column, bins, rank, node, sample_offset, samples, hist_offset;
  unsigned chunk_begin;
};
constexpr unsigned hist_threads = 256, hist_chunk = 4096;

// Move one node's samples: x[column] <= threshold goes left, keeping the first `left` slots for them.
struct PartitionTask {
  std::size_t start, count, column;
  double threshold;
  std::size_t left;
};

struct Batch {
  std::vector<Node> nodes;
  std::vector<Feature> features;
  // Each feature owns a sorted span of values and matching class IDs. Every
  // bootstrap occurrence owns one entry, even when row IDs repeat.
  std::vector<double> values;
  std::vector<unsigned> labels;
  std::vector<unsigned> class_counts;
  std::vector<double> histogram_values;
  std::vector<unsigned> histogram_counts;
  std::vector<unsigned> sample_rows;
  std::vector<SortSegment> segments;
  std::size_t sorted_total = 0;
  // Samples live on the GPU: nodes address them through sample_offset (their Ranger start position).
  bool device_samples = false;
  std::size_t classes = 0;
};

struct Split {
  std::size_t rank, position;
  double threshold, score;
};

constexpr Split no_split{0, 0, 0, -1};

#ifdef __CUDACC__
#define RANGER_SPLIT_HD __host__ __device__
#else
#define RANGER_SPLIT_HD
#endif

RANGER_SPLIT_HD inline bool better(const Split& a, const Split& b) {
  if (a.score != b.score) {
    return a.score > b.score;
  }
  return a.rank < b.rank || (a.rank == b.rank && a.position < b.position);
}

RANGER_SPLIT_HD inline Split candidate(std::size_t rank, std::size_t position,
    double lo, double hi, double sum_left, double sum_right, std::size_t samples) {
  double threshold = (lo + hi) / 2;
  if (threshold == hi) {
    threshold = lo;
  }
  const auto left = position + 1;
  return {rank, position, threshold, sum_right / (samples - left) + sum_left / left};
}

#undef RANGER_SPLIT_HD

struct Timing {
  double allocation = 0, upload = 0, kernel_wait = 0, kernel_event = 0, download = 0, gpu_sort = 0, partition = 0;
  std::size_t upload_bytes = 0, download_bytes = 0;
  std::size_t data_level_partitions = 0;  //hybrid function: partition tasks split across blocks
  //hybrid function: nodes searched through the data-level API, and the wall time of those calls
  std::size_t data_level_calls = 0;
  double data_level_search = 0;
};

//hybrid function: data-level partition. A large node is cut into chunks of part_chunk samples, one block each.
struct PartitionJob {
  unsigned task, chunk_begin;
};
constexpr unsigned part_threads = 256, part_items = 8, part_chunk = part_threads * part_items;

enum class PrepOptimization { none, fused, ranked, resident, gpusort, chunked };

inline bool usesResident(PrepOptimization o) {
  return o == PrepOptimization::resident || o == PrepOptimization::gpusort || o == PrepOptimization::chunked;
}

// Largest rank that fits the 24-bit field of a GPU sort key (low 8 bits hold the class).
constexpr std::size_t max_sort_ranks = (1u << 24) - 1;
constexpr std::size_t gpu_sort_min_samples = 64;

struct IndexCache {
  std::size_t stride = 0;
  std::vector<std::size_t> columns;
  std::vector<unsigned char> ranks;
  std::vector<double> values;
  // High-cardinality columns kept resident for GPU sorting.
  std::size_t sort_stride = 0, max_sort_bits = 0;
  std::vector<long> sort_columns;        // -1 when the column is not GPU-sortable
  std::vector<std::size_t> sort_value_offsets;
  std::vector<unsigned> sort_ranks;      // row-major, sort_stride columns
  std::vector<double> sort_values;
  void build(const Data& data);
  void build_sort(const Data& data, bool all_columns = false);
  // Column-major raw values for the device partition predicate.
  std::size_t x_rows = 0;
  std::vector<double> x_columns;
  void build_partition(const Data& data);
};

struct ResidentView {
  const unsigned char* ranks;
  const double* values;
  const unsigned* labels;
  const unsigned* sample_rows;
  std::size_t stride;
  const unsigned* sorted_keys;
  const double* sort_values;
};

class Backend {
public:
  virtual ~Backend() = default;
  virtual std::vector<Split> search(const Batch& batch, Timing& timing) = 0;
  // One workspace per training run. Release on the same host thread.
  virtual void release() {}
  virtual std::size_t loadResident(const IndexCache&, const std::vector<unsigned>&);
  // Device partition: upload a tree's bootstrap samples, then split nodes in place on the GPU.
  virtual void beginTree(const std::vector<unsigned>&);
  // Returns left-child class counts, one row of `classes` per task.
  virtual std::vector<unsigned> partition(const std::vector<PartitionTask>&, std::size_t classes, Timing&);
  //hybrid function: tasks with more than `threshold` samples use the multi-block (data-level) partition.
  virtual void setPartitionThreshold(std::size_t) {}
  //hybrid function: the current tree's samples on the GPU, addressed by Node::sample_offset.
  virtual const unsigned* deviceSamples() const { return nullptr; }
};

constexpr std::size_t node_size_edges[] = {1, 64, 256, 1024, 4096};
constexpr std::size_t cardinality_edges[] = {1, 3, 33, 257, 4097};
struct SortBucket {
  std::size_t features = 0;
  double ms = 0;
};

struct PrepareTiming {
  bool profile_cardinality = false;
  std::array<SortBucket, 25> sorting;
  double gather = 0, sort = 0, index = 0, pack = 0;
  std::size_t sorted_features = 0, indexed_features = 0;
};

void appendNode(Batch& batch, std::size_t id, const Data& data,
    const std::vector<unsigned>& response, const std::vector<std::size_t>& samples,
    std::size_t begin, std::size_t end, const std::vector<std::size_t>& features,
    std::size_t min_bucket, bool indexed = false, PrepareTiming* timing = nullptr, bool compressed = false,
    PrepOptimization optimization = PrepOptimization::none, const IndexCache* cache = nullptr);
// Describe a node without touching host samples; its class counts come from the device.
void appendNodeDevice(Batch& batch, std::size_t id, const Data& data, const unsigned* class_counts,
    std::size_t begin, std::size_t samples, const std::vector<std::size_t>& features, std::size_t min_bucket,
    const IndexCache& cache);
std::unique_ptr<Backend> makeCpuBackend();
std::unique_ptr<Backend> makeCudaBackend(std::ostream& log, int threads = 128);

} // namespace node_level
} // namespace ranger
