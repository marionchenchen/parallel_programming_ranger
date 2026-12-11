#include "pp/gpu_prepared_split.hpp"
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <climits>
#include <chrono>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <mutex>
#include <cmath>

namespace pp {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a) {
  return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e));
}
// CUDA's current device is thread-local. Worker callers must use the device
// that owns the resident arrays, and leave their previous device unchanged.
struct DeviceScope {
  int previous;
  bool changed;
  explicit DeviceScope(int device) {
    check(cudaGetDevice(&previous));
    changed = previous != device;
    if (changed) check(cudaSetDevice(device));
  }
  ~DeviceScope() {if (changed) cudaSetDevice(previous);}
};
template<class T> T* ptr(thrust::device_vector<T>& v) {return thrust::raw_pointer_cast(v.data());}
// Grow only at a new high-water mark. Logical ranges are passed explicitly to
// CUB, so smaller nodes never shrink/reinitialize the existing workspace.
template<class T> void grow(thrust::device_vector<T>& v, std::size_t n) {
  if (v.size() < n) v.resize(n);
}
constexpr int block_size = 256;
using WideCount = unsigned long long;
struct Candidate {
  double score;
  Index feature_rank, position;
  double threshold;
};
__host__ __device__ Candidate invalid() {return {-1, UINT32_MAX, UINT32_MAX, 0};}
struct Better {
  __host__ __device__ Candidate operator()(Candidate a, Candidate b) const {
    if (b.score > a.score || (b.score == a.score &&
        (b.feature_rank < a.feature_rank ||
        (b.feature_rank == a.feature_rank && b.position < a.position)))) return b;
    return a;
  }
};
// Dense histograms for small class sets; a bounded shared hash table otherwise.
// At most 256 distinct labels enter a 512-slot table, so probing always ends.
// Shared storage stays fixed even for datasets with many absent classes.
constexpr unsigned histogram_bins = 512;
__global__ void count_classes(const Index* labels, const Index* ids, Index n,
                              Index classes, Index* counts) {
  __shared__ Index histogram[histogram_bins];
  __shared__ Index class_keys[histogram_bins];
  const bool dense = classes <= histogram_bins;
  for (unsigned slot = threadIdx.x; slot < histogram_bins; slot += blockDim.x) {
    histogram[slot] = 0;
    if (!dense) class_keys[slot] = UINT32_MAX;
  }
  __syncthreads();
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const Index label = labels[ids[i]];
    unsigned slot = label;
    if (!dense) {
      slot = (label * 2654435761U) & (histogram_bins - 1);
      for (;;) {
        Index previous = atomicCAS(class_keys + slot, UINT32_MAX, label);
        if (previous == UINT32_MAX || previous == label) break;
        slot = (slot + 1) & (histogram_bins - 1);
      }
    }
    atomicAdd(histogram + slot, 1U);
  }
  __syncthreads();
  for (unsigned slot = threadIdx.x; slot < histogram_bins; slot += blockDim.x)
    if (histogram[slot]) atomicAdd(counts + (dense ? slot : class_keys[slot]), histogram[slot]);
}
__global__ void gather(const Index* ranks, const Index* labels, const Index* ids,
                       std::size_t rows, Index f, Index n, Index* keys, Index* values) {
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {keys[i] = ranks[std::size_t(f) * rows + ids[i]]; values[i] = labels[ids[i]];}
}
// Class-major block histograms, not a samples x classes prefix matrix.
// Storage is O(ceil(samples / block_size) * classes).
__global__ void count_sorted_blocks(const Index* labels, Index n, Index classes,
                                    WideCount* histograms) {
  using Reduce = cub::BlockReduce<Index, block_size>;
  __shared__ typename Reduce::TempStorage scratch;
  const std::size_t i = std::size_t(blockIdx.x) * block_size + threadIdx.x;
  const Index label = i < n ? labels[i] : UINT32_MAX;
  for (Index c = 0; c < classes; ++c) {
    Index count = Reduce(scratch).Sum(Index(i < n && label == c));
    if (threadIdx.x == 0)
      histograms[std::size_t(c) * gridDim.x + blockIdx.x] = count;
    __syncthreads(); // reuse the collective's shared storage
  }
}
// One thread scores one sorted position. Every thread participates in each
// integer block scan, including padding and positions that cannot be split.
// Class order and double arithmetic match the original scorer exactly.
__global__ void scan_score_splits(const Index* keys, const double* dictionary, const Index* labels,
                                  const WideCount* offsets, const Index* total,
                                  Index n, Index classes, Index min_leaf, Index rank,
                                  Candidate* winners) {
  using Scan = cub::BlockScan<Index, block_size>;
  __shared__ typename Scan::TempStorage scratch;
  __shared__ Candidate local[block_size];
  const unsigned t = threadIdx.x;
  const std::size_t i = std::size_t(blockIdx.x) * block_size + t;
  const Index label = i < n ? labels[i] : UINT32_MAX;
  const bool valid = i + 1 < n && i + 1 >= min_leaf &&
                     n - i - 1 >= min_leaf && keys[i] < keys[i + 1];
  double sl = 0, sr = 0;
  for (Index c = 0; c < classes; ++c) {
    Index within_block;
    Scan(scratch).InclusiveSum(Index(i < n && label == c), within_block);
    // A flattened exclusive scan includes earlier classes. Subtract this
    // class's first entry to recover its exclusive block prefix. WideCount
    // prevents overflow of the intermediate sum across classes.
    const std::size_t base = std::size_t(c) * gridDim.x;
    if (valid) {
      Index lc = static_cast<Index>(offsets[base + blockIdx.x] - offsets[base]) + within_block;
      double l = lc, r = total[c] - lc;
      sl += l * l;
      sr += r * r;
    }
    __syncthreads();
  }
  Candidate best = invalid();
  if (valid) {
    // Node samples can skip global ranks: decode both observed endpoints,
    // rather than using the next entry in the global dictionary.
    const double lo = dictionary[keys[i]], hi = dictionary[keys[i + 1]];
    double mid = (lo + hi) / 2;
    if (!isfinite(mid) || mid == hi) mid = lo;
    best = {sr / double(n - i - 1) + sl / double(i + 1), rank, static_cast<Index>(i), mid};
  }
  local[t] = best;
  __syncthreads();
  for (unsigned stride = block_size / 2; stride; stride /= 2) {
    if (t < stride) local[t] = Better{}(local[t], local[t + stride]);
    __syncthreads();
  }
  if (!t) winners[blockIdx.x] = local[0];
}
__global__ void sequence_ids(Index* ids, Index n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) ids[i] = i;
}
__global__ void mark_runs(const double* values, Index* flags, Index n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) flags[i] = (i == 0 || values[i] != values[i - 1]);
}
__global__ void encode_ranks(const double* values, const Index* order, const Index* flags,
                              const Index* prefix, Index* ranks, double* dictionary,
                              Index* unique, Index n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const Index rank = prefix[i] - 1;
    ranks[order[i]] = rank;
    if (flags[i]) dictionary[rank] = values[i];
    if (i + 1 == n) *unique = prefix[i];
  }
}
__global__ void validate_ids(const Index* ids, Index n, std::size_t rows, Index* error) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && ids[i] >= rows) atomicExch(error, 1U);
}
__global__ void flag_partition(const Index* ids, const Index* ranks, const double* dictionary,
                                std::size_t rows, Index feature, Index n, double threshold, Index* flags) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) flags[i] = dictionary[ranks[std::size_t(feature) * rows + ids[i]]] <= threshold;
}
__global__ void scatter_partition(const Index* ids, const Index* flags, const Index* prefix,
                                   Index n, Index* left, Index* right) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    if (flags[i]) left[prefix[i] - 1] = ids[i];
    else right[i - prefix[i]] = ids[i];
  }
}
// Events are optional: normal training has just the required result copy/sync.
// Profile mode synchronizes at stage boundaries, so use it for breakdowns,
// not for the headline end-to-end speedup.
struct Stage {
  bool enabled;
  cudaEvent_t start{}, end{};
  explicit Stage(bool on) : enabled(on) {
    if (enabled) {check(cudaEventCreate(&start)); check(cudaEventCreate(&end));}
  }
  ~Stage() {if (enabled) {cudaEventDestroy(start); cudaEventDestroy(end);}}
  void begin() {if (enabled) check(cudaEventRecord(start));}
  void finish(double& ms) {
    if (enabled) {
      check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
      float value; check(cudaEventElapsedTime(&value, start, end)); ms += value;
    }
  }
};
}
struct GpuPreparedSplitter::DeviceNode::Storage {
  int device;
  std::shared_ptr<const int> owner;
  thrust::device_vector<Index> ids;
  Storage(int device, std::shared_ptr<const int> owner, std::size_t n)
    : device(device), owner(std::move(owner)), ids(n) {}
  ~Storage() {
    // A handle may outlive the splitter or be released on another host thread.
    int previous = 0;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device) == cudaSuccess) {
      {thrust::device_vector<Index> empty; ids.swap(empty);}
      cudaSetDevice(previous);
    }
  }
};
std::size_t GpuPreparedSplitter::DeviceNode::size() const {
  return storage_ ? storage_->ids.size() : 0;
}
struct GpuPreparedSplitter::Impl {
  // Keep host metadata for input validation; feature/label arrays live on device
  // throughout forest construction. Scratch buffers are reused between nodes.
  std::size_t rows, cols;
  Index classes;
  int device = 0;
  std::mutex mutex;
  std::shared_ptr<const int> owner = std::make_shared<const int>(0);
  thrust::device_vector<Index> id_error, partition_flags, partition_prefix;
  thrust::device_vector<double> dictionary;
  thrust::device_vector<Index> ranks, keys, sorted_keys;
  std::vector<std::size_t> dictionary_offsets;
  std::vector<int> rank_bits;
  thrust::device_vector<Index> y, ids, labels, sorted_labels, counts;
  thrust::device_vector<WideCount> block_counts, block_offsets;
  thrust::device_vector<Candidate> winners, best;
  // Sequential operations share one explicit CUB temporary-storage allocation.
  thrust::device_vector<unsigned char> temporary;
  std::size_t sort_bytes = 0, scan_bytes = 0, reduce_bytes = 0;
  Timings time;
  Stage stage;
  Impl(const Dataset& d, bool profile) : rows(d.rows), cols(d.cols), classes(d.classes), stage(profile) {
    check(cudaGetDevice(&device));
    auto start = Clock::now();
    // Upload original doubles once. GPU sort + run flags + prefix sum creates
    // exact dense ranks and the double dictionary; no host feature sorting.
    dictionary = d.x; y = d.y; counts.resize(classes); id_error.resize(1);
    ranks.resize(d.x.size());
    check(cudaDeviceSynchronize());
    time.upload_ms = elapsed(start);
    start = Clock::now();
    dictionary_offsets.resize(cols); rank_bits.resize(cols);
    thrust::device_vector<double> sorted_values(rows);
    thrust::device_vector<Index> initial_ids(rows), sorted_ids(rows), flags(rows), prefix(rows), unique_counts(cols);
    std::size_t sort_size = 0, scan_size = 0;
    check(cub::DeviceRadixSort::SortPairs(nullptr, sort_size, ptr(dictionary), ptr(sorted_values),
      ptr(initial_ids), ptr(sorted_ids), static_cast<Index>(rows)));
    check(cub::DeviceScan::InclusiveSum(nullptr, scan_size, ptr(flags), ptr(prefix), static_cast<int>(rows)));
    thrust::device_vector<unsigned char> scratch(std::max(sort_size, scan_size));
    const unsigned blocks = (rows + block_size - 1) / block_size;
    for (std::size_t f = 0; f < cols; ++f) {
      dictionary_offsets[f] = f * rows;
      sequence_ids<<<blocks, block_size>>>(ptr(initial_ids), rows);
      check(cudaGetLastError());
      std::size_t bytes = scratch.size();
      check(cub::DeviceRadixSort::SortPairs(ptr(scratch), bytes, ptr(dictionary) + f * rows,
        ptr(sorted_values), ptr(initial_ids), ptr(sorted_ids), static_cast<Index>(rows)));
      mark_runs<<<blocks, block_size>>>(ptr(sorted_values), ptr(flags), rows);
      check(cudaGetLastError());
      bytes = scratch.size();
      check(cub::DeviceScan::InclusiveSum(ptr(scratch), bytes, ptr(flags), ptr(prefix), static_cast<int>(rows)));
      encode_ranks<<<blocks, block_size>>>(ptr(sorted_values), ptr(sorted_ids), ptr(flags), ptr(prefix),
        ptr(ranks) + f * rows, ptr(dictionary) + f * rows, ptr(unique_counts) + f, rows);
      check(cudaGetLastError());
    }
    thrust::host_vector<Index> unique = unique_counts;
    for (std::size_t f = 0; f < cols; ++f) {
      int bits = 1;
      for (Index high = unique[f] - 1; high >>= 1;) ++bits;
      rank_bits[f] = bits;
    }
    check(cudaDeviceSynchronize());
    time.rank_prepare_ms = elapsed(start);
  }
  void validate(const DeviceNode& node, const std::vector<Index>& features, Index min_leaf) const {
    if (!min_leaf || !node.storage_ || node.storage_->owner != owner || features.size() > UINT32_MAX)
      throw std::invalid_argument("invalid device node, owner, or min_leaf");
    for (Index f : features) if (f >= cols) throw std::invalid_argument("invalid feature ID");
  }
  void prepare(Index n, std::size_t blocks, const std::vector<Index>& features) {
    const std::size_t feature_count = features.size();
    if (classes > block_counts.max_size() / blocks || feature_count > winners.max_size() / blocks)
      throw std::length_error("CUDA scratch size overflow");
    grow(keys, n); grow(sorted_keys, n);
    grow(labels, n); grow(sorted_labels, n);
    grow(block_counts, blocks * classes); grow(block_offsets, blocks * classes);
    grow(winners, blocks * feature_count); grow(best, 1);
    sort_bytes = 0;
    for (Index f : features) {
      std::size_t bytes = 0;
      check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, ptr(keys), ptr(sorted_keys),
                                           ptr(labels), ptr(sorted_labels), n, 0, rank_bits[f]));
      sort_bytes = std::max(sort_bytes, bytes);
    }
    // CUDA 12.6 DeviceScan takes an int length. Split only at class boundaries;
    // each class stays in one scan and needs no carry from an earlier group.
    const std::size_t group_classes = std::min<std::size_t>(classes, INT_MAX / blocks);
    const int scan_items = static_cast<int>(group_classes * blocks);
    check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, ptr(block_counts),
                                        ptr(block_offsets), scan_items));
    check(cub::DeviceReduce::Reduce(nullptr, reduce_bytes, ptr(winners), ptr(best),
                                    blocks * feature_count, Better{}, invalid()));
    grow(temporary, std::max({sort_bytes, scan_bytes, reduce_bytes, std::size_t(1)}));
  }
  void scan_blocks(std::size_t blocks) {
    const std::size_t group_classes = INT_MAX / blocks;
    for (std::size_t c = 0; c < classes; c += group_classes) {
      const std::size_t offset = c * blocks;
      const int items = static_cast<int>(std::min<std::size_t>(classes - c, group_classes) * blocks);
      std::size_t bytes = temporary.size();
      check(cub::DeviceScan::ExclusiveSum(ptr(temporary), bytes, ptr(block_counts) + offset,
                                          ptr(block_offsets) + offset, items));
    }
  }
  void count(const DeviceNode& node) {
    stage.begin();
    check(cudaMemset(ptr(counts), 0, classes * sizeof(Index)));
    if (node.size()) {
      unsigned blocks = (node.size() + block_size - 1) / block_size;
      count_classes<<<blocks, block_size>>>(ptr(y), ptr(node.storage_->ids), node.size(), classes, ptr(counts));
      check(cudaGetLastError());
    }
    stage.finish(time.count_ms);
  }

};
GpuPreparedSplitter::GpuPreparedSplitter(const Dataset& d, bool profile) {
  d.validate();
  if (d.rows > INT_MAX) throw std::invalid_argument("GPU rank preparation requires rows <= INT_MAX");
  check(cudaFree(nullptr));
  impl_ = std::make_unique<Impl>(d, profile);
}
GpuPreparedSplitter::~GpuPreparedSplitter() = default;
Timings GpuPreparedSplitter::timings() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->time;
}
GpuPreparedSplitter::DeviceNode GpuPreparedSplitter::upload_node(const std::vector<Index>& samples) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> lock(p.mutex);
  DeviceScope device(p.device);
  if (samples.size() > INT_MAX) throw std::invalid_argument("invalid node size");
  DeviceNode node;
  node.storage_ = std::make_shared<DeviceNode::Storage>(p.device, p.owner, samples.size());
  p.stage.begin();
  check(cudaMemset(ptr(p.id_error), 0, sizeof(Index)));
  if (!samples.empty()) {
    check(cudaMemcpy(ptr(node.storage_->ids), samples.data(), samples.size() * sizeof(Index), cudaMemcpyHostToDevice));
    validate_ids<<<(samples.size() + block_size - 1) / block_size, block_size>>>(
      ptr(node.storage_->ids), samples.size(), p.rows, ptr(p.id_error));
    check(cudaGetLastError());
  }
  Index error;
  check(cudaMemcpy(&error, ptr(p.id_error), sizeof(Index), cudaMemcpyDeviceToHost));
  p.stage.finish(p.time.transfer_ms);
  if (error) throw std::invalid_argument("invalid sample ID");
  return node;
}
Split GpuPreparedSplitter::split(const Node& node) {
  if (!node.min_leaf) throw std::invalid_argument("invalid min_leaf");
  auto resident = upload_node(node.samples);
  return split(resident, node.features, node.min_leaf);
}
std::vector<Index> GpuPreparedSplitter::class_counts(const Node& node) {
  auto resident = upload_node(node.samples);
  auto& p = *impl_;
  std::lock_guard<std::mutex> lock(p.mutex);
  DeviceScope device(p.device);
  p.validate(resident, node.features, node.min_leaf); p.count(resident);
  thrust::host_vector<Index> h = p.counts;
  return {h.begin(), h.end()};
}
std::vector<Index> GpuPreparedSplitter::download_node(const DeviceNode& node) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> lock(p.mutex);
  DeviceScope device(p.device);
  p.validate(node, {}, 1);
  thrust::host_vector<Index> h = node.storage_->ids;
  return {h.begin(), h.end()};
}
std::pair<GpuPreparedSplitter::DeviceNode, GpuPreparedSplitter::DeviceNode>
GpuPreparedSplitter::partition(const DeviceNode& node, const Split& split) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> lock(p.mutex);
  DeviceScope device(p.device);
  p.validate(node, {split.feature}, 1);
  const Index n = node.size();
  if (!split.valid || !std::isfinite(split.threshold) || !split.left_size || split.left_size >= n)
    throw std::invalid_argument("invalid partition split");
  const unsigned blocks = (std::size_t(n) + block_size - 1) / block_size;
  grow(p.partition_flags, n); grow(p.partition_prefix, n);
  flag_partition<<<blocks, block_size>>>(ptr(node.storage_->ids), ptr(p.ranks),
    ptr(p.dictionary) + p.dictionary_offsets[split.feature], p.rows, split.feature, n,
    split.threshold, ptr(p.partition_flags));
  check(cudaGetLastError());
  std::size_t bytes = 0;
  check(cub::DeviceScan::InclusiveSum(nullptr, bytes, ptr(p.partition_flags), ptr(p.partition_prefix), n));
  grow(p.temporary, std::max(bytes, std::size_t(1)));
  bytes = p.temporary.size();
  check(cub::DeviceScan::InclusiveSum(ptr(p.temporary), bytes, ptr(p.partition_flags), ptr(p.partition_prefix), n));
  Index actual_left;
  check(cudaMemcpy(&actual_left, ptr(p.partition_prefix) + n - 1, sizeof(Index), cudaMemcpyDeviceToHost));
  if (actual_left != split.left_size) throw std::invalid_argument("partition count does not match split");
  DeviceNode left, right;
  left.storage_ = std::make_shared<DeviceNode::Storage>(p.device, p.owner, actual_left);
  right.storage_ = std::make_shared<DeviceNode::Storage>(p.device, p.owner, n - actual_left);
  scatter_partition<<<blocks, block_size>>>(ptr(node.storage_->ids), ptr(p.partition_flags), ptr(p.partition_prefix),
    n, ptr(left.storage_->ids), ptr(right.storage_->ids));
  check(cudaGetLastError()); check(cudaDeviceSynchronize());
  return {std::move(left), std::move(right)};
}
Split GpuPreparedSplitter::split(const DeviceNode& node, const std::vector<Index>& features, Index min_leaf) {
  auto& p = *impl_;
  auto waiting = Clock::now();
  std::lock_guard<std::mutex> lock(p.mutex);
  p.time.queue_wait_ms += elapsed(waiting);
  DeviceScope device(p.device);
  auto start = Clock::now();
  p.validate(node, features, min_leaf);
  ++p.time.calls;
  const Index n = node.size();
  Split result;
  if (n >= 2ULL * min_leaf && !features.empty()) {
    const std::size_t blocks = (std::size_t(n) + block_size - 1) / block_size;
    p.prepare(n, blocks, features);
    p.count(node);
    for (std::size_t rank = 0; rank < features.size(); ++rank) {
      p.stage.begin();
      gather<<<blocks, block_size>>>(ptr(p.ranks), ptr(p.y), ptr(node.storage_->ids), p.rows,
                                     features[rank], n, ptr(p.keys), ptr(p.labels));
      check(cudaGetLastError());
      // Sorting and prefix scans are allowed library operations in the proposal.
      std::size_t bytes = p.temporary.size();
      check(cub::DeviceRadixSort::SortPairs(ptr(p.temporary), bytes,
        ptr(p.keys), ptr(p.sorted_keys), ptr(p.labels), ptr(p.sorted_labels), n,
        0, p.rank_bits[features[rank]]));
      p.stage.finish(p.time.sort_ms); // includes gather
      p.stage.begin();
      count_sorted_blocks<<<blocks, block_size>>>(ptr(p.sorted_labels), n, p.classes,
                                                   ptr(p.block_counts));
      check(cudaGetLastError());
      p.scan_blocks(blocks);
      p.stage.finish(p.time.scan_ms);
      p.stage.begin();
      scan_score_splits<<<blocks, block_size>>>(ptr(p.sorted_keys),
        ptr(p.dictionary) + p.dictionary_offsets[features[rank]], ptr(p.sorted_labels),
        ptr(p.block_offsets), ptr(p.counts), n, p.classes, min_leaf, rank,
        ptr(p.winners) + rank * blocks);
      check(cudaGetLastError());
      p.stage.finish(p.time.score_ms);
    }
    p.stage.begin();
    std::size_t bytes = p.temporary.size();
    check(cub::DeviceReduce::Reduce(ptr(p.temporary), bytes, ptr(p.winners), ptr(p.best),
                                    blocks * features.size(), Better{}, invalid()));
    Candidate best;
    check(cudaMemcpy(&best, ptr(p.best), sizeof(best), cudaMemcpyDeviceToHost));
    p.stage.finish(p.time.reduce_ms); // includes final result transfer
    check(cudaDeviceSynchronize());
    if (best.score >= 0)
      result = {true, features[best.feature_rank], best.threshold, best.score, best.position + 1};
  }
  p.time.split_wall_ms += elapsed(start);
  return result;
}
} // namespace pp
