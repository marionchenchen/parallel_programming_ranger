// Standalone ablation backend: each flag is independent. Production remains in
// src/split_cuda.cu. Build six configurations through PP_BUILD_ABLATION.
#ifndef PP_ABLATION_WORKSPACE
#define PP_ABLATION_WORKSPACE 0
#endif
#ifndef PP_ABLATION_BLOCK_SCAN
#define PP_ABLATION_BLOCK_SCAN 0
#endif
#ifndef PP_ABLATION_RANK
#define PP_ABLATION_RANK 0
#endif
#ifndef PP_ABLATION_HISTOGRAM
#define PP_ABLATION_HISTOGRAM 0
#endif
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform_scan.h>

#include "pp/split.hpp"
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
#ifdef PP_CUDA_SERIAL_GPU_RANKS
#include "pp/gpu_rank_prepare.cuh"
#endif
#ifdef PP_RANGER_SERIAL_NODE_CACHE
#include <cub/device/device_partition.cuh>
#include <map>
#endif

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
#if PP_ABLATION_WORKSPACE
  if (v.size() < n) v.resize(n);
#else
  v.resize(n);
#endif
}
constexpr int block_size = 256;
using WideCount = unsigned long long;
#if PP_ABLATION_RANK
using Key = Index;
#else
using Key = double;
#endif
#ifdef PP_RANGER_SERIAL_NODE_CACHE
struct RangerNodeCache {
  int device;
  thrust::device_vector<Index> ids[2];
  // Both buffers use ranger's offsets, but only ranges listed here are live.
  // A partition writes to the opposite buffer without touching a sibling.
  std::map<std::pair<std::size_t, std::size_t>, bool> ranges;
  std::vector<Index> host_ids;
  explicit RangerNodeCache(int device) : device(device) {}
};
thread_local std::unique_ptr<RangerNodeCache> ranger_node_cache;

struct GoesLeft {
  const Key* ranks;
  const double* values;
  double threshold;
  __device__ bool operator()(Index id) const {
#if PP_ABLATION_RANK
    return values[ranks[id]] <= threshold;
#else
    return ranks[id] <= threshold;
#endif
  }
};
#endif
struct Candidate {
  double score;
  Index feature_rank, position;
  double threshold;
#if PP_CUDATREE_DEVICE_SPLIT
  double left_squared, right_squared;
#endif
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
#if PP_CUDATREE_DEVICE_SPLIT
__host__ __device__ DeviceSplit finish_cudatree_split(const Candidate& best, Index feature, Index n) {
  const Index left = best.position + 1, right = n - left;
  return {{true, feature, best.threshold, best.score, left},
    (1.0 - best.left_squared / (double(left) * left)) * (double(left) / n),
    (1.0 - best.right_squared / (double(right) * right)) * (double(right) / n)};
}

#if PP_ABLATION_WORKSPACE
__global__ void finish_device_split(const Candidate* winner, const std::uint16_t* features,
                                    Index n, DeviceSplit* result) {
  const Candidate best = *winner;
  if (best.score < 0) {
    *result = DeviceSplit{};
    return;
  }
  *result = finish_cudatree_split(best, features[best.feature_rank], n);
}
#endif
#endif
// Dense histograms for small class sets; a bounded shared hash table otherwise.
// At most 256 distinct labels enter a 512-slot table, so probing always ends.
// Shared storage stays fixed even for datasets with many absent classes.
constexpr unsigned histogram_bins = 512;
template<class SampleId>
__global__ void count_classes(const Index* labels, const SampleId* ids, Index n,
                              Index classes, Index* counts) {
#if PP_ABLATION_HISTOGRAM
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
#else
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(counts + labels[ids[i]], 1U);
#endif
}
template<class SampleId>
__global__ void gather(const Key* ranks, const Index* labels, const SampleId* ids,
                       std::size_t rows, Index f, Index n, Key* keys, Index* values,
                       const std::uint16_t* features, Index feature_rank) {
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (features) f = features[feature_rank];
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
__global__ void scan_score_splits(const Key* keys, const double* dictionary, const Index* labels,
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
#if PP_ABLATION_RANK
    // Decode both observed ranks, which need not be adjacent globally.
    const double lo = dictionary[keys[i]], hi = dictionary[keys[i + 1]];
#else
    const double lo = keys[i], hi = keys[i + 1];
#endif
    double mid = (lo + hi) / 2;
    if (!isfinite(mid) || mid == hi) mid = lo;
    best = {sr / double(n - i - 1) + sl / double(i + 1), rank, static_cast<Index>(i), mid};
#if PP_CUDATREE_DEVICE_SPLIT
    best.left_squared = sl;
    best.right_squared = sr;
#endif
  }
  local[t] = best;
  __syncthreads();
  for (unsigned stride = block_size / 2; stride; stride /= 2) {
    if (t < stride) local[t] = Better{}(local[t], local[t + stride]);
    __syncthreads();
  }
  if (!t) winners[blockIdx.x] = local[0];
}
struct IsClass {
  const Index* labels;
  Index cls;
  __host__ __device__ Index operator()(Index i) const {return labels[i] == cls ? 1 : 0;}
};
// Many blocks evaluate different candidate positions of ONE node/feature.
// Each thread reads cumulative class counts for one valid split. Block-local
// reduction avoids storing every candidate; a second GPU reduction merges all
// feature/block winners with a deterministic tie order.
__global__ void score_splits(const Key* keys, const double* dictionary, const Index* prefix, const Index* total,
                             Index n, Index classes, Index min_leaf, Index rank,
                             Candidate* winners) {
  __shared__ Candidate local[block_size];
  const unsigned t = threadIdx.x;
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + t;
  Candidate best = invalid();
  if (i + 1 < n && i + 1 >= min_leaf && n - i - 1 >= min_leaf && keys[i] < keys[i + 1]) {
    double sl = 0, sr = 0;
    for (Index c = 0; c < classes; ++c) {
      Index lc = prefix[std::size_t(c) * n + i];
      double l = lc, r = total[c] - lc;
      sl += l * l;
      sr += r * r;
    }
#if PP_ABLATION_RANK
    const double lo = dictionary[keys[i]], hi = dictionary[keys[i + 1]];
#else
    const double lo = keys[i], hi = keys[i + 1];
#endif
    double mid = (lo + hi) / 2;
    if (!isfinite(mid) || mid == hi) mid = lo;
    best = {sr / double(n - i - 1) + sl / double(i + 1), rank, static_cast<Index>(i), mid};
#if PP_CUDATREE_DEVICE_SPLIT
    best.left_squared = sl;
    best.right_squared = sr;
#endif
  }
  local[t] = best;
  __syncthreads();
  for (unsigned stride = block_size / 2; stride; stride /= 2) {
    if (t < stride) local[t] = Better{}(local[t], local[t + stride]);
    __syncthreads();
  }
  if (!t) winners[blockIdx.x] = local[0];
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
bool cuda_available(std::string& reason) {
  int n = 0;
  auto e = cudaGetDeviceCount(&n);
  if (e != cudaSuccess) {reason = cudaGetErrorString(e); return false;}
  if (!n) {reason = "no visible CUDA device"; return false;}
  e = cudaFree(nullptr); // initialize the context, also checks driver compatibility
  if (e != cudaSuccess) {reason = cudaGetErrorString(e); return false;}
  reason.clear(); return true;
}
struct CudaSplitter::Impl {
  // Keep host metadata for input validation; feature/label arrays live on device
  // throughout forest construction. Scratch buffers are reused between nodes.
  std::size_t rows, cols;
  Index classes;
  int device = 0;
  std::mutex mutex;
  thrust::device_vector<double> dictionary;
  thrust::device_vector<Key> ranks, keys, sorted_keys;
  std::vector<std::size_t> dictionary_offsets;
  std::vector<int> rank_bits;
  thrust::device_vector<Index> y, ids, labels, sorted_labels, counts, prefix;
  thrust::device_vector<WideCount> block_counts, block_offsets;
  thrust::device_vector<Candidate> winners, best;
#ifdef PP_RANGER_SERIAL_NODE_CACHE
  thrust::device_vector<Index> partition_count;
#endif
#if PP_CUDATREE_DEVICE_SPLIT
  thrust::device_vector<DeviceSplit> device_split;
#endif
  // Sequential operations share one explicit CUB temporary-storage allocation.
  thrust::device_vector<unsigned char> temporary;
  std::size_t sort_bytes = 0, scan_bytes = 0, reduce_bytes = 0;
  Timings time;
  Stage stage;
  Impl(const Dataset& d, bool profile) : rows(d.rows), cols(d.cols), classes(d.classes), stage(profile) {
    check(cudaGetDevice(&device));
    auto start = Clock::now();
#if defined(PP_CUDA_SERIAL_GPU_RANKS)
    dictionary = d.x;
    y = d.y;
    counts.resize(classes);
    ranks.resize(d.x.size());
    check(cudaDeviceSynchronize());
    time.upload_ms = elapsed(start);
    start = Clock::now();
    detail::prepare_ranks_on_gpu(rows, cols, dictionary, ranks, dictionary_offsets, rank_bits);
    time.rank_prepare_ms = elapsed(start);
    return;
#elif PP_ABLATION_RANK
    std::vector<Index> encoded(d.x.size()), order(rows);
    std::vector<double> values;
    dictionary_offsets.resize(cols); rank_bits.resize(cols);
    for (std::size_t f = 0; f < cols; ++f) {
      const std::size_t column = f * rows;
      std::iota(order.begin(), order.end(), Index(0));
      std::sort(order.begin(), order.end(), [&](Index a, Index b) {
        return d.x[column + a] < d.x[column + b];
      });
      dictionary_offsets[f] = values.size();
      Index rank = 0;
      values.push_back(d.x[column + order[0]]);
      for (std::size_t i = 0; i < rows; ++i) {
        const double value = d.x[column + order[i]];
        if (value != values.back()) {++rank; values.push_back(value);}
        encoded[column + order[i]] = rank;
      }
      int bits = 1;
      for (Index high = rank; high >>= 1;) ++bits;
      rank_bits[f] = bits;
    }
    time.rank_prepare_ms = elapsed(start);
    start = Clock::now();
    ranks = encoded; dictionary = values; y = d.y; counts.resize(classes);
#else
    ranks = d.x; y = d.y; counts.resize(classes);
#endif
    check(cudaDeviceSynchronize());
    time.upload_ms = elapsed(start);
  }
  void validate(const Node& node) const {
    if (!node.min_leaf || node.samples.size() > UINT32_MAX || node.features.size() > UINT32_MAX)
      throw std::invalid_argument("invalid node size/min_leaf");
    for (Index s : node.samples) if (s >= rows) throw std::invalid_argument("invalid sample ID");
    for (Index f : node.features) if (f >= cols) throw std::invalid_argument("invalid feature ID");
  }
  void prepare(Index n, std::size_t blocks, const std::vector<Index>& features) {
    const std::size_t feature_count = features.size();
    if (feature_count > winners.max_size() / blocks)
      throw std::length_error("CUDA winners size overflow");
    grow(keys, n); grow(labels, n);
    grow(winners, blocks * feature_count);
#if PP_ABLATION_BLOCK_SCAN
    if (classes > block_counts.max_size() / blocks)
      throw std::length_error("CUDA block-count size overflow");
    grow(block_counts, blocks * classes); grow(block_offsets, blocks * classes);
#else
    if (classes > prefix.max_size() / n)
      throw std::length_error("CUDA prefix size overflow");
    grow(prefix, std::size_t(classes) * n);
#endif
#if PP_ABLATION_WORKSPACE
    grow(sorted_keys, n); grow(sorted_labels, n); grow(best, 1);
    sort_bytes = 0;
    for (Index f : features) {
      std::size_t bytes = 0;
      check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, ptr(keys), ptr(sorted_keys),
                                           ptr(labels), ptr(sorted_labels), n, 0, bits(f)));
      sort_bytes = std::max(sort_bytes, bytes);
    }
    scan_bytes = 0;
#if PP_ABLATION_BLOCK_SCAN
    const std::size_t group_classes = std::min<std::size_t>(classes, INT_MAX / blocks);
    check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, ptr(block_counts),
                                        ptr(block_offsets), static_cast<int>(group_classes * blocks)));
#else
    // CUDA 12.6's DeviceScan uses int lengths. Preserve the original Thrust
    // path for nodes beyond that limit instead of silently truncating n.
    if (n <= INT_MAX) {
      auto input = thrust::make_transform_iterator(thrust::make_counting_iterator<Index>(0),
                                                   IsClass{ptr(sorted_labels), 0});
      check(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, input, ptr(prefix), static_cast<int>(n)));
    }
#endif
    check(cub::DeviceReduce::Reduce(nullptr, reduce_bytes, ptr(winners), ptr(best),
                                    blocks * feature_count, Better{}, invalid()));
    grow(temporary, std::max({sort_bytes, scan_bytes, reduce_bytes, std::size_t(1)}));
#endif
  }
  int bits(Index feature) const {
#if PP_ABLATION_RANK
    return rank_bits[feature];
#else
    return sizeof(Key) * CHAR_BIT;
#endif
  }
  const double* values(Index feature) {
#if PP_ABLATION_RANK
    return ptr(dictionary) + dictionary_offsets[feature];
#else
    return nullptr;
#endif
  }
  void scan_blocks(std::size_t blocks) {
    const std::size_t group_classes = INT_MAX / blocks;
    for (std::size_t c = 0; c < classes; c += group_classes) {
      const std::size_t offset = c * blocks;
      const int items = static_cast<int>(std::min<std::size_t>(classes - c, group_classes) * blocks);
#if PP_ABLATION_WORKSPACE
      std::size_t bytes = temporary.size();
      check(cub::DeviceScan::ExclusiveSum(ptr(temporary), bytes, ptr(block_counts) + offset,
                                          ptr(block_offsets) + offset, items));
#else
      // No reusable allocator in the isolated block-scan version.
      thrust::exclusive_scan(block_counts.begin() + offset, block_counts.begin() + offset + items,
                             block_offsets.begin() + offset, WideCount(0));
#endif
    }
  }
  void scan_full(Index n, const Index* sorted) {
    for (Index c = 0; c < classes; ++c) {
      auto first = thrust::make_counting_iterator<Index>(0);
#if PP_ABLATION_WORKSPACE
      if (n <= INT_MAX) {
        auto input = thrust::make_transform_iterator(first, IsClass{sorted, c});
        std::size_t bytes = temporary.size();
        check(cub::DeviceScan::InclusiveSum(ptr(temporary), bytes, input,
                                            ptr(prefix) + std::size_t(c) * n, static_cast<int>(n)));
        continue;
      }
#endif
      thrust::transform_inclusive_scan(first, first + n,
        prefix.begin() + std::size_t(c) * n, IsClass{sorted, c}, thrust::plus<Index>());
    }
  }
  void upload_ids(const Node& node) {
    stage.begin();
#if PP_ABLATION_WORKSPACE
    grow(ids, node.samples.size());
    if (!node.samples.empty())
      check(cudaMemcpy(ptr(ids), node.samples.data(), node.samples.size() * sizeof(Index),
                       cudaMemcpyHostToDevice));
#else
    ids.assign(node.samples.begin(), node.samples.end());
#endif
    stage.finish(time.transfer_ms);
    ++time.sample_id_uploads;
    time.sample_id_upload_bytes += node.samples.size() * sizeof(Index);
  }
  template<class SampleId> void count(const SampleId* samples, Index n) {
    stage.begin();
    check(cudaMemset(ptr(counts), 0, classes * sizeof(Index)));
    if (n) {
      unsigned blocks = (std::size_t(n) + block_size - 1) / block_size;
      count_classes<<<blocks, block_size>>>(ptr(y), samples, n, classes, ptr(counts));
      check(cudaGetLastError());
    }
    stage.finish(time.count_ms);
  }
  template<class SampleId>
  DeviceSplit search(const SampleId* samples, Index n, const std::vector<Index>& features,
                     Index min_leaf, const std::uint16_t* features_device);
};
CudaSplitter::CudaSplitter(const Dataset& d, bool profile) {
  d.validate();
  std::string reason;
  if (!cuda_available(reason)) throw std::runtime_error("CUDA unavailable: " + reason);
  impl_ = std::make_unique<Impl>(d, profile);
}
CudaSplitter::~CudaSplitter() = default;
Timings CudaSplitter::timings() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->time;
}
std::vector<Index> CudaSplitter::class_counts(const Node& node) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> lock(p.mutex);
  DeviceScope device(p.device);
  p.validate(node);
  p.upload_ids(node);
  p.count(ptr(p.ids), node.samples.size());
  thrust::host_vector<Index> h = p.counts;
  return {h.begin(), h.end()};
}
template<class SampleId>
DeviceSplit CudaSplitter::Impl::search(const SampleId* samples, Index n, const std::vector<Index>& features,
                                       Index min_leaf, const std::uint16_t* features_device) {
  auto& p = *this;
  DeviceSplit result;
  if (n >= 2ULL * min_leaf && !features.empty()) {
    const std::size_t blocks = (std::size_t(n) + block_size - 1) / block_size;
    p.prepare(n, blocks, features);
    p.count(samples, n);
    for (std::size_t rank = 0; rank < features.size(); ++rank) {
      p.stage.begin();
      gather<<<blocks, block_size>>>(ptr(p.ranks), ptr(p.y), samples, p.rows,
                                     features[rank], n, ptr(p.keys), ptr(p.labels), features_device, rank);
      check(cudaGetLastError());
      // Sorting and prefix scans are allowed library operations in the proposal.
#if PP_ABLATION_WORKSPACE
      std::size_t bytes = p.temporary.size();
      check(cub::DeviceRadixSort::SortPairs(ptr(p.temporary), bytes,
        ptr(p.keys), ptr(p.sorted_keys), ptr(p.labels), ptr(p.sorted_labels), n,
        0, p.bits(features[rank])));
      const Key* ordered_keys = ptr(p.sorted_keys);
      const Index* ordered_labels = ptr(p.sorted_labels);
#else
      // Rank-only retains the original Thrust allocation/sort path, using
      // 32-bit keys. Reduced bit ranges are a workspace + rank interaction.
      thrust::stable_sort_by_key(p.keys.begin(), p.keys.begin() + n, p.labels.begin());
      const Key* ordered_keys = ptr(p.keys);
      const Index* ordered_labels = ptr(p.labels);
#endif
      p.stage.finish(p.time.sort_ms);
      p.stage.begin();
#if PP_ABLATION_BLOCK_SCAN
      count_sorted_blocks<<<blocks, block_size>>>(ordered_labels, n, p.classes, ptr(p.block_counts));
      check(cudaGetLastError());
      p.scan_blocks(blocks);
#else
      p.scan_full(n, ordered_labels);
#endif
      p.stage.finish(p.time.scan_ms);
      p.stage.begin();
#if PP_ABLATION_BLOCK_SCAN
      scan_score_splits<<<blocks, block_size>>>(ordered_keys, p.values(features[rank]), ordered_labels,
        ptr(p.block_offsets), ptr(p.counts), n, p.classes, min_leaf, rank,
        ptr(p.winners) + rank * blocks);
#else
      score_splits<<<blocks, block_size>>>(ordered_keys, p.values(features[rank]), ptr(p.prefix),
        ptr(p.counts), n, p.classes, min_leaf, rank, ptr(p.winners) + rank * blocks);
#endif
      check(cudaGetLastError());
      p.stage.finish(p.time.score_ms);
    }
    p.stage.begin();
    Candidate best;
#if PP_ABLATION_WORKSPACE
    std::size_t bytes = p.temporary.size();
    check(cub::DeviceReduce::Reduce(ptr(p.temporary), bytes, ptr(p.winners), ptr(p.best),
                                    blocks * features.size(), Better{}, invalid()));
#if PP_CUDATREE_DEVICE_SPLIT
    if (features_device) {
      grow(p.device_split, 1);
      finish_device_split<<<1, 1>>>(ptr(p.best), features_device, n, ptr(p.device_split));
      check(cudaGetLastError());
      check(cudaMemcpy(&result, ptr(p.device_split), sizeof(result), cudaMemcpyDeviceToHost));
      p.stage.finish(p.time.reduce_ms);
      return result;
    }
#endif
    check(cudaMemcpy(&best, ptr(p.best), sizeof(best), cudaMemcpyDeviceToHost));
#else
    best = thrust::reduce(p.winners.begin(), p.winners.begin() + blocks * features.size(), invalid(), Better{});
#endif
    p.stage.finish(p.time.reduce_ms); // includes final result transfer
    check(cudaDeviceSynchronize());
    if (best.score >= 0) {
#if PP_CUDATREE_DEVICE_SPLIT && !PP_ABLATION_WORKSPACE
      // Thrust returns the reduced candidate on the host. Finalize using its
      // squared class totals without transferring or recounting node IDs.
      if (features_device)
        return finish_cudatree_split(best, features[best.feature_rank], n);
#endif
      result.split = {true, features[best.feature_rank], best.threshold, best.score, best.position + 1};
    }
  }
  return result;
}

Split CudaSplitter::split(const Node& node) {
  auto& p = *impl_;
  auto waiting = Clock::now();
  std::lock_guard<std::mutex> lock(p.mutex);
  p.time.queue_wait_ms += elapsed(waiting);
  DeviceScope device(p.device);
  auto start = Clock::now();
  p.validate(node);
  ++p.time.calls;
  Split result;
  if (node.samples.size() >= 2ULL * node.min_leaf && !node.features.empty()) {
    p.upload_ids(node);
    result = p.search(ptr(p.ids), node.samples.size(), node.features, node.min_leaf, nullptr).split;
  }
  p.time.split_wall_ms += elapsed(start);
  return result;
}

#ifdef PP_RANGER_SERIAL_NODE_CACHE
void CudaSplitter::clear_ranger_node_ranges() {
  if (ranger_node_cache) ranger_node_cache->ranges.clear();
}

Split CudaSplitter::split_ranger_cached(const std::vector<std::size_t>& samples, std::size_t begin,
                                        std::size_t end, const std::vector<Index>& features,
                                        Index min_leaf, std::size_t threshold) {
  auto& p = *impl_;
  auto waiting = Clock::now();
  std::lock_guard<std::mutex> lock(p.mutex);
  p.time.queue_wait_ms += elapsed(waiting);
  if (ranger_node_cache && ranger_node_cache->device != p.device) {
    DeviceScope previous(ranger_node_cache->device);
    ranger_node_cache.reset();
  }
  DeviceScope device(p.device);
  auto start = Clock::now();
  if (begin > end || end > samples.size() || end - begin > UINT32_MAX || !min_leaf ||
      features.size() > UINT32_MAX ||
      std::any_of(features.begin(), features.end(), [&](Index f) {return f >= p.cols;}))
    throw std::invalid_argument("invalid ranger GPU node or candidates");
  const Index n = end - begin;
  ++p.time.calls;
  if (n < 2ULL * min_leaf || features.empty()) {
    p.time.split_wall_ms += elapsed(start);
    return {};
  }
  if (!ranger_node_cache) ranger_node_cache = std::make_unique<RangerNodeCache>(p.device);
  auto& cache = *ranger_node_cache;
  const auto found = cache.ranges.find({begin, end});
  bool buffer = false;
  if (found == cache.ranges.end()) {
    cache.host_ids.resize(n);
    std::transform(samples.begin() + begin, samples.begin() + end, cache.host_ids.begin(),
      [&](std::size_t id) {
        if (id >= p.rows) throw std::invalid_argument("invalid sample ID");
        return static_cast<Index>(id);
      });
    p.stage.begin();
    if (cache.ids[buffer].size() < samples.size()) cache.ids[buffer].resize(samples.size());
    check(cudaMemcpy(ptr(cache.ids[buffer]) + begin, cache.host_ids.data(), n * sizeof(Index),
                     cudaMemcpyHostToDevice));
    p.stage.finish(p.time.transfer_ms);
    ++p.time.sample_id_uploads;
    p.time.sample_id_upload_bytes += n * sizeof(Index);
  } else {
    buffer = found->second;
    cache.ranges.erase(found);
    ++p.time.node_cache_hits;
  }
  const Index* ids = ptr(cache.ids[buffer]) + begin;
  const Split split = p.search(ids, n, features, min_leaf, nullptr).split;
  p.time.split_wall_ms += elapsed(start);
  if (split.valid && n <= INT_MAX) {
    const auto has_gpu_search = [&](Index size) {return size > threshold && size >= 2ULL * min_leaf;};
    const bool keep_left = has_gpu_search(split.left_size);
    const bool keep_right = has_gpu_search(n - split.left_size);
    if (keep_left || keep_right) {
      auto partition_start = Clock::now();
      if (cache.ids[!buffer].size() < samples.size()) cache.ids[!buffer].resize(samples.size());
      grow(p.partition_count, 1);
      const GoesLeft predicate{ptr(p.ranks) + split.feature * p.rows, p.values(split.feature),
                               split.threshold};
      Index* output = ptr(cache.ids[!buffer]) + begin;
      std::size_t bytes = 0;
      check(cub::DevicePartition::If(nullptr, bytes, ids, output, ptr(p.partition_count),
                                     static_cast<int>(n), predicate));
      grow(p.temporary, bytes);
      bytes = p.temporary.size();
      check(cub::DevicePartition::If(ptr(p.temporary), bytes, ids, output, ptr(p.partition_count),
                                     static_cast<int>(n), predicate));
      // Ranger compares the same original values with <=. Cache the ranges
      // only if the resulting boundary agrees with the split scorer. CUB may
      // reverse the right group, but search scores only distinct-value
      // boundaries and depends on the class totals, not the input ID order.
      Index left_size;
      check(cudaMemcpy(&left_size, ptr(p.partition_count), sizeof(left_size), cudaMemcpyDeviceToHost));
      if (left_size == split.left_size) {
        if (keep_left) cache.ranges.emplace(std::make_pair(begin, begin + left_size), !buffer);
        if (keep_right) cache.ranges.emplace(std::make_pair(begin + left_size, end), !buffer);
      }
      p.time.node_partition_ms += elapsed(partition_start);
    }
  }
  return split;
}
#endif

#if PP_CUDATREE_DEVICE_SPLIT
DeviceSplit CudaSplitter::split_device(const void* samples, bool wide_ids, Index n,
                                       const std::uint16_t* features_device, const std::vector<Index>& features) {
  auto& p = *impl_;
  auto waiting = Clock::now();
  std::lock_guard<std::mutex> lock(p.mutex);
  p.time.queue_wait_ms += elapsed(waiting);
  DeviceScope device(p.device);
  auto start = Clock::now();
  if (!samples || !features_device || n > p.rows || features.empty() || features.size() > p.cols ||
      std::any_of(features.begin(), features.end(), [&](Index feature) {return feature >= p.cols;}))
    throw std::invalid_argument("invalid CudaTree GPU node or candidates");
  ++p.time.calls;
  const auto result = wide_ids ? p.search(static_cast<const Index*>(samples), n, features, 1, features_device)
      : p.search(static_cast<const std::uint16_t*>(samples), n, features, 1, features_device);
  p.time.split_wall_ms += elapsed(start);
  return result;
}
#endif
} // namespace pp
