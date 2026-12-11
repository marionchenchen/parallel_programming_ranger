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
#include <memory>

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
  void begin(cudaStream_t stream = nullptr) {if (enabled) check(cudaEventRecord(start, stream));}
  void finish(double& ms, cudaStream_t stream = nullptr) {
    if (enabled) {
      check(cudaEventRecord(end, stream)); check(cudaEventSynchronize(end));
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
  thrust::device_vector<Index> ranks;
  std::vector<std::size_t> dictionary_offsets;
  std::vector<int> rank_bits;
  thrust::device_vector<Index> y, ids, counts;
  thrust::device_vector<Candidate> winners, best;
  // A workspace belongs to a feature lane, never to another node. Each lane
  // owns its CUB temporary storage so concurrently running sorts cannot alias.
  struct Lane {
    cudaStream_t stream{};
    cudaEvent_t done{};
    thrust::device_vector<Index> keys, sorted_keys, labels, sorted_labels;
    thrust::device_vector<WideCount> block_counts, block_offsets;
    thrust::device_vector<unsigned char> temporary;
    Lane() {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      auto error = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
      if (error != cudaSuccess) {cudaStreamDestroy(stream); check(error);}
    }
    ~Lane() {
      // Also drain outstanding work on exception before releasing its buffers.
      cudaStreamSynchronize(stream);
      cudaEventDestroy(done); cudaStreamDestroy(stream);
    }
  };
  std::vector<std::unique_ptr<Lane>> lanes;
  cudaEvent_t counts_ready{};
  thrust::device_vector<unsigned char> temporary;
  std::size_t reduce_bytes = 0;
  Timings time;
  Stage stage;
  Impl(const Dataset& d, bool profile) : rows(d.rows), cols(d.cols), classes(d.classes), stage(profile) {
    check(cudaGetDevice(&device));
    auto start = Clock::now();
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
    check(cudaDeviceSynchronize());
    time.upload_ms = elapsed(start);
    check(cudaEventCreateWithFlags(&counts_ready, cudaEventDisableTiming));
  }
  ~Impl() {
    DeviceScope scope(device);
    lanes.clear();
    cudaEventDestroy(counts_ready);
  }
  void validate(const Node& node) const {
    if (!node.min_leaf || node.samples.size() > UINT32_MAX || node.features.size() > UINT32_MAX)
      throw std::invalid_argument("invalid node size/min_leaf");
    for (Index s : node.samples) if (s >= rows) throw std::invalid_argument("invalid sample ID");
    for (Index f : node.features) if (f >= cols) throw std::invalid_argument("invalid feature ID");
  }
  void prepare(Index n, std::size_t blocks, const std::vector<Index>& features) {
    const std::size_t feature_count = features.size();
    if (classes > std::numeric_limits<std::size_t>::max() / sizeof(WideCount) / blocks || feature_count > winners.max_size() / blocks)
      throw std::length_error("CUDA scratch size overflow");
    while (lanes.size() < feature_count) lanes.emplace_back(std::make_unique<Lane>());
    grow(winners, blocks * feature_count); grow(best, 1);
    for (std::size_t rank = 0; rank < feature_count; ++rank) {
      auto& lane = *lanes[rank];
      grow(lane.keys, n); grow(lane.sorted_keys, n);
      grow(lane.labels, n); grow(lane.sorted_labels, n);
      grow(lane.block_counts, blocks * classes); grow(lane.block_offsets, blocks * classes);
      std::size_t sort_bytes = 0, scan_bytes = 0;
      check(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, ptr(lane.keys), ptr(lane.sorted_keys),
        ptr(lane.labels), ptr(lane.sorted_labels), n, 0, rank_bits[features[rank]], lane.stream));
      const std::size_t group_classes = std::min<std::size_t>(classes, INT_MAX / blocks);
      check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, ptr(lane.block_counts),
        ptr(lane.block_offsets), static_cast<int>(group_classes * blocks), lane.stream));
      grow(lane.temporary, std::max({sort_bytes, scan_bytes, std::size_t(1)}));
    }
    check(cub::DeviceReduce::Reduce(nullptr, reduce_bytes, ptr(winners), ptr(best),
      blocks * feature_count, Better{}, invalid()));
    grow(temporary, std::max(reduce_bytes, std::size_t(1)));
  }
  void scan_blocks(std::size_t blocks, Lane& lane) {
    const std::size_t group_classes = INT_MAX / blocks;
    for (std::size_t c = 0; c < classes; c += group_classes) {
      const std::size_t offset = c * blocks;
      const int items = static_cast<int>(std::min<std::size_t>(classes - c, group_classes) * blocks);
      std::size_t bytes = lane.temporary.size();
      check(cub::DeviceScan::ExclusiveSum(ptr(lane.temporary), bytes, ptr(lane.block_counts) + offset,
        ptr(lane.block_offsets) + offset, items, lane.stream));
    }
  }
  void count(const Node& node) {
    stage.begin();
    grow(ids, node.samples.size());
    if (!node.samples.empty())
      check(cudaMemcpy(ptr(ids), node.samples.data(), node.samples.size() * sizeof(Index),
                       cudaMemcpyHostToDevice));
    stage.finish(time.transfer_ms);
    stage.begin();
    check(cudaMemset(ptr(counts), 0, classes * sizeof(Index)));
    if (!node.samples.empty()) {
      unsigned blocks = (node.samples.size() + block_size - 1) / block_size;
      count_classes<<<blocks, block_size>>>(ptr(y), ptr(ids), node.samples.size(), classes, ptr(counts));
      check(cudaGetLastError());
    }
    stage.finish(time.count_ms);
  }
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
  p.validate(node); p.count(node);
  thrust::host_vector<Index> h = p.counts;
  return {h.begin(), h.end()};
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
  const Index n = node.samples.size();
  Split result;
  if (n >= 2ULL * node.min_leaf && !node.features.empty()) {
    const std::size_t blocks = (std::size_t(n) + block_size - 1) / block_size;
    p.prepare(n, blocks, node.features);
    p.count(node);
    check(cudaEventRecord(p.counts_ready));
    for (std::size_t rank = 0; rank < node.features.size(); ++rank) {
      auto& lane = *p.lanes[rank];
      check(cudaStreamWaitEvent(lane.stream, p.counts_ready, 0));
      p.stage.begin(lane.stream);
      gather<<<blocks, block_size, 0, lane.stream>>>(ptr(p.ranks), ptr(p.y), ptr(p.ids), p.rows,
        node.features[rank], n, ptr(lane.keys), ptr(lane.labels));
      check(cudaGetLastError());
      std::size_t bytes = lane.temporary.size();
      check(cub::DeviceRadixSort::SortPairs(ptr(lane.temporary), bytes,
        ptr(lane.keys), ptr(lane.sorted_keys), ptr(lane.labels), ptr(lane.sorted_labels), n,
        0, p.rank_bits[node.features[rank]], lane.stream));
      p.stage.finish(p.time.sort_ms, lane.stream);
      p.stage.begin(lane.stream);
      count_sorted_blocks<<<blocks, block_size, 0, lane.stream>>>(ptr(lane.sorted_labels), n,
        p.classes, ptr(lane.block_counts));
      check(cudaGetLastError());
      p.scan_blocks(blocks, lane);
      p.stage.finish(p.time.scan_ms, lane.stream);
      p.stage.begin(lane.stream);
      scan_score_splits<<<blocks, block_size, 0, lane.stream>>>(ptr(lane.sorted_keys),
        ptr(p.dictionary) + p.dictionary_offsets[node.features[rank]], ptr(lane.sorted_labels),
        ptr(lane.block_offsets), ptr(p.counts), n, p.classes, node.min_leaf, rank,
        ptr(p.winners) + rank * blocks);
      check(cudaGetLastError());
      p.stage.finish(p.time.score_ms, lane.stream);
      check(cudaEventRecord(lane.done, lane.stream));
    }
    // The original feature rank remains the tie breaker regardless of which
    // stream finishes first. Join every lane before the single final reduction.
    for (std::size_t rank = 0; rank < node.features.size(); ++rank)
      check(cudaStreamWaitEvent(nullptr, p.lanes[rank]->done, 0));
    p.stage.begin();
    std::size_t bytes = p.temporary.size();
    check(cub::DeviceReduce::Reduce(ptr(p.temporary), bytes, ptr(p.winners), ptr(p.best),
                                    blocks * node.features.size(), Better{}, invalid()));
    Candidate best;
    check(cudaMemcpy(&best, ptr(p.best), sizeof(best), cudaMemcpyDeviceToHost));
    p.stage.finish(p.time.reduce_ms); // includes final result transfer
    check(cudaDeviceSynchronize());
    if (best.score >= 0)
      result = {true, node.features[best.feature_rank], best.threshold, best.score, best.position + 1};
  }
  p.time.split_wall_ms += elapsed(start);
  return result;
}
} // namespace pp
