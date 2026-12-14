// Device selection, persistent allocations, transfers and CUDA event timing.
#include "Run.h"
#include "SplitKernel.cuh"

#include <cub/device/device_segmented_radix_sort.cuh>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace ranger {
namespace node_level {
namespace {

void check(cudaError_t error, const char* action) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(error));
  }
}

template <class T>
struct Buffer {
  T* data = nullptr;
  std::size_t capacity = 0;

  ~Buffer() { cudaFree(data); }

  void release() {
    if (data) {
      check(cudaFree(data), "release CUDA buffer");
      data = nullptr;
      capacity = 0;
    }
  }

  void reserve(std::size_t size) {
    if (size <= capacity) {
      return;
    }
    release();
    check(cudaMalloc(&data, size * sizeof(T)), "allocate CUDA workspace");
    capacity = size;
  }

  std::size_t upload(const std::vector<T>& source, cudaStream_t stream) {
    const auto bytes = source.size() * sizeof(T);
    if (bytes) {
      check(cudaMemcpyAsync(data, source.data(), bytes, cudaMemcpyHostToDevice, stream), "upload split batch");
    }
    return bytes;
  }
};

struct Resources {
  cudaEvent_t start = nullptr, finish = nullptr, sort_start = nullptr;
  cudaStream_t stream = nullptr;

  ~Resources() {
    if (sort_start) cudaEventDestroy(sort_start);
    if (finish) cudaEventDestroy(finish);
    if (start) cudaEventDestroy(start);
    if (stream) cudaStreamDestroy(stream);
  }
};

class CudaBackend final : public Backend {
public:
  CudaBackend(std::ostream& log, int threads) : threads(threads) {
    if (threads != 32 && threads != 64 && threads != 128 && threads != 256) {
      throw std::invalid_argument("CUDA block size must be 32, 64, 128 or 256");
    }
    int count = 0;
    auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count != 1) {
      throw std::runtime_error("CUDA requires exactly one visible GPU. Set CUDA_VISIBLE_DEVICES to its UUID. "
          "Visible count: " + std::to_string(count) + ", CUDA status: " + cudaGetErrorString(status));
    }
    check(cudaSetDevice(0), "select logical CUDA device 0");
    check(cudaGetDeviceProperties(&device, 0), "read CUDA device properties");
    std::ostringstream uuid;
    uuid << "GPU-" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
      if (i == 4 || i == 6 || i == 8 || i == 10) uuid << '-';
      uuid << std::setw(2) << static_cast<unsigned>(static_cast<unsigned char>(device.uuid.bytes[i]));
    }
    const auto* visible = std::getenv("CUDA_VISIBLE_DEVICES");
    if (!visible || uuid.str() != visible) {
      throw std::runtime_error("Set CUDA_VISIBLE_DEVICES to the selected GPU UUID " + uuid.str());
    }
    log << "CUDA device 0: " << device.name << ", " << uuid.str() << ", visible GPUs: " << count << std::endl;

    check(cudaStreamCreateWithFlags(&resources.stream, cudaStreamNonBlocking), "create CUDA stream");
    check(cudaEventCreate(&resources.start), "create start event");
    check(cudaEventCreate(&resources.finish), "create finish event");
    check(cudaEventCreate(&resources.sort_start), "create sort event");
    // Initialize the context and load the split kernel before grow timing.
    const Node warmup_node{0, 0, 0, 0, 1, 0};
    nodes.reserve(1);
    results.reserve(1);
    nodes.upload({warmup_node}, resources.stream);
    launchSplitKernel(nodes.data, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, {}, 0, results.data, 1, threads, resources.stream);
    check(cudaGetLastError(), "launch CUDA warmup");
    check(cudaStreamSynchronize(resources.stream), "wait for CUDA warmup");
  }

  std::size_t loadResident(const IndexCache& cache, const std::vector<unsigned>& response) override {
    resident_ranks.reserve(cache.ranks.size());
    resident_values.reserve(cache.values.size());
    resident_labels.reserve(response.size());
    stride = cache.stride;
    sort_stride = cache.sort_stride;
    sort_bits = cache.max_sort_bits;
    x_rows = cache.x_rows;
    resident_x.reserve(cache.x_columns.size());
    resident_sort_ranks.reserve(cache.sort_ranks.size());
    resident_sort_values.reserve(cache.sort_values.size());
    const auto bytes = resident_ranks.upload(cache.ranks, resources.stream)
        + resident_x.upload(cache.x_columns, resources.stream)
        + resident_sort_ranks.upload(cache.sort_ranks, resources.stream)
        + resident_sort_values.upload(cache.sort_values, resources.stream)
        + resident_values.upload(cache.values, resources.stream)
        + resident_labels.upload(response, resources.stream);
    check(cudaStreamSynchronize(resources.stream), "wait for resident dataset");
    return bytes;
  }

  void setPartitionThreshold(std::size_t threshold) override { partition_threshold = threshold; }
  const unsigned* deviceSamples() const override { return current_samples; }

  void beginTree(const std::vector<unsigned>& rows) override {
    samples_a.reserve(rows.size());
    samples_b.reserve(rows.size());
    samples_a.upload(rows, resources.stream);
    check(cudaStreamSynchronize(resources.stream), "upload tree samples");
    current_samples = samples_a.data;
    next_samples = samples_b.data;
  }

  std::vector<unsigned> partition(const std::vector<PartitionTask>& tasks, std::size_t classes, Timing& timing) override {
    const auto start = Clock::now();
    partition_tasks.reserve(tasks.size());
    partition_counts.reserve(tasks.size() * classes);
    partition_tasks.upload(tasks, resources.stream);
    //hybrid function: large tasks use the multi-block partition, the rest one block per task
    std::vector<unsigned> small_ids;
    std::vector<PartitionJob> jobs;
    unsigned total_chunks = 0;
    for (std::size_t t = 0; t < tasks.size(); ++t) {
      if (tasks[t].count > partition_threshold) {
        jobs.push_back({static_cast<unsigned>(t), total_chunks});
        total_chunks += static_cast<unsigned>((tasks[t].count + part_chunk - 1) / part_chunk);
      } else {
        small_ids.push_back(static_cast<unsigned>(t));
      }
    }
    timing.data_level_partitions += jobs.size();
    if (jobs.empty()) {
      launchPartition(partition_tasks.data, nullptr, static_cast<unsigned>(tasks.size()), resident_x.data, x_rows,
          current_samples, next_samples, static_cast<unsigned>(classes), resident_labels.data, partition_counts.data,
          resources.stream);
      check(cudaGetLastError(), "launch device partition");
    } else {
      check(cudaMemsetAsync(partition_counts.data, 0, tasks.size() * classes * sizeof(unsigned), resources.stream),
          "clear partition counts");
      if (!small_ids.empty()) {
        partition_ids.reserve(small_ids.size());
        partition_ids.upload(small_ids, resources.stream);
        launchPartition(partition_tasks.data, partition_ids.data, static_cast<unsigned>(small_ids.size()),
            resident_x.data, x_rows, current_samples, next_samples, static_cast<unsigned>(classes),
            resident_labels.data, partition_counts.data, resources.stream);
        check(cudaGetLastError(), "launch node-level partition");
      }
      partition_jobs.reserve(jobs.size());
      partition_chunk_left.reserve(total_chunks);
      partition_jobs.upload(jobs, resources.stream);
      launchChunkedPartition(partition_tasks.data, partition_jobs.data, static_cast<unsigned>(jobs.size()),
          total_chunks, resident_x.data, x_rows, current_samples, next_samples, static_cast<unsigned>(classes),
          resident_labels.data, partition_chunk_left.data, partition_counts.data, resources.stream);
      check(cudaGetLastError(), "launch data-level partition");
    }
    std::vector<unsigned> counts_out(tasks.size() * classes);
    check(cudaMemcpyAsync(counts_out.data(), partition_counts.data, counts_out.size() * sizeof(unsigned),
        cudaMemcpyDeviceToHost, resources.stream), "download partition counts");
    check(cudaStreamSynchronize(resources.stream), "wait for device partition");
    std::swap(current_samples, next_samples);
    timing.partition = elapsed(start);
    return counts_out;
  }

  std::vector<Split> search(const Batch& batch, Timing& timing) override {
    if (batch.nodes.empty()) {
      return {};
    }
    if (batch.nodes.size() > static_cast<std::size_t>(device.maxGridSize[0]) ||
        batch.classes > (device.sharedMemPerBlock - 256 * sizeof(Split) - (8 + max_histogram_values * 32) * sizeof(unsigned)) / sizeof(unsigned)) {
      throw std::length_error("Split batch exceeds CUDA grid or class workspace capacity");
    }
    auto start = Clock::now();
    std::vector<Split> output(batch.nodes.size());
    nodes.reserve(batch.nodes.size());
    features.reserve(batch.features.size());
    values.reserve(batch.values.size());
    labels.reserve(batch.labels.size());
    counts.reserve(batch.class_counts.size());
    histogram_values.reserve(batch.histogram_values.size());
    histogram_counts.reserve(batch.histogram_counts.size());
    sample_rows.reserve(batch.sample_rows.size());
    results.reserve(output.size());
    const auto segment_count = batch.segments.size();
    const unsigned* rows_source = batch.device_samples ? current_samples : sample_rows.data;
    std::vector<SortJob> jobs;
    std::vector<unsigned> node_chunks(batch.nodes.size() + 1);
    unsigned chunk_total = 0;
    std::vector<int> segment_begin(segment_count), segment_end(segment_count);
    //hybrid function: chunked is per node, so one batch can mix data-level and node-level nodes
    std::size_t chunked_nodes = 0;
    for (const auto& node : batch.nodes) chunked_nodes += node.chunked;
    if (segment_count) {
      if (chunked_nodes < batch.nodes.size() && threads != static_cast<int>(scan_threads)) {
        throw std::invalid_argument("Node-level GPU sorting requires 128 threads per block");
      }
      if (batch.sorted_total >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("GPU sort batch exceeds 32-bit key offsets");
      }
      for (std::size_t i = 0; i < segment_count; ++i) {
        segment_begin[i] = static_cast<int>(batch.segments[i].key_offset);
        segment_end[i] = static_cast<int>(batch.segments[i].key_offset + batch.segments[i].samples);
      }
      segments.reserve(segment_count);
      segment_begins.reserve(segment_count);
      segment_ends.reserve(segment_count);
      sort_keys.reserve(batch.sorted_total);
      sorted_keys.reserve(batch.sorted_total);
    }
    std::size_t job_index = 0, hist_cells = 0;
    std::vector<HistJob> hist_jobs;
    std::vector<unsigned> node_hists(batch.nodes.size() + 1);
    unsigned hist_chunks = 0;
    for (std::size_t n = 0; n < batch.nodes.size(); ++n) {
      const auto& node = batch.nodes[n];
      node_chunks[n] = chunk_total;
      node_hists[n] = static_cast<unsigned>(hist_jobs.size());
      for (std::size_t rank = 0; rank < node.feature_count; ++rank) {
        const auto& feature = batch.features[node.first_feature + rank];
        if (!node.chunked) {
          continue;  // node-level: one block per node scans its own features
        }
        if (feature.sorted) {
          jobs.push_back({feature.offset, node.samples, feature.value_offset, rank, n, chunk_total});
          chunk_total += static_cast<unsigned>((node.samples + scan_chunk - 1) / scan_chunk);
          ++job_index;
        } else if (feature.resident) {
          hist_jobs.push_back({feature.offset, feature.bins, rank, n, node.sample_offset, node.samples, hist_cells, hist_chunks});
          hist_chunks += static_cast<unsigned>((node.samples + hist_chunk - 1) / hist_chunk);
          hist_cells += feature.bins * batch.classes;
        }
      }
    }
    node_chunks[batch.nodes.size()] = chunk_total;
    node_hists[batch.nodes.size()] = static_cast<unsigned>(hist_jobs.size());
    if (chunked_nodes == batch.nodes.size() && job_index != segment_count) throw std::logic_error("Sort segments do not match sorted features");
    sort_jobs.reserve(jobs.size());
    node_chunk_buffer.reserve(node_chunks.size());
    node_hist_buffer.reserve(node_hists.size());
    chunk_counts.reserve(std::size_t(chunk_total) * batch.classes);
    chunk_best.reserve(chunk_total);
    hist_job_buffer.reserve(hist_jobs.size());
    histograms.reserve(hist_cells);
    hist_best.reserve(hist_jobs.size());
    timing.allocation = elapsed(start);

    start = Clock::now();
    if (segment_count) {
      timing.upload_bytes += segments.upload(batch.segments, resources.stream)
          + segment_begins.upload(segment_begin, resources.stream) + segment_ends.upload(segment_end, resources.stream);
    }
    timing.upload_bytes += sort_jobs.upload(jobs, resources.stream) + node_chunk_buffer.upload(node_chunks, resources.stream)
        + node_hist_buffer.upload(node_hists, resources.stream) + hist_job_buffer.upload(hist_jobs, resources.stream);
    timing.upload_bytes += nodes.upload(batch.nodes, resources.stream) + features.upload(batch.features, resources.stream)
        + values.upload(batch.values, resources.stream) + labels.upload(batch.labels, resources.stream)
        + counts.upload(batch.class_counts, resources.stream)
        + histogram_values.upload(batch.histogram_values, resources.stream)
        + histogram_counts.upload(batch.histogram_counts, resources.stream)
        + sample_rows.upload(batch.sample_rows, resources.stream);
    check(cudaStreamSynchronize(resources.stream), "wait for split uploads");
    timing.upload = elapsed(start);

    start = Clock::now();
    check(cudaEventRecord(resources.sort_start, resources.stream), "record sort start");
    if (segment_count) {
      launchGatherKeys(segments.data, static_cast<unsigned>(segment_count), rows_source,
          resident_sort_ranks.data, sort_stride, resident_labels.data, sort_keys.data, resources.stream);
      check(cudaGetLastError(), "launch sort key gather");
      std::size_t temp_bytes = 0;
      const int end_bit = 8 + static_cast<int>(sort_bits);
      check(cub::DeviceSegmentedRadixSort::SortKeys(nullptr, temp_bytes, sort_keys.data, sorted_keys.data,
          static_cast<int>(batch.sorted_total), static_cast<int>(segment_count), segment_begins.data,
          segment_ends.data, 8, end_bit, resources.stream), "size segmented sort");
      sort_temp.reserve(temp_bytes);
      check(cub::DeviceSegmentedRadixSort::SortKeys(sort_temp.data, temp_bytes, sort_keys.data, sorted_keys.data,
          static_cast<int>(batch.sorted_total), static_cast<int>(segment_count), segment_begins.data,
          segment_ends.data, 8, end_bit, resources.stream), "segmented sort");
    }
    check(cudaEventRecord(resources.start, resources.stream), "record split start");
    const ResidentView kernel_view{resident_ranks.data, resident_values.data, resident_labels.data, rows_source, stride,
        sorted_keys.data, resident_sort_values.data};
    launchSplitKernel(nodes.data, features.data, values.data, labels.data, counts.data,
        histogram_values.data, histogram_counts.data, kernel_view, batch.classes,
        results.data, static_cast<unsigned>(output.size()), threads, resources.stream);
    check(cudaGetLastError(), "launch node-level split kernel");
    const auto& view = kernel_view;
    if (!hist_jobs.empty()) {
      if (hist_cells) {
        check(cudaMemsetAsync(histograms.data, 0, hist_cells * sizeof(unsigned), resources.stream), "clear histograms");
      }
      launchHistograms(nodes.data, hist_job_buffer.data, static_cast<unsigned>(hist_jobs.size()), hist_chunks,
          counts.data, view, static_cast<unsigned>(batch.classes), histograms.data, hist_best.data, resources.stream);
      check(cudaGetLastError(), "launch resident histograms");
    }
    if (!jobs.empty()) {
      launchSortedScan(nodes.data, sort_jobs.data, static_cast<unsigned>(jobs.size()), chunk_total,
          node_chunk_buffer.data, static_cast<unsigned>(output.size()), sorted_keys.data, resident_sort_values.data,
          counts.data, static_cast<unsigned>(batch.classes), chunk_counts.data, chunk_best.data, results.data,
          resources.stream);
      check(cudaGetLastError(), "launch chunked sorted scan");
    }
    if (!jobs.empty() || !hist_jobs.empty()) {
      launchMerge(node_chunk_buffer.data, chunk_best.data, node_hist_buffer.data, hist_best.data,
          static_cast<unsigned>(output.size()), results.data, resources.stream);
      check(cudaGetLastError(), "launch split merge");
    }
    check(cudaEventRecord(resources.finish, resources.stream), "record split finish");
    check(cudaEventSynchronize(resources.finish), "wait for node-level split kernel");
    timing.kernel_wait = elapsed(start);
    float kernel = 0;
    check(cudaEventElapsedTime(&kernel, resources.start, resources.finish), "measure split kernel");
    timing.kernel_event = kernel;
    float sorting = 0;
    check(cudaEventElapsedTime(&sorting, resources.sort_start, resources.start), "measure GPU sort");
    timing.gpu_sort = sorting;

    start = Clock::now();
    timing.download_bytes = output.size() * sizeof(Split);
    check(cudaMemcpyAsync(output.data(), results.data, timing.download_bytes,
        cudaMemcpyDeviceToHost, resources.stream), "download split results");
    check(cudaStreamSynchronize(resources.stream), "wait for split results");
    timing.download = elapsed(start);
    return output;
  }

  void release() override {
    nodes.release();
    features.release();
    values.release();
    labels.release();
    counts.release();
    histogram_values.release();
    histogram_counts.release();
    sample_rows.release();
    samples_a.release();
    samples_b.release();
    current_samples = next_samples = nullptr;
    resident_x.release();
    partition_tasks.release();
    partition_counts.release();
    partition_ids.release();
    partition_jobs.release();
    partition_chunk_left.release();
    resident_ranks.release();
    resident_values.release();
    resident_labels.release();
    resident_sort_ranks.release();
    resident_sort_values.release();
    segments.release();
    segment_begins.release();
    segment_ends.release();
    sort_keys.release();
    sorted_keys.release();
    sort_temp.release();
    sort_jobs.release();
    node_chunk_buffer.release();
    chunk_counts.release();
    chunk_best.release();
    node_hist_buffer.release();
    hist_job_buffer.release();
    histograms.release();
    hist_best.release();
    results.release();
  }

private:
  int threads;
  cudaDeviceProp device{};
  Resources resources;
  Buffer<Node> nodes;
  Buffer<Feature> features;
  Buffer<double> values, histogram_values;
  Buffer<unsigned> labels, counts, histogram_counts;
  Buffer<Split> results;
  Buffer<unsigned> sample_rows, resident_labels;
  Buffer<unsigned char> resident_ranks;
  Buffer<double> resident_values, resident_sort_values;
  Buffer<unsigned> resident_sort_ranks, sort_keys, sorted_keys;
  Buffer<SortSegment> segments;
  Buffer<int> segment_begins, segment_ends;
  Buffer<SortJob> sort_jobs;
  Buffer<unsigned> node_chunk_buffer, chunk_counts;
  Buffer<Split> chunk_best, hist_best;
  Buffer<unsigned> samples_a, samples_b, partition_counts;
  Buffer<PartitionTask> partition_tasks;
  //hybrid function
  Buffer<unsigned> partition_ids, partition_chunk_left;
  Buffer<PartitionJob> partition_jobs;
  std::size_t partition_threshold = std::numeric_limits<std::size_t>::max();
  Buffer<double> resident_x;
  unsigned* current_samples = nullptr;
  unsigned* next_samples = nullptr;
  std::size_t x_rows = 0;
  Buffer<HistJob> hist_job_buffer;
  Buffer<unsigned> node_hist_buffer, histograms;
  Buffer<unsigned char> sort_temp;
  std::size_t stride = 0, sort_stride = 0, sort_bits = 0;
};

} // namespace

std::unique_ptr<Backend> makeCudaBackend(std::ostream& log, int threads) {
  return std::make_unique<CudaBackend>(log, threads);
}

} // namespace node_level
} // namespace ranger
