#include "pp/ranger_adapter.hpp"
#ifdef PP_HAS_CUDA
#include "pp/gpu_prepared_split.hpp"
#endif
#include <map>
#include "Data.h"
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <atomic>
#include <algorithm>
#include <mutex>
#include <set>
#include <thread>
#include <sstream>

namespace pp {
namespace {
std::string env(const char* key, const char* fallback) {
  const char* v = std::getenv(key); return v ? v : fallback;
}
Dataset host;
std::unique_ptr<CudaSplitter> gpu;
bool gpu_preparation_enabled = false;
bool four_opt_node_cache_enabled = false;
std::atomic<std::size_t> gpu_node_uploads{0}, gpu_node_cache_hits{0};
#ifdef PP_RANGER_SERIAL_NODE_CACHE
std::atomic<std::int64_t> four_opt_pipeline_ns{0};
#endif
#ifdef PP_HAS_CUDA
std::unique_ptr<GpuPreparedSplitter> prepared_gpu;
// A worker owns one tree at a time. Ranges identify nodes independently of
// ranger's in-place sample ordering; GPU partitions preserve the same multiset.
thread_local std::map<std::pair<std::size_t, std::size_t>, GpuPreparedSplitter::DeviceNode> resident_nodes;
#endif
void clear_resident_nodes() {
#ifdef PP_HAS_CUDA
  resident_nodes.clear();
#endif
#ifdef PP_RANGER_SERIAL_NODE_CACHE
  if (four_opt_node_cache_enabled) CudaSplitter::clear_ranger_node_ranges();
#endif
}
Timings backend_timings() {
#ifdef PP_HAS_CUDA
  if (prepared_gpu) return prepared_gpu->timings();
#endif
  return gpu ? gpu->timings() : Timings{};
}
Timings cpu_time;
double grow_ms = 0;
bool progress_enabled = false;
thread_local std::size_t tree_index = 0, tree_total = 0, tree_splits = 0;
std::chrono::steady_clock::time_point forest_start;
thread_local std::chrono::steady_clock::time_point last_progress;
std::mutex progress_mutex, cpu_metrics_mutex;
std::string native_split_csv;
std::size_t native_split_min_samples = 0;
std::vector<std::pair<std::size_t, double>> native_split_timings;
std::set<std::thread::id> worker_threads;
std::atomic<std::size_t> completed_trees{0};
std::string routing_backend = "ranger";
std::size_t cuda_threshold = 0;
std::atomic<std::size_t> native_calls{0}, cuda_calls{0}, native_max{0}, cuda_min{SIZE_MAX};
void record_max(std::atomic<std::size_t>& value, std::size_t n) {
  auto old = value.load(std::memory_order_relaxed);
  while (old < n && !value.compare_exchange_weak(old, n, std::memory_order_relaxed)) {}
}
void record_min(std::atomic<std::size_t>& value, std::size_t n) {
  auto old = value.load(std::memory_order_relaxed);
  while (old > n && !value.compare_exchange_weak(old, n, std::memory_order_relaxed)) {}
}
double ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
}
RangerSession::RangerSession() {
  clear_resident_nodes();
#ifdef PP_HAS_CUDA
  prepared_gpu.reset();
#endif
  gpu.reset();
  host = Dataset{};
  cpu_time = Timings{};
  grow_ms = 0;
  completed_trees = 0;
  worker_threads.clear();
  routing_backend = "ranger";
  gpu_preparation_enabled = false; gpu_node_uploads = 0; gpu_node_cache_hits = 0;
  four_opt_node_cache_enabled = false;
#ifdef PP_RANGER_SERIAL_NODE_CACHE
  four_opt_pipeline_ns = 0;
#endif
  cuda_threshold = 0;
  native_calls = 0; cuda_calls = 0; native_max = 0; cuda_min = SIZE_MAX;
  progress_enabled = env("PP_RF_PROGRESS", "0") == "1";
  native_split_csv = env("PP_RF_NATIVE_SPLIT_CSV", "");
  native_split_timings.clear();
  if (!native_split_csv.empty()) {
    native_split_min_samples = std::stoull(env("PP_RF_NATIVE_SPLIT_MIN_SAMPLES", "0"));
  }
}
void begin_tree(std::size_t index, std::size_t total) {
  clear_resident_nodes();
  tree_index = index; tree_total = total; tree_splits = 0;
  last_progress = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(progress_mutex);
  worker_threads.insert(std::this_thread::get_id());
  if (!progress_enabled) return;
  const auto done = completed_trees.load();
  std::ostringstream line;
  line << "[Train] Tree " << index + 1 << "/" << total << " started; completed "
       << done << "/" << total << " (" << 100 * done / total << "%)\n";
  std::cerr << line.str();
}
void end_tree() {
  clear_resident_nodes();
  std::lock_guard<std::mutex> lock(progress_mutex);
  const auto done = completed_trees.fetch_add(1) + 1;
  if (!progress_enabled) return;
  const double seconds = ms(forest_start) / 1000;
  std::ostringstream line;
  line << "[Train] Completed " << done << "/" << tree_total << " trees ("
       << 100 * done / tree_total << "%), tree=" << tree_index + 1 << ", split searches=" << tree_splits
       << ", elapsed=" << seconds << "s, ETA=" << seconds / done * (tree_total - done) << "s\n";
  std::cerr << line.str();
}
RangerSession::~RangerSession() {
  clear_resident_nodes();
#ifdef PP_HAS_CUDA
  prepared_gpu.reset();
#endif
  gpu.reset();
  host = Dataset{};
}
bool custom_backend() {return env("PP_RF_BACKEND", "ranger") != "ranger";}
bool use_custom_split(std::size_t n) {
  if (progress_enabled) {
    ++tree_splits;
    auto now = std::chrono::steady_clock::now();
    if (now - last_progress >= std::chrono::seconds(2)) {
      last_progress = now;
      std::lock_guard<std::mutex> lock(progress_mutex);
      std::ostringstream line;
      line << "[Train] Tree " << tree_index + 1 << "/" << tree_total
           << ": split searches=" << tree_splits << ", current node samples=" << n
           << ", elapsed=" << ms(forest_start) / 1000 << "s\n";
      std::cerr << line.str();
    }
  }
  const bool use = routing_backend != "ranger" &&
                   (routing_backend != "cuda" || n > cuda_threshold);
  if (!use) {
    native_calls.fetch_add(1, std::memory_order_relaxed);
    record_max(native_max, n);
  } else if (routing_backend == "cuda") {
    cuda_calls.fetch_add(1, std::memory_order_relaxed);
    record_min(cuda_min, n);
  }
  return use;
}
bool depth_first() {return env("PP_RF_TRAVERSAL", "bfs") == "dfs";}
void preflight() {
  auto backend = env("PP_RF_BACKEND", "ranger");
  if (backend != "ranger" && backend != "cpu" && backend != "cuda")
    throw std::invalid_argument("PP_RF_BACKEND must be ranger, cpu, or cuda");
  routing_backend = backend;
  auto preparation = env("PP_RF_GPU_PREPARE", "0");
  if (preparation != "0" && preparation != "1")
    throw std::invalid_argument("PP_RF_GPU_PREPARE must be 0 or 1");
  gpu_preparation_enabled = preparation == "1";
  if (gpu_preparation_enabled && backend != "cuda")
    throw std::invalid_argument("PP_RF_GPU_PREPARE requires PP_RF_BACKEND=cuda");
  const auto node_cache = env("PP_RF_FOUR_OPT_NODE_CACHE", "0");
  if (node_cache != "0" && node_cache != "1")
    throw std::invalid_argument("PP_RF_FOUR_OPT_NODE_CACHE must be 0 or 1");
  const auto serial_cache = env("PP_RF_SERIAL_NODE_CACHE", node_cache.c_str());
  if (serial_cache != "0" && serial_cache != "1")
    throw std::invalid_argument("PP_RF_SERIAL_NODE_CACHE must be 0 or 1");
  four_opt_node_cache_enabled = serial_cache == "1";
  if (four_opt_node_cache_enabled) {
#ifndef PP_RANGER_SERIAL_NODE_CACHE
    throw std::invalid_argument("GPU node cache requires a serial data-level build");
#endif
    if (backend != "cuda" || gpu_preparation_enabled)
      throw std::invalid_argument("GPU node cache requires PP_RF_BACKEND=cuda and PP_RF_GPU_PREPARE=0");
  }
  auto threshold = env("PP_RF_CUDA_THRESHOLD", "0");
  if (threshold.empty() || !std::all_of(threshold.begin(), threshold.end(),
      [](char c) {return c >= '0' && c <= '9';}))
    throw std::invalid_argument("PP_RF_CUDA_THRESHOLD must be a nonnegative integer");
  cuda_threshold = std::stoull(threshold);
  auto traversal = env("PP_RF_TRAVERSAL", "bfs");
  if (traversal != "bfs" && traversal != "dfs")
    throw std::invalid_argument("PP_RF_TRAVERSAL must be bfs or dfs");
  if (backend == "cuda") {
    std::string reason;
    if (!cuda_available(reason)) throw std::runtime_error("CUDA unavailable: " + reason);
  }
}
void initialize_ranger(const ranger::Data& data, const std::vector<unsigned int>& labels, std::size_t classes) {
  if (!custom_backend()) return;
  if (classes > UINT32_MAX) throw std::invalid_argument("too many classes");
  host.rows = data.getNumRows(); host.cols = data.getNumCols(); host.classes = classes;
  if (!host.rows || !host.cols || host.rows > UINT32_MAX || host.cols > UINT32_MAX ||
      host.cols > host.x.max_size() / host.rows) throw std::invalid_argument("dataset is too large");
  host.x.resize(host.rows * host.cols);
  host.y.assign(labels.begin(), labels.end());
  for (std::size_t s = 0; s < host.rows; ++s)
    if (!std::isfinite(data.get_y(s, 0))) throw std::invalid_argument("nonfinite response is unsupported");
  for (std::size_t f = 0; f < host.cols; ++f) {
    if (!data.isOrderedVariable(f)) throw std::invalid_argument("unordered categorical features are unsupported");
    for (std::size_t s = 0; s < host.rows; ++s) host.x[f * host.rows + s] = data.get_x(s, f);
  }
  host.validate();
  if (env("PP_RF_BACKEND", "ranger") == "cuda") {
#ifdef PP_HAS_CUDA
    if (gpu_preparation_enabled)
      prepared_gpu = std::make_unique<GpuPreparedSplitter>(host, env("PP_RF_PROFILE", "0") == "1");
    else
#endif
      gpu = std::make_unique<CudaSplitter>(host, env("PP_RF_PROFILE", "0") == "1");
  }
}
Split ranger_split(const std::vector<std::size_t>& samples, std::size_t begin, std::size_t end,
                   const std::vector<std::size_t>& features, unsigned int min_leaf) {
  auto start = std::chrono::steady_clock::now();
  Node node;
  node.min_leaf = min_leaf;
  if (end - begin > UINT32_MAX) throw std::invalid_argument("bootstrap node exceeds 32-bit counts");
  node.features.assign(features.begin(), features.end());
#ifdef PP_HAS_CUDA
  if (prepared_gpu) {
    const auto key = std::make_pair(begin, end);
    auto found = resident_nodes.find(key);
    GpuPreparedSplitter::DeviceNode resident;
    if (found != resident_nodes.end()) {
      resident = std::move(found->second);
      resident_nodes.erase(found);
      gpu_node_cache_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
      // A root, or a node whose parent was searched by native ranger. Only
      // these nodes need CPU ID conversion and an H2D upload.
      node.samples.assign(samples.begin() + begin, samples.begin() + end);
      resident = prepared_gpu->upload_node(node.samples);
      gpu_node_uploads.fetch_add(1, std::memory_order_relaxed);
    }
    auto result = prepared_gpu->split(resident, node.features, node.min_leaf);
    if (result.valid) {
      auto children = prepared_gpu->partition(resident, result);
      resident_nodes.emplace(std::make_pair(begin, begin + result.left_size), std::move(children.first));
      resident_nodes.emplace(std::make_pair(begin + result.left_size, end), std::move(children.second));
    }
    return result;
  }
#endif
#ifdef PP_RANGER_SERIAL_NODE_CACHE
  if (gpu) {
    Split result;
    if (four_opt_node_cache_enabled) {
      result = gpu->split_ranger_cached(samples, begin, end, node.features, node.min_leaf, cuda_threshold);
    } else {
      node.samples.assign(samples.begin() + begin, samples.begin() + end);
      result = gpu->split(node);
    }
    four_opt_pipeline_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - start).count(), std::memory_order_relaxed);
    return result;
  }
#endif
  node.samples.assign(samples.begin() + begin, samples.begin() + end);
  if (gpu) return gpu->split(node);
  auto result = cpu_split(host, node);
  std::lock_guard<std::mutex> lock(cpu_metrics_mutex);
  ++cpu_time.calls; cpu_time.split_wall_ms += ms(start);
  return result;
}
GrowTimer::GrowTimer() {forest_start = start;}
GrowTimer::~GrowTimer() {grow_ms += ms(start);}
NativeSplitTimer::NativeSplitTimer(std::size_t node_samples) {
  if (!native_split_csv.empty() && routing_backend == "ranger" && node_samples > native_split_min_samples) {
    samples = node_samples;
    start = std::chrono::steady_clock::now();
  }
}
NativeSplitTimer::~NativeSplitTimer() {
  if (samples == 0) return;
  const double elapsed_ms = ms(start);
  std::lock_guard<std::mutex> lock(cpu_metrics_mutex);
  native_split_timings.emplace_back(samples, elapsed_ms);
}
void print_metrics(double total_ms) {
  if (!native_split_csv.empty()) {
    std::ofstream output(native_split_csv);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << "node_samples,split_wall_ms\n" << std::setprecision(12);
    for (const auto& entry : native_split_timings) {
      output << entry.first << ',' << entry.second << '\n';
    }
    output.close();
  }
  const auto t = routing_backend == "cuda" ? backend_timings() : cpu_time;
  std::cout << std::setprecision(12) << "PP_METRICS {\"backend\":\"" << env("PP_RF_BACKEND", "ranger")
    << "\",\"traversal\":\"" << env("PP_RF_TRAVERSAL", "bfs")
    << "\",\"gpu_preparation\":" << (gpu_preparation_enabled ? "true" : "false")
    << ",\"four_opt_node_cache\":" << (four_opt_node_cache_enabled ? "true" : "false")
    << ",\"sample_id_uploads\":" << t.sample_id_uploads
    << ",\"sample_id_upload_bytes\":" << t.sample_id_upload_bytes
    << ",\"four_opt_node_cache_hits\":" << t.node_cache_hits
    << ",\"four_opt_partition_ms\":" << t.node_partition_ms
#ifdef PP_RANGER_SERIAL_NODE_CACHE
    << ",\"four_opt_pipeline_ms\":" << four_opt_pipeline_ns.load() / 1e6
#endif
    << ",\"gpu_node_uploads\":" << gpu_node_uploads.load()
    << ",\"gpu_node_cache_hits\":" << gpu_node_cache_hits.load()
    << ",\"total_ms\":" << total_ms << ",\"grow_ms\":" << grow_ms
    << ",\"cuda_threshold\":" << cuda_threshold
    << ",\"ranger_split_calls\":" << native_calls.load()
    << ",\"cuda_split_calls\":" << cuda_calls.load()
    << ",\"ranger_max_node_samples\":" << native_max.load()
    << ",\"cuda_min_node_samples\":" << (cuda_calls.load() ? cuda_min.load() : 0)
    << ",\"trees_completed\":" << completed_trees.load()
    << ",\"workers_used\":" << worker_threads.size()
    << ",\"gpu_queue_wait_ms\":" << t.queue_wait_ms
    << ",\"split_calls\":" << t.calls << ",\"upload_ms\":" << t.upload_ms
    << ",\"rank_prepare_ms\":" << t.rank_prepare_ms
    << ",\"split_wall_ms\":" << t.split_wall_ms << ",\"transfer_ms\":" << t.transfer_ms
    << ",\"count_ms\":" << t.count_ms << ",\"sort_gather_ms\":" << t.sort_ms
    << ",\"scan_ms\":" << t.scan_ms << ",\"score_ms\":" << t.score_ms
    << ",\"reduce_result_ms\":" << t.reduce_ms << "}" << std::endl;
}
}
