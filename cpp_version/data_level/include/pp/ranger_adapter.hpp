#pragma once
#include "pp/split.hpp"
#include <chrono>
#include <vector>
namespace ranger {class Data;}
namespace pp {
// Release resident GPU buffers before CUDA runtime shutdown, including when
// training throws. A process-global splitter must not own live CUDA allocations
// during static-object destruction.
struct RangerSession {
  RangerSession();
  ~RangerSession();
  RangerSession(const RangerSession&) = delete;
  RangerSession& operator=(const RangerSession&) = delete;
};
bool custom_backend();
// Route eligible split searches by bootstrap node size (including repeats).
bool use_custom_split(std::size_t node_samples);
bool depth_first();
void preflight();
void begin_tree(std::size_t index, std::size_t total);
void end_tree();
void initialize_ranger(const ranger::Data&, const std::vector<unsigned int>&, std::size_t classes);
Split ranger_split(const std::vector<std::size_t>& samples, std::size_t begin, std::size_t end,
                   const std::vector<std::size_t>& features, unsigned int min_leaf);
void print_metrics(double total_ms);
struct NativeSplitTimer {
  explicit NativeSplitTimer(std::size_t node_samples);
  ~NativeSplitTimer();
  NativeSplitTimer(const NativeSplitTimer&) = delete;
  NativeSplitTimer& operator=(const NativeSplitTimer&) = delete;
private:
  std::size_t samples = 0;
  std::chrono::steady_clock::time_point start;
};
struct GrowTimer {
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  GrowTimer();
  ~GrowTimer();
};
}
