#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pp {
using Index = std::uint32_t;
struct Dataset {
  std::size_t rows = 0, cols = 0;
  Index classes = 0;
  std::vector<double> x; // column-major, finite ordered numeric features only
  std::vector<Index> y;  // dense class IDs [0, classes)
  void validate() const;
};
struct Node {
  // Repeated sample IDs represent bootstrap multiplicity and must not be deduplicated.
  std::vector<Index> samples;
  std::vector<Index> features; // order defines tie breaking, just as in ranger
  Index min_leaf = 1;
  void validate(const Dataset&) const;
};
struct Split {
  bool valid = false;
  Index feature = 0;
  double threshold = 0, score = -1;
  Index left_size = 0;
};
struct DeviceSplit {
  Split split;
  double left_impurity = 0, right_impurity = 0;
};
struct Timings {
  std::size_t calls = 0;
  double upload_ms = 0, split_wall_ms = 0;
  double rank_prepare_ms = 0; // host exact rank/dictionary construction, before upload
  double transfer_ms = 0, count_ms = 0, sort_ms = 0, scan_ms = 0;
  double score_ms = 0, reduce_ms = 0;
  double queue_wait_ms = 0;
  std::size_t sample_id_uploads = 0, sample_id_upload_bytes = 0, node_cache_hits = 0;
  double node_partition_ms = 0;
};
// Maximizes sum_c(R_c^2)/n_right + sum_c(L_c^2)/n_left.
// This is ranger's unweighted Gini split score (not the impurity decrease itself).
Split cpu_split(const Dataset&, const Node&);
std::vector<Index> cpu_class_counts(const Dataset&, const Node&);
bool cuda_available(std::string& reason);
class CudaSplitter {
 public:
  explicit CudaSplitter(const Dataset&, bool profile = false);
  ~CudaSplitter();
  CudaSplitter(const CudaSplitter&) = delete;
  CudaSplitter& operator=(const CudaSplitter&) = delete;
  // Concurrent callers share the resident dataset and serialize scratch use.
  Split split(const Node&);
#ifdef PP_RANGER_FOUR_OPT_NODE_CACHE
  // A worker's device ranges are valid only for the current ranger tree.
  static void clear_ranger_node_ranges();
  Split split_ranger_cached(const std::vector<std::size_t>& samples, std::size_t begin,
                            std::size_t end, const std::vector<Index>& features,
                            Index min_leaf, std::size_t threshold);
#endif
  // The caller owns the buffers on the current CUDA context. Host features
  // mirror the GPU candidate list for rank dictionary and sort-width lookup.
  // Available in the four-optimization CudaTree bridge build.
  DeviceSplit split_device(const void* samples, bool wide_ids, Index n,
                           const std::uint16_t* features_device, const std::vector<Index>& features);
  // Diagnostic: launches the same counting kernel used during split search.
  std::vector<Index> class_counts(const Node&);
  // Return a synchronized snapshot, safe while other threads perform splits.
  Timings timings() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace pp
