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
struct Timings {
  std::size_t calls = 0;
  double upload_ms = 0, split_wall_ms = 0;
  double rank_prepare_ms = 0; // host exact rank/dictionary construction, before upload
  double transfer_ms = 0, count_ms = 0, sort_ms = 0, scan_ms = 0;
  double score_ms = 0, reduce_ms = 0;
  double queue_wait_ms = 0;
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
  // Diagnostic: launches the same counting kernel used during split search.
  std::vector<Index> class_counts(const Node&);
  // Return a synchronized snapshot, safe while other threads perform splits.
  Timings timings() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace pp
