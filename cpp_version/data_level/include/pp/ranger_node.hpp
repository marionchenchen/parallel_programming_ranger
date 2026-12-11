#pragma once
#include "pp/split.hpp"

namespace pp {
// Calls the original ranger search, with normal global value-index preprocessing.
// prepare() and result() are deliberately outside the measured search interval.
class RangerNodeBenchmark {
 public:
  explicit RangerNodeBenchmark(const Dataset&);
  ~RangerNodeBenchmark();
  void prepare(const Node&);
  void search();
  Split result() const;
  double preparation_ms() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
