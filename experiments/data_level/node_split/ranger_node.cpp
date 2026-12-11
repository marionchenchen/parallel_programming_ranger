#include "pp/ranger_node.hpp"
#include "DataDouble.h"
#include "TreeClassification.h"
#include <chrono>
#include <numeric>
#include <stdexcept>

namespace pp {
namespace {
class NativeData : public ranger::DataDouble {
 public:
  explicit NativeData(const Dataset& d) {
    num_rows = d.rows; num_cols = num_cols_no_snp = d.cols;
    is_ordered_variable.assign(num_cols, true);
    reserveMemory(1);
    bool error = false;
    for (std::size_t s = 0; s < d.rows; ++s) {
      set_y(0, s, d.y[s], error);
      for (std::size_t f = 0; f < d.cols; ++f) set_x(f, s, d.x[f * d.rows + s], error);
    }
    sort();
  }
};
}
struct RangerNodeBenchmark::Impl {
  const Dataset& source;
  NativeData data;
  std::vector<double> classes, weights, split_weights, case_weights, fraction{1}, regularization;
  std::vector<unsigned int> labels, min_node{1}, min_bucket{1};
  std::vector<std::vector<std::size_t>> per_class;
  std::vector<std::size_t> deterministic, manual, features;
  std::vector<bool> used;
  ranger::TreeClassification tree;
  bool valid = false;
  double preparation = 0;
  explicit Impl(const Dataset& d) : source(d), data(d), classes(d.classes), weights(d.classes, 1),
      labels(d.y.begin(), d.y.end()), tree(&classes, &labels, &per_class, &weights) {
    std::iota(classes.begin(), classes.end(), 0);
    tree.init(&data, 0, d.rows, 42, &deterministic, &split_weights, ranger::IMP_NONE,
              &min_node, &min_bucket, false, false, ranger::DEFAULT_SPLITRULE,
              &case_weights, &manual, false, &fraction, ranger::DEFAULT_ALPHA,
              ranger::DEFAULT_MINPROP, ranger::DEFAULT_POISSON_TAU, false,
              ranger::DEFAULT_NUM_RANDOM_SPLITS, 0, &regularization, false, &used, true);
    tree.allocateMemory();
  }
};
RangerNodeBenchmark::RangerNodeBenchmark(const Dataset& d) {
  d.validate();
  auto start = std::chrono::steady_clock::now();
  impl_ = std::make_unique<Impl>(d);
  impl_->preparation = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
RangerNodeBenchmark::~RangerNodeBenchmark() = default;
void RangerNodeBenchmark::prepare(const Node& node) {
  auto& p = *impl_;
  node.validate(p.source);
  if (node.min_leaf != 1) throw std::invalid_argument("ranger benchmark supports min_leaf=1");
  p.tree.sampleIDs.assign(node.samples.begin(), node.samples.end());
  p.features.assign(node.features.begin(), node.features.end());
  p.tree.start_pos[0] = 0;
  p.tree.end_pos[0] = node.samples.size();
  p.valid = false;
}
void RangerNodeBenchmark::search() {
  auto& p = *impl_;
  p.valid = !p.tree.findBestSplit(0, p.features);
}
Split RangerNodeBenchmark::result() const {
  const auto& p = *impl_;
  if (!p.valid) return {};
  Split result{true, static_cast<Index>(p.tree.split_varIDs[0]), p.tree.split_values[0], p.tree.split_stats[0], 0};
  for (auto sample : p.tree.sampleIDs)
    if (p.data.get_x(sample, result.feature) <= result.threshold) ++result.left_size;
  return result;
}
double RangerNodeBenchmark::preparation_ms() const {return impl_->preparation;}
}
