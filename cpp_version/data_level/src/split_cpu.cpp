#include "pp/split.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace pp {
void Dataset::validate() const {
  if (!rows || !cols || !classes || rows > std::numeric_limits<Index>::max() ||
      cols > std::numeric_limits<Index>::max() || cols > x.max_size() / rows ||
      x.size() != rows * cols || y.size() != rows)
    throw std::invalid_argument("invalid dataset dimensions (32-bit sample IDs)");
  for (double v : x) if (!std::isfinite(v))
    throw std::invalid_argument("only finite ordered features are supported");
  for (Index c : y) if (c >= classes) throw std::invalid_argument("invalid class ID");
}
void Node::validate(const Dataset& d) const {
  if (!min_leaf || samples.size() > std::numeric_limits<Index>::max())
    throw std::invalid_argument("invalid node size/min_leaf");
  for (Index s : samples) if (s >= d.rows) throw std::invalid_argument("invalid sample ID");
  for (Index f : features) if (f >= d.cols) throw std::invalid_argument("invalid feature ID");
}
std::vector<Index> cpu_class_counts(const Dataset& d, const Node& node) {
  node.validate(d);
  std::vector<Index> counts(d.classes);
  for (Index s : node.samples) ++counts[d.y[s]];
  return counts;
}
Split cpu_split(const Dataset& d, const Node& node) {
  node.validate(d);
  Split best;
  const std::size_t n = node.samples.size();
  if (n < 2ULL * node.min_leaf) return best;
  const auto total = cpu_class_counts(d, node);
  std::vector<std::pair<double, Index>> ordered(n);
  for (Index f : node.features) {
    for (std::size_t i = 0; i < n; ++i)
      ordered[i] = {d.x[f * d.rows + node.samples[i]], d.y[node.samples[i]]};
    std::stable_sort(ordered.begin(), ordered.end(), [](auto a, auto b) {return a.first < b.first;});
    std::vector<Index> left(d.classes);
    for (std::size_t i = 0; i + 1 < n; ++i) {
      ++left[ordered[i].second];
      std::size_t nl = i + 1, nr = n - nl;
      if (ordered[i].first == ordered[i + 1].first || nl < node.min_leaf || nr < node.min_leaf) continue;
      double sl = 0, sr = 0;
      for (Index c = 0; c < d.classes; ++c) {
        double l = left[c], r = total[c] - left[c];
        sl += l * l;
        sr += r * r;
      }
      double score = sr / double(nr) + sl / double(nl);
      if (score > best.score) {
        double lo = ordered[i].first, hi = ordered[i + 1].first;
        double mid = (lo + hi) / 2;
        // Preserve the <= partition when midpoint rounds upward or overflows.
        if (!std::isfinite(mid) || mid == hi) mid = lo;
        best = {true, f, mid, score, static_cast<Index>(nl)};
      }
    }
  }
  return best;
}
} // namespace pp
