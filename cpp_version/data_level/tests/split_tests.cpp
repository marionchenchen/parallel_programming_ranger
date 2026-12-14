#include "pp/split.hpp"
#ifdef PP_TEST_GPU_PREPARE
#include "pp/gpu_prepared_split.hpp"
using TestedCudaSplitter = pp::GpuPreparedSplitter;
#else
using TestedCudaSplitter = pp::CudaSplitter;
#endif
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace {
void require(bool ok, const std::string& msg) {if (!ok) throw std::runtime_error(msg);}
// Independent exhaustive oracle: enumerate unique thresholds, then recount BOTH
// children from the original unsorted samples. Does not use sorted prefix counts.
pp::Split brute(const pp::Dataset& d, const pp::Node& node) {
  pp::Split best;
  for (auto f : node.features) {
    std::vector<double> values;
    for (auto s : node.samples) values.push_back(d.x[f * d.rows + s]);
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    for (std::size_t i = 0; i + 1 < values.size(); ++i) {
      double t = (values[i] + values[i + 1]) / 2;
      if (!std::isfinite(t) || t == values[i + 1]) t = values[i];
      std::vector<pp::Index> left(d.classes), right(d.classes);
      pp::Index nl = 0, nr = 0;
      for (auto s : node.samples) {
        if (d.x[f * d.rows + s] <= t) {++left[d.y[s]]; ++nl;}
        else {++right[d.y[s]]; ++nr;}
      }
      if (nl < node.min_leaf || nr < node.min_leaf) continue;
      double sl = 0, sr = 0;
      for (pp::Index c = 0; c < d.classes; ++c) {
        sl += double(left[c]) * left[c]; sr += double(right[c]) * right[c];
      }
      double score = sr / nr + sl / nl;
      if (score > best.score) best = {true, f, t, score, nl};
    }
  }
  return best;
}
void equal(const pp::Split& a, const pp::Split& b, const std::string& name) {
  require(a.valid == b.valid, name + ": validity mismatch");
  if (!a.valid) return;
  require(a.feature == b.feature && a.threshold == b.threshold && a.left_size == b.left_size,
          name + ": split/partition mismatch");
  require(std::abs(a.score - b.score) <= 1e-12 * std::max(1.0, std::abs(a.score)), name + ": score mismatch");
}
int cases = 0;
bool use_cuda = false;
void verify(const pp::Dataset& d, const pp::Node& node) {
  d.validate(); node.validate(d);
  auto expected = brute(d, node);
  equal(expected, pp::cpu_split(d, node), "CPU case " + std::to_string(cases));
  if (use_cuda) {
    TestedCudaSplitter gpu(d);
    require(gpu.class_counts(node) == pp::cpu_class_counts(d, node), "CUDA class counts");
    equal(expected, gpu.split(node), "CUDA case " + std::to_string(cases));
    // Repeat with different scratch sizes and features on the SAME resident data.
    auto small = node;
    small.samples.resize(small.samples.size() / 2);
    if (!small.features.empty()) small.features.resize((small.features.size() + 1) / 2);
    require(gpu.class_counts(small) == pp::cpu_class_counts(d, small), "CUDA reused class histogram");
    equal(brute(d, small), gpu.split(small), "CUDA reused smaller scratch");
    equal(expected, gpu.split(node), "CUDA reused larger scratch");
  }
  ++cases;
}
}
int main(int argc, char** argv) {
  try {
    use_cuda = argc == 2 && std::string(argv[1]) == "--cuda";
    if (use_cuda) {
      std::string reason;
      if (!pp::cuda_available(reason)) {std::cout << "SKIP CUDA: " << reason << '\n'; return 77;}
    }
    pp::Dataset d{4, 2, 2, {0, 1, 2, 3, 0, 1, 2, 3}, {0, 0, 1, 1}};
    pp::Node node{{0, 1, 2, 3}, {1, 0}, 1};
    auto known = pp::cpu_split(d, node);
    require(known.valid && known.feature == 1 && known.threshold == 1.5 && known.score == 4 && known.left_size == 2,
            "known exact split and feature tie order");
    verify(d, node);
    node.min_leaf = 3; verify(d, node); // no legal split
    node.samples.clear(); verify(d, node);
    node.samples = {0}; node.min_leaf = 1; verify(d, node);
    node.samples = {0, 0, 1, 2, 3, 3}; verify(d, node); // bootstrap multiplicity
    node.features.clear(); verify(d, node);
    d.x.assign(8, 7); node.features = {0, 1}; verify(d, node); // constant features
    d.x = {1, std::nextafter(1.0, 2.0), 2, 3, -4, -3, -2, -1}; verify(d, node);
    d.x = {-0.0, 0.0, std::numeric_limits<double>::denorm_min(), 1,
           -1, -std::numeric_limits<double>::denorm_min(), -0.0, 0.0}; verify(d, node);
    d.x = {1e308, 1.1e308, 1.2e308, 1.3e308, -1e308, -1.1e308, -1.2e308, -1.3e308}; verify(d, node);
    std::mt19937 rng(2026);
    for (int trial = 0; trial < 400; ++trial) {
      std::size_t n = 2 + rng() % 80, f = 1 + rng() % 9;
      pp::Dataset r{n, f, static_cast<pp::Index>(1 + rng() % 8), {}, {}};
      for (std::size_t i = 0; i < n * f; ++i) r.x.push_back(int(rng() % 17) - 8);
      for (std::size_t i = 0; i < n; ++i) r.y.push_back(rng() % r.classes);
      pp::Node q; q.min_leaf = 1 + rng() % 12;
      for (std::size_t i = 0; i < n + rng() % n; ++i) q.samples.push_back(rng() % n);
      for (pp::Index j = 0; j < f; ++j) q.features.push_back(j);
      std::shuffle(q.features.begin(), q.features.end(), rng);
      if (trial % 11 == 0) for (auto& c : r.y) c = 0; // pure nodes/absent classes
      verify(r, q);
    }
    // Cross CUDA block boundaries; distinct thresholds to make large cases cheap.
    for (std::size_t n : {255, 256, 257, 511, 512, 513, 4097}) {
      pp::Dataset r{n, 3, 7, {}, {}};
      for (std::size_t i = 0; i < n * 3; ++i) r.x.push_back(rng() % 31);
      for (std::size_t i = 0; i < n; ++i) r.y.push_back(rng() % 7);
      pp::Node q; q.features = {2, 0, 1};
      for (pp::Index i = 0; i < n; ++i) q.samples.push_back(i);
      verify(r, q);
    }
    // The best split lies exactly between blocks. Entire equal-value runs must
    // contribute counts even though their interior positions cannot be split.
    // More than 256 classes also checks that shared storage is independent of C.
    for (pp::Index classes : {1U, 33U, 257U}) {
      pp::Dataset r{513, 2, classes, {}, {}};
      for (std::size_t f = 0; f < r.cols; ++f)
        for (std::size_t i = 0; i < r.rows; ++i) r.x.push_back(i < 256 ? -1.0 : 1.0);
      for (std::size_t i = 0; i < r.rows; ++i)
        r.y.push_back(classes == 1 ? 0 : (i < 256 ? 0 : classes - 1));
      pp::Node q; q.features = {1, 0};
      for (pp::Index i = 0; i < r.rows; ++i) q.samples.push_back(i);
      verify(r, q);
      q.samples.push_back(256); // bootstrap multiplicity in a partial final block
      q.min_leaf = 256;
      verify(r, q);
    }
    // Rank bit-width boundaries, different dictionaries per feature, and nodes
    // that skip most global ranks. Thresholds must use observed endpoints.
    for (std::size_t unique : {1, 2, 3, 256, 257, 512, 513, 1025}) {
      pp::Dataset r{unique, 2, 3, {}, {}};
      for (std::size_t i = 0; i < unique; ++i) r.x.push_back(double(i) * 1.25 - 1000);
      for (std::size_t i = 0; i < unique; ++i) r.x.push_back(double(i % 3) + 0.125);
      for (std::size_t i = 0; i < unique; ++i) r.y.push_back(i % 3);
      pp::Node q{{0, pp::Index(unique / 2), pp::Index(unique - 1), 0,
                  pp::Index(unique - 1)}, {1, 0}, 1};
      verify(r, q);
    }
    // Exercise the dense/shared-hash dispatch boundary and worst-case probing:
    // labels separated by 512 initially map to the same hash slot. Include a
    // full block of distinct keys, a partial block, and bootstrap repetitions.
    for (pp::Index classes : {512U, 513U, 131073U}) {
      pp::Dataset r{257, 1, classes, {}, {}};
      for (std::size_t i = 0; i < r.rows; ++i) {
        r.x.push_back(i < 128 ? -1.0 : 1.0);
        r.y.push_back(classes > 513 ? pp::Index(i * 512) : pp::Index(i % classes));
      }
      pp::Node q; q.features = {0};
      for (pp::Index i = 0; i < r.rows; ++i) q.samples.push_back(i);
      q.samples.push_back(256); q.samples.push_back(0);
      if (classes <= 513) {
        verify(r, q);
      } else if (use_cuda) {
        // Isolate histogram collision handling; a 131k-class split would spend
        // most of this test on unrelated per-class Gini scans.
        TestedCudaSplitter gpu(r);
        require(gpu.class_counts(q) == pp::cpu_class_counts(r, q), "CUDA hash collisions");
        auto small = q;
        small.samples = {256, 256, 0};
        require(gpu.class_counts(small) == pp::cpu_class_counts(r, small), "CUDA hash reset");
        require(gpu.class_counts(q) == pp::cpu_class_counts(r, q), "CUDA hash reuse");
        ++cases;
      }
    }
    bool rejected = false;
    try {d.x[0] = NAN; d.validate();} catch (const std::invalid_argument&) {rejected = true;}
    require(rejected, "NaN rejection");
    d.x[0] = 0;
    rejected = false;
    try {pp::cpu_split(d, {{99}, {0}, 1});} catch (const std::invalid_argument&) {rejected = true;}
    require(rejected, "sample bounds rejection");
    std::cout << "PASS " << cases << " split cases against exhaustive oracle ("
              << (use_cuda ? "CPU + CUDA" : "CPU only") << ")\n";
  } catch (const std::exception& e) {std::cerr << "FAIL: " << e.what() << '\n'; return 1;}
}
