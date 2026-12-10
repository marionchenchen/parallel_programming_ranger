// Known-answer and CPU/GPU differential tests for the packed search.
#include "DataDouble.h"
#include "SplitBackend.h"

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using namespace ranger;
using namespace ranger::node_level;

namespace {

class TestData : public DataDouble {
public:
  TestData(const std::vector<double>& values, std::size_t columns) {
    num_cols_no_snp = num_cols = columns;
    num_rows = values.size() / columns;
    reserveMemory(0);
    bool error = false;
    for (std::size_t col = 0; col < columns; ++col) {
      for (std::size_t row = 0; row < num_rows; ++row) {
        set_x(col, row, values[col * num_rows + row], error);
      }
    }
  }
};

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void compare(const std::vector<Split>& actual, const std::vector<Split>& expected) {
  require(actual.size() == expected.size(), "Result count differs");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const auto a = actual[i];
    const auto b = expected[i];
    require(a.score == b.score &&
        (a.score < 0 || (a.rank == b.rank && a.position == b.position && a.threshold == b.threshold)),
        "CPU/GPU split mismatch");
  }
}

void appendRows(Batch& batch, std::size_t id, const Data& data, const std::vector<unsigned>& labels,
    const std::vector<std::size_t>& samples, const std::vector<std::size_t>& features, std::size_t min_bucket = 1) {
  appendNode(batch, id, data, labels, samples, 0, samples.size(), features, min_bucket);
}

} // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--gpu")) {
      throw std::invalid_argument("Usage: ranger-split-test [--gpu]");
    }

    TestData data({0, 0, 1, 1, 2, 3}, 1);
    const std::vector<unsigned> labels{0, 1, 1, 0, 1, 0};
    Batch small;
    small.classes = 2;
    appendRows(small, 0, data, labels, {0, 1, 1, 2}, {0, 0});
    appendRows(small, 1, data, labels, {0, 1}, {0});
    appendRows(small, 2, data, labels, {0, 2}, {0}, 2);
    appendRows(small, 3, data, labels, {0, 2, 4, 5}, {0});
    appendRows(small, 4, data, labels, {}, {});
    auto cpu = makeCpuBackend();
    Timing timing;
    auto result = cpu->search(small, timing);
    require(small.nodes[0].samples == 4 && small.class_counts[1] == 3, "Bootstrap duplicate lost");
    require(result[0].rank == 0 && result[0].position == 2 && result[0].threshold == 0.5 &&
        result[0].score == 1 + 5.0 / 3, "Duplicate values or feature tie");
    require(result[1].score < 0 && result[2].score < 0 && result[4].score < 0, "Illegal split accepted");
    require(result[3].position == 0 && result[3].threshold == 0.5, "Position tie");

    auto boundary_values = std::vector<double>{1.0, std::nextafter(1.0, 0.0)};
    TestData boundary_data(boundary_values, 1);
    Batch midpoint;
    midpoint.classes = 2;
    appendRows(midpoint, 0, boundary_data, {0, 1}, {0, 1}, {0});
    require(cpu->search(midpoint, timing)[0].threshold == boundary_values[1], "Rounded midpoint");

    // Both low-cardinality features go through the index path. A repeated
    // sample and a missing node-local value exercise the global count layout.
    TestData low({0, 1, 2, 0, 2, 1, 1, 0}, 2);
    low.sort();
    std::vector<std::size_t> bootstrap(128);
    for (std::size_t i = 0; i < bootstrap.size(); ++i) bootstrap[i] = i % 3;
    Batch sorted, indexed;
    sorted.classes = indexed.classes = 2;
    appendRows(sorted, 0, low, {0, 1, 1, 0}, bootstrap, {1, 0});
    PrepareTiming prep;
    appendNode(indexed, 0, low, {0, 1, 1, 0}, bootstrap, 0, bootstrap.size(), {1, 0}, 1, true, &prep);
    require(prep.indexed_features == 2 && prep.sorted_features == 0, "Indexed path was not exercised");
    require(indexed.values == sorted.values && indexed.labels == sorted.labels &&
        indexed.class_counts == sorted.class_counts, "Index preparation changed packed occurrences");
    compare(cpu->search(indexed, timing), cpu->search(sorted, timing));
    Batch compressed;
    compressed.classes = 2;
    appendNode(compressed, 0, low, {0, 1, 1, 0}, bootstrap, 0, bootstrap.size(), {1, 0}, 1, true, nullptr, true);
    appendNode(compressed, 1, low, {0, 1, 1, 0}, bootstrap, 0, 4, {0}, 2, true, nullptr, true);
    appendNode(sorted, 1, low, {0, 1, 1, 0}, bootstrap, 0, 4, {0}, 2);
    require(compressed.values.size() == 4 && compressed.histogram_counts.size() == 10,
        "Compressed values or fallback layout is wrong");
    compare(cpu->search(compressed, timing), cpu->search(sorted, timing));

    std::mt19937 rng(42);
    constexpr std::size_t rows = 700;
    std::vector<double> random_features(rows * 3);
    std::vector<unsigned> random_labels(rows);
    for (auto& v : random_features) v = static_cast<int>(rng() % 31) - 15;
    for (auto& y : random_labels) y = rng() % 7;
    TestData random(random_features, 3);
    Batch large;
    large.classes = 7;
    for (auto size : {31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513}) {
      std::vector<std::size_t> sample(size);
      for (auto& row : sample) row = rng() % rows;
      appendRows(large, large.nodes.size(), random, random_labels, sample, {2, 0, 1}, 3);
    }
    if (argc == 2) {
      const Batch empty;
      for (int threads : {32, 64, 128, 256}) {
        auto gpu = makeCudaBackend(std::cout, threads);
        const Batch* cases[] = {&empty, &small, &large, &midpoint, &compressed, &large};
        for (const auto* batch : cases) {
          compare(gpu->search(*batch, timing), cpu->search(*batch, timing));
        }
        gpu->release();
        std::cout << "PASS CUDA block size " << threads << '\n';
      }
    }
    std::cout << "PASS packed split tests\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
