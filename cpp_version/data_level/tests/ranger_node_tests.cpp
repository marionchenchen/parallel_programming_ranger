#include "pp/ranger_node.hpp"
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

void require(bool ok, const char* message) {if (!ok) throw std::runtime_error(message);}
void verify(pp::RangerNodeBenchmark& ranger, const pp::Dataset& data, const pp::Node& node) {
  auto expected = pp::cpu_split(data, node);
  ranger.prepare(node); ranger.search();
  auto actual = ranger.result();
  require(actual.valid == expected.valid, "native ranger validity");
  if (actual.valid) {
    require(actual.feature == expected.feature && actual.threshold == expected.threshold &&
            actual.left_size == expected.left_size, "native ranger split/partition");
    require(std::abs(actual.score - expected.score) < 1e-9, "native ranger score");
  }
}
int main() {
  try {
    pp::Dataset data{1024, 2, 2, {}, {}};
    for (std::size_t f = 0; f < 2; ++f)
      for (std::size_t i = 0; i < data.rows; ++i) data.x.push_back(i);
    for (std::size_t i = 0; i < data.rows; ++i) data.y.push_back(i >= 512);
    pp::RangerNodeBenchmark ranger(data);
    pp::Node small{{0, 200, 500, 600, 800, 1023}, {1, 0}, 1};
    verify(ranger, data, small); // n / globally unique values selects native SmallQ.
    auto exact = ranger.result();
    require(exact.feature == 1 && exact.threshold == 550 && exact.score == 6 && exact.left_size == 3,
            "known exact split and feature tie order");
    pp::Node large; large.features = {1, 0}; large.samples.resize(data.rows);
    std::iota(large.samples.begin(), large.samples.end(), 0);
    verify(ranger, data, large); // Native LargeQ, reusing allocated counters.
    verify(ranger, data, small); // Restore smaller node after a large search.
    verify(ranger, data, {{0, 0, 500, 600, 1023, 1023}, {1, 0}, 1});
    verify(ranger, data, {{0, 1, 2}, {0}, 1}); // Pure node: search-only semantics.
    verify(ranger, data, {{0}, {0}, 1});
    verify(ranger, data, {{}, {0}, 1});
    verify(ranger, data, {{0, 1023}, {}, 1});
    bool rejected = false;
    try {ranger.prepare({{1024}, {0}, 1});} catch (const std::invalid_argument&) {rejected = true;}
    require(rejected, "invalid node must be rejected before timing");
    data.x.assign(data.rows * data.cols, 7);
    pp::RangerNodeBenchmark constant(data);
    verify(constant, data, large);
    std::cout << "PASS native ranger SmallQ/LargeQ, ties, duplicates, empty/constant nodes, scratch reuse\n";
  } catch (const std::exception& error) {std::cerr << error.what() << '\n'; return 1;}
}
