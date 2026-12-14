// Reproduce split_benchmark.cpp's std::mt19937/shuffle sequence without CUDA.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
int main(int argc, char** argv) {
  if (argc != 7) throw std::invalid_argument("rows cols mtry seed samples.bin features.bin");
  auto rows = std::stoul(argv[1]), cols = std::stoul(argv[2]), mtry = std::stoul(argv[3]);
  if (!rows || rows > UINT32_MAX || !cols || cols > UINT32_MAX || !mtry || mtry > cols)
    throw std::invalid_argument("invalid selection dimensions");
  std::mt19937 rng(std::stoul(argv[4]));
  std::vector<std::uint32_t> samples(rows), features(cols);
  std::iota(samples.begin(), samples.end(), 0); std::shuffle(samples.begin(), samples.end(), rng);
  std::iota(features.begin(), features.end(), 0); std::shuffle(features.begin(), features.end(), rng);
  std::ofstream a(argv[5], std::ios::binary), b(argv[6], std::ios::binary);
  a.write(reinterpret_cast<const char*>(samples.data()), samples.size() * sizeof(samples[0]));
  b.write(reinterpret_cast<const char*>(features.data()), mtry * sizeof(features[0]));
  if (!a || !b) throw std::runtime_error("could not export node selection");
}
