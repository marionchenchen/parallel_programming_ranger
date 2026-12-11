#include "pp/split.hpp"
#include "pp/ranger_node.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using Clock = std::chrono::steady_clock;
std::size_t number(const std::string& s) {
  std::size_t end = 0;
  if (s.empty() || s[0] == '-') throw std::invalid_argument("expected a positive integer");
  auto n = std::stoull(s, &end);
  if (end != s.size() || !n || n > UINT32_MAX) throw std::invalid_argument("invalid positive integer: " + s);
  return n;
}
std::vector<std::string> fields(const std::string& line) {
  std::vector<std::string> result;
  std::istringstream stream(line);
  for (std::string s; std::getline(stream, s, ',');) result.push_back(s);
  return result;
}
pp::Dataset load(const std::string& filename) {
  std::ifstream file(filename);
  if (!file) throw std::runtime_error("cannot open dataset: " + filename);
  std::string line;
  std::getline(file, line);
  if (line.find('\r') != std::string::npos) throw std::runtime_error("CSV header must use LF");
  auto header = fields(line);
  if (header.size() < 2 || std::count(header.begin(), header.end(), "label") != 1)
    throw std::runtime_error("CSV requires exactly one label column and numeric features");
  auto label = std::find(header.begin(), header.end(), "label") - header.begin();
  pp::Dataset d;
  d.cols = header.size() - 1;
  std::vector<std::vector<double>> columns(d.cols);
  std::map<double, pp::Index> labels;
  while (std::getline(file, line)) {
    auto row = fields(line);
    if (row.size() != header.size()) throw std::runtime_error("wrong CSV width");
    std::size_t f = 0;
    for (std::size_t c = 0; c < row.size(); ++c) {
      std::size_t end;
      double v = std::stod(row[c], &end);
      if (end != row[c].size() || !std::isfinite(v)) throw std::runtime_error("nonfinite or invalid CSV value");
      if (c == static_cast<std::size_t>(label)) {
        auto inserted = labels.emplace(v, static_cast<pp::Index>(labels.size()));
        d.y.push_back(inserted.first->second);
      } else columns[f++].push_back(v);
    }
  }
  d.rows = d.y.size(); d.classes = labels.size();
  for (auto& column : columns) d.x.insert(d.x.end(), column.begin(), column.end());
  d.validate();
  return d;
}
double timed(const std::function<pp::Split()>& run, pp::Split& result) {
  auto start = Clock::now(); result = run();
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void equal(const pp::Split& a, const pp::Split& b, std::size_t n) {
  if (a.valid != b.valid || (a.valid && (a.feature != b.feature || a.threshold != b.threshold ||
      !std::isfinite(a.threshold) || !std::isfinite(b.threshold) ||
      !std::isfinite(a.score) || !std::isfinite(b.score) ||
      a.left_size == 0 || a.left_size >= n || a.left_size != b.left_size ||
      std::abs(a.score - b.score) > 1e-10 * std::max(1.0, std::abs(a.score))))) {
    std::ostringstream message;
    message << std::setprecision(17) << "single-node split mismatch n=" << n
            << ": ranger(valid=" << a.valid << ", feature=" << a.feature << ", threshold=" << a.threshold
            << ", score=" << a.score << ", left=" << a.left_size << ")"
            << " CUDA(valid=" << b.valid << ", feature=" << b.feature << ", threshold=" << b.threshold
            << ", score=" << b.score << ", left=" << b.left_size << ")";
    throw std::runtime_error(message.str());
  }
}
double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  auto n = values.size();
  return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
}
}
int main(int argc, char** argv) {
  try {
    bool use_cuda = false;
    std::string data_file, raw_file, summary_file, split_file;
    std::vector<std::size_t> sizes{128, 512, 1000, 2000, 3000, 4000, 5000, 10000, 30000, 100000};
    std::size_t repeats = 11, warmup = 2, mtry = 8, cols = 8, classes = 7, seed = 42;
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      auto value = [&]() {if (++i >= argc) throw std::invalid_argument("missing value for " + key); return std::string(argv[i]);};
      if (key == "--cuda") use_cuda = true;
      else if (key == "--data") data_file = value();
      else if (key == "--raw-output") raw_file = value();
      else if (key == "--output") summary_file = value();
      else if (key == "--split-output") split_file = value();
      else if (key == "--repeats") repeats = number(value());
      else if (key == "--warmup") warmup = number(value());
      else if (key == "--mtry") mtry = number(value());
      else if (key == "--features") cols = number(value());
      else if (key == "--classes") classes = number(value());
      else if (key == "--seed") seed = number(value());
      else if (key == "--sizes") {
        sizes.clear();
        while (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) sizes.push_back(number(argv[++i]));
        if (sizes.empty()) throw std::invalid_argument("--sizes requires values");
      } else throw std::invalid_argument("unknown option: " + key);
    }
    if (*std::min_element(sizes.begin(), sizes.end()) < 2) throw std::invalid_argument("node sizes must be >= 2");
    if (!split_file.empty() && !use_cuda) throw std::invalid_argument("--split-output requires --cuda");
    std::mt19937 rng(seed);
    pp::Dataset d;
    if (!data_file.empty()) d = load(data_file);
    else {
      d.rows = *std::max_element(sizes.begin(), sizes.end()); d.cols = cols; d.classes = classes;
      for (std::size_t i = 0; i < d.rows * d.cols; ++i) d.x.push_back(rng() % 10000);
      for (std::size_t i = 0; i < d.rows; ++i) d.y.push_back(rng() % d.classes);
      d.validate();
    }
    if (mtry > d.cols || *std::max_element(sizes.begin(), sizes.end()) > d.rows)
      throw std::invalid_argument("mtry or node size exceeds dataset dimensions");
    pp::RangerNodeBenchmark ranger(d);
    std::unique_ptr<pp::CudaSplitter> gpu;
    if (use_cuda) {
      std::string reason;
      if (!pp::cuda_available(reason)) throw std::runtime_error("CUDA required: " + reason);
      gpu = std::make_unique<pp::CudaSplitter>(d);
    }
    pp::Node node;
    std::vector<pp::Index> samples(d.rows), features(d.cols);
    std::iota(samples.begin(), samples.end(), 0); std::shuffle(samples.begin(), samples.end(), rng);
    std::iota(features.begin(), features.end(), 0); std::shuffle(features.begin(), features.end(), rng);
    node.features.assign(features.begin(), features.begin() + mtry);
    std::cerr << "CPU baseline: ranger native findBestSplit (1 thread, normal SmallQ/LargeQ); dataset rows=" << d.rows << ", features=" << d.cols
              << ", classes=" << d.classes << ", candidate feature IDs=";
    for (auto f : node.features) std::cerr << f << ' ';
    std::cerr << '\n';
    std::ofstream raw;
    if (!raw_file.empty()) {
      raw.open(raw_file);
      if (!raw) throw std::runtime_error("cannot create raw CSV");
      raw << "samples,repeat,ranger_ms,cuda_ms\n" << std::setprecision(12);
    }
    std::ofstream summary;
    if (!summary_file.empty()) {
      summary.open(summary_file);
      if (!summary) throw std::runtime_error("cannot create summary CSV");
    }
    std::ostream& out = summary_file.empty() ? std::cout : summary;
    std::ofstream splits;
    if (!split_file.empty()) {
      splits.open(split_file);
      if (!splits) throw std::runtime_error("cannot create split verification CSV");
      splits << "samples,status,checked_pairs,ranger_valid,cuda_valid,ranger_feature,cuda_feature,ranger_threshold,cuda_threshold,ranger_score,cuda_score,ranger_left_size,cuda_left_size,ranger_right_size,cuda_right_size\n"
             << std::setprecision(17);
    }
    out << std::setprecision(12)
              << "samples,features,classes,repeats,ranger_median_ms,cuda_median_ms,speedup,upload_ms,cpu_min_ms,cpu_max_ms,cuda_min_ms,cuda_max_ms,ranger_prepare_ms,rank_prepare_ms\n";
    for (auto n : sizes) {
      node.samples.assign(samples.begin(), samples.begin() + n);
      ranger.prepare(node);
      pp::Split a, b;
      for (std::size_t r = 0; r < warmup; ++r) {
        ranger.search(); a = ranger.result();
        if (gpu) {b = gpu->split(node); equal(a, b, n);}
      }
      std::vector<double> cpu, cuda;
      for (std::size_t r = 0; r < repeats; ++r) {
        double c = 0, g = 0;
        auto run_cpu = [&]() {
          c = timed([&]() {ranger.search(); return pp::Split{};}, a);
          a = ranger.result(); // Partition-size verification is outside the timed native search.
        };
        auto run_gpu = [&]() {if (gpu) g = timed([&]() {return gpu->split(node);}, b);};
        if (r % 2) {run_gpu(); run_cpu();} else {run_cpu(); run_gpu();}
        cpu.push_back(c);
        if (gpu) {cuda.push_back(g); equal(a, b, n);}
        if (raw) {raw << n << ',' << r << ',' << c << ','; if (gpu) raw << g; raw << '\n'; raw.flush();}
      }
      auto c = median(cpu);
      out << n << ',' << mtry << ',' << d.classes << ',' << repeats << ',' << c << ',';
      if (gpu) out << median(cuda) << ',' << c / median(cuda) << ',' << gpu->timings().upload_ms;
      else out << ",,";
      auto cm = std::minmax_element(cpu.begin(), cpu.end());
      out << ',' << *cm.first << ',' << *cm.second << ',';
      if (gpu) {auto gm = std::minmax_element(cuda.begin(), cuda.end()); out << *gm.first << ',' << *gm.second;}
      else out << ',';
      out << ',' << ranger.preparation_ms() << ',';
      if (gpu) out << gpu->timings().rank_prepare_ms;
      out << std::endl;
      if (gpu) {
        const auto previous_precision = std::cerr.precision();
        if (splits) {
          splits << n << ",passed," << warmup + repeats << ',' << a.valid << ',' << b.valid << ','
                 << a.feature << ',' << b.feature << ',' << a.threshold << ',' << b.threshold << ','
                 << a.score << ',' << b.score << ',' << a.left_size << ',' << b.left_size << ','
                 << (a.valid ? n - a.left_size : 0) << ',' << (b.valid ? n - b.left_size : 0) << std::endl;
        }
        std::cerr << "[Verify] n=" << n << " PASS ranger/CUDA split match; valid=" << a.valid;
        if (a.valid) std::cerr << std::setprecision(17) << ", feature=" << a.feature << ", threshold=" << a.threshold
                              << ", score=" << a.score << ", left=" << a.left_size << ", right=" << n - a.left_size;
        std::cerr << ", checked_pairs=" << warmup + repeats << std::endl;
        std::cerr.precision(previous_precision);
      }
      std::cerr << "Completed single node n=" << n << ": ranger=" << c << " ms";
      if (gpu) std::cerr << ", CUDA=" << median(cuda) << " ms, speedup=" << c / median(cuda);
      std::cerr << std::endl;
    }
  } catch (const std::exception& e) {std::cerr << "FAIL: " << e.what() << '\n'; return 1;}
}
