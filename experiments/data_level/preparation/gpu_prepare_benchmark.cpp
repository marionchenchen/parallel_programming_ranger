#include "pp/split.hpp"
#include "pp/ranger_node.hpp"
#include "pp/gpu_prepared_split.hpp"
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
    std::string data_file, output;
    std::vector<std::size_t> sizes;
    std::size_t seed = 42, mtry = 7, warmup = 5;
    for (int i = 1; i < argc; ++i) {
      std::string key = argv[i];
      auto value = [&]() {if (++i >= argc) throw std::invalid_argument("missing option value"); return std::string(argv[i]);};
      if (key == "--data") data_file = value();
      else if (key == "--output") output = value();
      else if (key == "--sizes") {
        while (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) sizes.push_back(number(argv[++i]));
      } else throw std::invalid_argument("unknown option: " + key);
    }
    auto d = load(data_file);
    if (sizes.empty() || *std::min_element(sizes.begin(), sizes.end()) < 2 ||
        *std::max_element(sizes.begin(), sizes.end()) > d.rows || mtry > d.cols)
      throw std::invalid_argument("invalid sizes/features");
    pp::RangerNodeBenchmark ranger(d);
    std::string reason;
    if (!pp::cuda_available(reason)) throw std::runtime_error(reason);
    auto start = Clock::now();
    pp::CudaSplitter serial(d);
    double serial_init = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    start = Clock::now();
    pp::GpuPreparedSplitter prepared(d);
    double gpu_init = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::ofstream init(output + "/initialization.csv");
    init << std::setprecision(12) << "backend,total_ms,rank_prepare_ms,upload_ms\n"
         << "all," << serial_init << ',' << serial.timings().rank_prepare_ms << ',' << serial.timings().upload_ms << '\n'
         << "gpu_prepare," << gpu_init << ',' << prepared.timings().rank_prepare_ms << ',' << prepared.timings().upload_ms << '\n';
    std::vector<pp::Index> samples(d.rows), features(d.cols);
    std::mt19937 rng(seed);
    std::iota(samples.begin(), samples.end(), 0); std::shuffle(samples.begin(), samples.end(), rng);
    std::iota(features.begin(), features.end(), 0); std::shuffle(features.begin(), features.end(), rng);
    features.resize(mtry);
    std::cerr << "candidate_features=";
    for (auto feature : features) std::cerr << feature << ' ';
    std::cerr << '\n';
    std::ofstream raw(output + "/runs.csv"), validation(output + "/splits.csv");
    raw << std::setprecision(12) << "samples,mode,cuda_ms,ranger_ms,resident_setup_ms\n";
    validation << std::setprecision(17) << "samples,status,checked_pairs,feature,threshold,left_size,score\n";
    struct TreeResult {pp::Split root, left, right;};
    const std::vector<std::string> modes{"all", "gpu_prepare_host", "gpu_prepare_resident", "all_lifecycle", "gpu_prepare_lifecycle"};
    for (auto n : sizes) {
      pp::Node node; node.samples.assign(samples.begin(), samples.begin() + n); node.features = features;
      ranger.prepare(node); ranger.search(); auto expected = ranger.result();
      auto setup_start = Clock::now();
      auto resident = prepared.upload_node(node.samples);
      const double resident_setup = std::chrono::duration<double, std::milli>(Clock::now() - setup_start).count();
      std::vector<double> measured(modes.size());
      double ranger_ms = 0;
      std::size_t checked = 0;
      for (std::size_t repeat = 0; repeat <= warmup; ++repeat) {
        pp::Split discard;
        auto cpu = timed([&]() {ranger.search(); return pp::Split{};}, discard);
        equal(expected, ranger.result(), n);
        if (repeat == warmup) ranger_ms = cpu;
        TreeResult serial_tree, gpu_tree;
        // Rotate the order across warmups and sizes; formal measurement still
        // invokes each mode exactly once. Both lifecycle paths include setup.
        for (std::size_t step = 0; step < modes.size(); ++step) {
          const std::size_t mode = (step + repeat + n / 5000) % modes.size();
          pp::Split actual;
          auto trial_start = Clock::now();
          if (mode == 0) actual = serial.split(node);
          else if (mode == 1) actual = prepared.split(node);
          else if (mode == 2) actual = prepared.split(resident, features);
          else if (mode == 3) {
            pp::Node parent; parent.samples = node.samples; parent.features = features;
            serial_tree.root = serial.split(parent);
            if (serial_tree.root.valid) {
              pp::Node left, right; left.features = right.features = features;
              left.samples.reserve(serial_tree.root.left_size);
              right.samples.reserve(n - serial_tree.root.left_size);
              for (auto id : parent.samples)
                (d.x[serial_tree.root.feature * d.rows + id] <= serial_tree.root.threshold ? left.samples : right.samples).push_back(id);
              serial_tree.left = serial.split(left); serial_tree.right = serial.split(right);
            }
          } else {
            auto parent = prepared.upload_node(node.samples);
            gpu_tree.root = prepared.split(parent, features);
            if (gpu_tree.root.valid) {
              auto children = prepared.partition(parent, gpu_tree.root);
              gpu_tree.left = prepared.split(children.first, features);
              gpu_tree.right = prepared.split(children.second, features);
            }
          }
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - trial_start).count();
          if (repeat == warmup) measured[mode] = ms;
          if (mode < 3) {equal(expected, actual, n); ++checked;}
        }
        equal(expected, serial_tree.root, n); equal(expected, gpu_tree.root, n);
        if (expected.valid) {
          equal(serial_tree.left, gpu_tree.left, expected.left_size);
          equal(serial_tree.right, gpu_tree.right, n - expected.left_size);
        }
        checked += 3;
      }
      for (std::size_t mode = 0; mode < modes.size(); ++mode)
        raw << n << ',' << modes[mode] << ',' << measured[mode] << ',' << ranger_ms << ',' << resident_setup << '\n';
      raw.flush();
      validation << n << ",passed," << checked << ',' << expected.feature << ',' << expected.threshold << ','
                 << expected.left_size << ',' << expected.score << '\n';
      validation.flush();
      std::cerr << "PASS n=" << n << " serial=" << measured[0] << " GPU-host=" << measured[1]
                << " GPU-resident=" << measured[2] << " lifecycle serial=" << measured[3] << " GPU=" << measured[4] << " ms\n";
    }
  } catch (const std::exception& error) {std::cerr << "FAIL: " << error.what() << '\n'; return 1;}
}
