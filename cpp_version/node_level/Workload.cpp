// Controlled node-size and batch-width sweep using one input for both backends.
#include "DataDouble.h"
#include "Run.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using namespace ranger;
using namespace ranger::node_level;

namespace {

class WorkloadData : public DataDouble {
public:
  WorkloadData(std::size_t rows, std::vector<unsigned>& labels, std::mt19937& rng) {
    num_cols_no_snp = num_cols = 8;
    num_rows = rows;
    reserveMemory(0);
    bool error = false;
    labels.resize(rows);
    for (std::size_t row = 0; row < rows; ++row) {
      labels[row] = rng() % 7;
      for (std::size_t col = 0; col < num_cols; ++col) {
        set_x(col, row, rng() % (col < 4 ? 2 : 65536), error);
      }
    }
    sort();
  }
};

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

void measure(std::ostream& out, Backend& cpu, Backend& gpu, std::size_t n, std::size_t width, bool mixed, bool compressed) {
  std::mt19937 rng(42);
  std::vector<unsigned> labels;
  WorkloadData data(n * width, labels, rng);
  std::vector<std::size_t> samples(n * width);
  for (auto& row : samples) row = rng() % samples.size();
  const std::vector<std::size_t> features{3, 6, 2, 5, 1, 7, 0, 4};
  std::vector<double> prepare, host, device, kernel, upload, download;
  for (unsigned rep = 0; rep <= 7; ++rep) {
    Batch batch;
    batch.classes = 7;
    auto start = Clock::now();
    std::size_t begin = 0;
    for (std::size_t i = 0; i < width; ++i) {
      const auto size = mixed ? (i % 2 == 0 ? n / 4 : 2 * n - n / 4) : n;
      appendNode(batch, i, data, labels, samples, begin, begin + size, features, 1, true, nullptr, compressed);
      begin += size;
    }
    const auto packing = elapsed(start);
    Timing cpu_time, gpu_time;
    std::vector<Split> a, b;
    double cpu_ms, gpu_ms;
    const auto run_cpu = [&] {
      const auto started = Clock::now();
      a = cpu.search(batch, cpu_time);
      cpu_ms = elapsed(started);
    };
    const auto run_gpu = [&] {
      const auto started = Clock::now();
      b = gpu.search(batch, gpu_time);
      gpu_ms = elapsed(started);
    };
    if (rep % 2 == 0) {
      run_cpu();
      run_gpu();
    } else {
      run_gpu();
      run_cpu();
    }
    for (std::size_t i = 0; i < width; ++i) {
      if (a[i].score != b[i].score || a[i].rank != b[i].rank ||
          a[i].position != b[i].position || a[i].threshold != b[i].threshold) {
        throw std::runtime_error("Mismatch in workload sweep");
      }
    }
    if (rep > 0) {
      prepare.push_back(packing);
      host.push_back(cpu_ms);
      device.push_back(gpu_ms);
      kernel.push_back(gpu_time.kernel_event);
      upload.push_back(gpu_time.upload);
      download.push_back(gpu_time.download);
    }
  }
  out << n << ',' << width << ',' << (mixed ? "mixed" : "uniform")
      << ',' << median(prepare) << ',' << median(host) << ',' << median(device)
      << ',' << median(kernel) << ',' << median(upload) << ',' << median(download) << std::endl;
}

} // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2 || argc > 4) {
      throw std::invalid_argument("Usage: ranger-split-workload OUTPUT.csv [--near-best] [--compressed]");
    }
    bool near_best = false, compressed = false;
    for (int i = 2; i < argc; ++i) {
      const std::string option = argv[i];
      if (option == "--near-best") near_best = true;
      else if (option == "--compressed") compressed = true;
      else throw std::invalid_argument("Unknown option: " + option);
    }
    std::ofstream out(argv[1]);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto cpu = makeCpuBackend();
    auto gpu = makeCudaBackend(std::clog);
    out << "n,batch,shape,prepare_ms,cpu_ms,gpu_ms,kernel_ms,h2d_ms,d2h_ms\n";
    const std::vector<std::size_t> sizes = near_best
        ? std::vector<std::size_t>{128, 256, 384, 512, 768, 1024}
        : std::vector<std::size_t>{8, 32, 128, 512, 2048, 8192, 32768};
    const std::vector<std::size_t> widths = near_best
        ? std::vector<std::size_t>{128, 256, 384, 512, 768, 1024}
        : std::vector<std::size_t>{1, 8, 32, 128, 512};
    const std::size_t max_samples = near_best ? 524288 : 262144;
    for (auto n : sizes) {
      for (auto batch : widths) {
        if (n * batch > max_samples) continue;
        measure(out, *cpu, *gpu, n, batch, false, compressed);
        if (batch >= 8) measure(out, *cpu, *gpu, n, batch, true, compressed);
      }
    }
    gpu->release();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
