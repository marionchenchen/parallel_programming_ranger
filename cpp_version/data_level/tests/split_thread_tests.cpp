#include "pp/split.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

void require(bool value, const char* message) {if (!value) throw std::runtime_error(message);}

int main() {
  try {
    std::string reason;
    if (!pp::cuda_available(reason)) {std::cout << "SKIP CUDA: " << reason << '\n'; return 77;}
    pp::Dataset data{4096, 6, 4, {}, {}};
    std::mt19937 random(42);
    for (std::size_t i = 0; i < data.rows*data.cols; ++i) data.x.push_back(random()%101);
    for (std::size_t i = 0; i < data.rows; ++i) data.y.push_back(random()%data.classes);
    std::vector<pp::Node> nodes(8);
    std::vector<pp::Split> expected;
    std::vector<std::vector<pp::Index>> counts;
    for (std::size_t t = 0; t < nodes.size(); ++t) {
      auto& node = nodes[t];
      node.min_leaf = 1+t%3;
      node.features = {pp::Index(t%6), pp::Index((t+1)%6), pp::Index((t+3)%6)};
      // Include repeated bootstrap IDs and different scratch sizes per worker.
      for (std::size_t i = 0; i < 40+t*500; ++i) node.samples.push_back(random()%data.rows);
      expected.push_back(pp::cpu_split(data,node));
      counts.push_back(pp::cpu_class_counts(data,node));
    }
    for (bool profile : {false, true}) {
    pp::CudaSplitter gpu(data,profile); // exercise overlapping streams and profile events
    std::mutex gate_mutex;
    std::condition_variable gate;
    std::size_t ready=0;
    bool go=false;
    std::atomic<std::size_t> done{0};
    std::vector<std::exception_ptr> errors(nodes.size());
    std::vector<std::thread> workers;
    for (std::size_t t = 0; t < nodes.size(); ++t) {
      workers.emplace_back([&,t] {
        try {
          {
            std::unique_lock<std::mutex> lock(gate_mutex);
            ++ready; gate.notify_all();
            gate.wait(lock,[&] {return go;});
          }
          for (int repeat=0; repeat<12; ++repeat) {
            require(gpu.class_counts(nodes[t])==counts[t],"concurrent class counts differ");
            auto actual=gpu.split(nodes[t]);
            const auto& reference=expected[t];
            require(actual.valid==reference.valid,"concurrent validity differs");
            if (actual.valid) {
              require(actual.feature==reference.feature && actual.threshold==reference.threshold &&
                      actual.left_size==reference.left_size,"concurrent split/partition differs");
              require(std::abs(actual.score-reference.score)<1e-9,"concurrent score differs");
            }
          }
        } catch (...) {errors[t]=std::current_exception();}
        ++done;
      });
    }
    {
      std::unique_lock<std::mutex> lock(gate_mutex);
      gate.wait(lock,[&] {return ready==nodes.size();});
      go=true; gate.notify_all();
    }
    while (done.load()!=nodes.size()) {
      (void)gpu.timings(); // synchronized snapshots while worker calls are active
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (auto& thread:workers) thread.join();
    for (auto error:errors) if (error) std::rethrow_exception(error);
    const auto timings=gpu.timings();
    require(timings.calls==nodes.size()*12,"concurrent timing counter lost updates");
    require(std::isfinite(timings.queue_wait_ms) && timings.queue_wait_ms>=0,"invalid queue timing");
    }
    std::cout << "PASS 8 concurrent workers, 192 splits/counts, parallel/profile paths, scratch reuse and snapshots\n";
  } catch (const std::exception& error) {std::cerr << error.what() << '\n'; return 1;}
}
