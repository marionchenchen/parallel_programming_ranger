#pragma once

#include "pp/split.hpp"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <algorithm>
#include <climits>
#include <stdexcept>

namespace pp::detail {
inline void check_rank_cuda(cudaError_t error) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error));
}

template<class T>
T* rank_ptr(thrust::device_vector<T>& data) {
  return thrust::raw_pointer_cast(data.data());
}

constexpr int rank_block_size = 256;

static __global__ void sequence_ids(Index* ids, Index n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) ids[i] = i;
}
static __global__ void mark_runs(const double* values, Index* flags, Index n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) flags[i] = (i == 0 || values[i] != values[i - 1]);
}
static __global__ void encode_ranks(const double* values, const Index* order, const Index* flags,
                              const Index* prefix, Index* ranks, double* dictionary,
                              Index* unique, Index n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const Index rank = prefix[i] - 1;
    ranks[order[i]] = rank;
    if (flags[i]) dictionary[rank] = values[i];
    if (i + 1 == n) *unique = prefix[i];
  }
}
// The dictionary starts with the dataset columns and is overwritten with
// each column's unique values after the sort consumes the original values.
inline void prepare_ranks_on_gpu(std::size_t rows, std::size_t cols,
                                 thrust::device_vector<double>& dictionary,
                                 thrust::device_vector<Index>& ranks,
                                 std::vector<std::size_t>& dictionary_offsets,
                                 std::vector<int>& rank_bits) {
  if (rows > INT_MAX) throw std::invalid_argument("GPU rank preparation requires rows <= INT_MAX");
  dictionary_offsets.resize(cols); rank_bits.resize(cols);
  thrust::device_vector<double> sorted_values(rows);
  thrust::device_vector<Index> initial_ids(rows), sorted_ids(rows), flags(rows), prefix(rows), unique_counts(cols);
  std::size_t sort_size = 0, scan_size = 0;
  check_rank_cuda(cub::DeviceRadixSort::SortPairs(nullptr, sort_size, rank_ptr(dictionary), rank_ptr(sorted_values),
    rank_ptr(initial_ids), rank_ptr(sorted_ids), static_cast<Index>(rows)));
  check_rank_cuda(cub::DeviceScan::InclusiveSum(nullptr, scan_size, rank_ptr(flags), rank_ptr(prefix), static_cast<int>(rows)));
  thrust::device_vector<unsigned char> scratch(std::max(sort_size, scan_size));
  const unsigned blocks = (rows + rank_block_size - 1) / rank_block_size;
  for (std::size_t f = 0; f < cols; ++f) {
    dictionary_offsets[f] = f * rows;
    sequence_ids<<<blocks, rank_block_size>>>(rank_ptr(initial_ids), rows);
    check_rank_cuda(cudaGetLastError());
    std::size_t bytes = scratch.size();
    check_rank_cuda(cub::DeviceRadixSort::SortPairs(rank_ptr(scratch), bytes, rank_ptr(dictionary) + f * rows,
      rank_ptr(sorted_values), rank_ptr(initial_ids), rank_ptr(sorted_ids), static_cast<Index>(rows)));
    mark_runs<<<blocks, rank_block_size>>>(rank_ptr(sorted_values), rank_ptr(flags), rows);
    check_rank_cuda(cudaGetLastError());
    bytes = scratch.size();
    check_rank_cuda(cub::DeviceScan::InclusiveSum(rank_ptr(scratch), bytes, rank_ptr(flags), rank_ptr(prefix), static_cast<int>(rows)));
    encode_ranks<<<blocks, rank_block_size>>>(rank_ptr(sorted_values), rank_ptr(sorted_ids), rank_ptr(flags), rank_ptr(prefix),
      rank_ptr(ranks) + f * rows, rank_ptr(dictionary) + f * rows, rank_ptr(unique_counts) + f, rows);
    check_rank_cuda(cudaGetLastError());
  }
  thrust::host_vector<Index> unique = unique_counts;
  for (std::size_t f = 0; f < cols; ++f) {
    int bits = 1;
    for (Index high = unique[f] - 1; high >>= 1;) ++bits;
    rank_bits[f] = bits;
  }
  check_rank_cuda(cudaDeviceSynchronize());
}

} // namespace pp::detail
