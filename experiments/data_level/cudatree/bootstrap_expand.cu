#include <stdint.h>
extern "C++" {
#include <cub/block/block_scan.cuh>
}

using SampleIndex = %s;
constexpr unsigned int tile_size = 128;
using Scan = cub::BlockScan<uint32_t, tile_size>;

// Each block expands one presorted feature row. The prefix sum allocates
// disjoint output ranges for samples, including repeated occurrences.
__global__ void bootstrap_expand(const uint32_t* multiplicity,
                                 const SampleIndex* sorted_indices,
                                 SampleIndex* resampled_indices,
                                 uint32_t samples) {
    __shared__ Scan::TempStorage scan_storage;
    __shared__ uint32_t written;
    const uint64_t row_offset = static_cast<uint64_t>(blockIdx.x) * samples;
    if (threadIdx.x == 0) written = 0;
    __syncthreads();

    for (uint64_t tile = 0; tile < samples; tile += tile_size) {
        const uint64_t position = tile + threadIdx.x;
        const SampleIndex sample = position < samples ? sorted_indices[row_offset + position] : 0;
        const uint32_t copies = position < samples ? multiplicity[sample] : 0;
        uint32_t prefix;
        uint32_t tile_total;
        Scan(scan_storage).ExclusiveSum(copies, prefix, tile_total);

        const uint64_t output = row_offset + written + prefix;
        for (uint32_t copy = 0; copy < copies; ++copy) {
            resampled_indices[output + copy] = sample;
        }
        __syncthreads();
        if (threadIdx.x == 0) written += tile_total;
        __syncthreads();
    }
}
