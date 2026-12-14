// The CUDA search is launched once per ready level, with one block per node.
#pragma once
#include "SplitBackend.h"
#include <cuda_runtime.h>

namespace ranger {
namespace node_level {
void launchGatherKeys(const SortSegment* segments, unsigned count, const unsigned* sample_rows,
    const unsigned* sort_ranks, std::size_t sort_stride, const unsigned* labels, unsigned* keys,
    cudaStream_t stream);
void launchSortedScan(const Node* nodes, const SortJob* jobs, unsigned job_count, unsigned total_chunks,
    const unsigned* node_chunks, unsigned node_count, const unsigned* keys, const double* sort_values,
    const unsigned* counts, unsigned classes, unsigned* chunk_counts, Split* chunk_best, Split* results,
    cudaStream_t stream);
void launchHistograms(const Node* nodes, const HistJob* jobs, unsigned job_count, unsigned total_chunks,
    const unsigned* counts, ResidentView resident, unsigned classes, unsigned* histograms, Split* job_best,
    cudaStream_t stream);
void launchMerge(const unsigned* node_chunks, const Split* chunk_best, const unsigned* node_hists,
    const Split* hist_best, unsigned node_count, Split* results, cudaStream_t stream);
void launchPartition(const PartitionTask* tasks, const unsigned* task_ids, unsigned count, const double* x,
    std::size_t rows, const unsigned* source, unsigned* target, unsigned classes, const unsigned* labels,
    unsigned* left_counts, cudaStream_t stream);
//hybrid function: data-level partition of large tasks. left_counts rows of these tasks must start at zero.
void launchChunkedPartition(const PartitionTask* tasks, const PartitionJob* jobs, unsigned job_count,
    unsigned total_chunks, const double* x, std::size_t rows, const unsigned* source, unsigned* target,
    unsigned classes, const unsigned* labels, unsigned* chunk_left, unsigned* left_counts, cudaStream_t stream);
void launchSplitKernel(const Node* nodes, const Feature* features, const double* values,
    const unsigned* labels, const unsigned* counts, const double* histogram_values,
    const unsigned* histogram_counts, ResidentView resident, std::size_t classes, Split* results,
    unsigned blocks, int threads, cudaStream_t stream);
}
}
