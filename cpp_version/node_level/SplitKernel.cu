// V2 block scan. Partial tiles are padded with zero and keep every lane active.
#include "SplitKernel.cuh"

namespace ranger {
namespace node_level {
namespace {

__device__ unsigned warpInclusive(unsigned value) {
  const unsigned lane = threadIdx.x % 32;
  for (unsigned step = 1; step < 32; step *= 2) {
    const unsigned preceding = __shfl_up_sync(0xffffffffu, value, step);
    if (lane >= step) {
      value += preceding;
    }
  }
  return value;
}

// Walk one thread's run of sorted items, updating running class counts and the best split.
__device__ void scanItems(unsigned* run, const unsigned* sh_keys, const unsigned* totals, unsigned classes,
    std::size_t base, std::size_t samples, std::size_t min_bucket, std::size_t rank, const double* table,
    Split& best) {
  for (unsigned k = 0; k < scan_items; ++k) {
    const unsigned i = threadIdx.x * scan_items + k;
    const auto pos = base + i;
    if (pos >= samples) break;
    const auto key = sh_keys[i];
    ++run[key & 0xffu];
    if (pos + 1 < samples) {
      const auto next = sh_keys[i + 1];
      if ((next >> 8) != (key >> 8) && pos + 1 >= min_bucket && samples - pos - 1 >= min_bucket) {
        double sum_left = 0, sum_right = 0;
        for (unsigned label = 0; label < classes; ++label) {
          const double left = run[label];
          const double right = totals[label] - left;
          sum_left += left * left;
          sum_right += right * right;
        }
        const auto split = candidate(rank, pos, table[key >> 8], table[next >> 8], sum_left, sum_right, samples);
        if (better(split, best)) best = split;
      }
    }
  }
}

__global__ void splitKernel(const Node* nodes, const Feature* features, const double* values,
    const unsigned* labels, const unsigned* counts, const double* histogram_values,
    const unsigned* histogram_counts, ResidentView resident, std::size_t classes, Split* results) {
  extern __shared__ unsigned carries[];
  __shared__ unsigned warp_totals[8];
  __shared__ unsigned node_histogram[max_histogram_values * 32];
  __shared__ Split winners[256];
  __shared__ unsigned sorted_staged[scan_chunk + 1];
  __shared__ unsigned sorted_counts[scan_threads * 32];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid % 32;
  const unsigned warp = tid / 32;
  const auto node = nodes[blockIdx.x];
  Split best = no_split;

  for (std::size_t rank = 0; rank < node.feature_count; ++rank) {
    const auto feature = features[node.first_feature + rank];
    const auto offset = feature.offset;
    if (node.chunked && (feature.sorted || feature.resident)) continue;  // data-level: scanned by the chunked kernels
    if (feature.sorted) {
      // Node-level scan: this block walks the whole sorted feature, a chunk at a time.
      for (std::size_t label = tid; label < classes; label += blockDim.x) carries[label] = 0;
      __syncthreads();
      const double* table = resident.sort_values + feature.value_offset;
      for (std::size_t base = 0; base < node.samples; base += scan_chunk) {
        for (unsigned i = tid; i <= scan_chunk; i += blockDim.x) {
          sorted_staged[i] = base + i < node.samples ? resident.sorted_keys[offset + base + i] : 0;
        }
        for (unsigned i = tid; i < scan_threads * classes; i += blockDim.x) sorted_counts[i] = 0;
        __syncthreads();
        for (unsigned k = 0; k < scan_items; ++k) {
          const unsigned i = tid * scan_items + k;
          if (base + i < node.samples) ++sorted_counts[tid * classes + (sorted_staged[i] & 0xffu)];
        }
        __syncthreads();
        if (tid < classes) {
          unsigned running = carries[tid];
          for (unsigned t = 0; t < scan_threads; ++t) {
            const unsigned count = sorted_counts[t * classes + tid];
            sorted_counts[t * classes + tid] = running;
            running += count;
          }
          carries[tid] = running;
        }
        __syncthreads();
        scanItems(sorted_counts + tid * classes, sorted_staged, counts + node.class_offset, classes, base,
            node.samples, node.min_bucket, rank, table, best);
        __syncthreads();
      }
      continue;
    }
    if (feature.bins) {
      const unsigned* histogram = histogram_counts;
      const double* cut_values = histogram_values;
      auto bin_offset = offset;
      if (feature.resident) {
        const auto cells = feature.bins * classes;
        for (std::size_t i = tid; i < cells; i += blockDim.x) node_histogram[i] = 0;
        __syncthreads();
        for (std::size_t i = tid; i < node.samples; i += blockDim.x) {
          const auto row = resident.sample_rows[node.sample_offset + i];
          const auto rank = resident.ranks[row * resident.stride + offset];
          atomicAdd(&node_histogram[rank * classes + resident.labels[row]], 1u);
        }
        __syncthreads();
        histogram = node_histogram;
        cut_values = resident.values + offset * max_histogram_values;
        bin_offset = 0;
      }
      // Each value has one lane. Prefix class counts preserve the occurrence-based split position.
      if (warp == 0 && feature.bins > 1) {
        std::size_t left_samples = 0, bin_samples = 0;
        double sum_left = 0, sum_right = 0;
        for (std::size_t label = 0; label < classes; ++label) {
          const auto count = lane < feature.bins ? histogram[(bin_offset + lane) * classes + label] : 0;
          const auto prefix = warpInclusive(count);
          left_samples += prefix;
          bin_samples += count;
          const double left = prefix;
          const double right = counts[node.class_offset + label] - prefix;
          sum_left += left * left;
          sum_right += right * right;
        }
        auto next = lane + 1;
        if (feature.resident) {
          const auto occupied = __ballot_sync(0xffffffffu, bin_samples != 0);
          const auto later = occupied & (0xfffffffeu << lane);
          next = later ? __ffs(later) - 1 : feature.bins;
        }
        if (bin_samples && next < feature.bins && left_samples >= node.min_bucket &&
            node.samples - left_samples >= node.min_bucket) {
          const auto split = candidate(rank, left_samples - 1, cut_values[bin_offset + lane],
              cut_values[bin_offset + next], sum_left, sum_right, node.samples);
          if (better(split, best)) best = split;
        }
      }
      if (feature.resident) __syncthreads();
      continue;
    }
    for (std::size_t label = tid; label < classes; label += blockDim.x) {
      carries[label] = 0;
    }
    __syncthreads();

    for (std::size_t tile = 0; tile < node.samples; tile += blockDim.x) {
      const auto pos = tile + tid;
      const unsigned sample_class = pos < node.samples ? labels[offset + pos] : ~0u;
      double sum_left = 0, sum_right = 0;
      for (std::size_t label = 0; label < classes; ++label) {
        unsigned prefix = warpInclusive(sample_class == label);
        if (lane == 31) {
          warp_totals[warp] = prefix;
        }
        __syncthreads();

        if (warp == 0) {
          const bool is_warp_total = lane < blockDim.x / 32;
          const unsigned total = warpInclusive(is_warp_total ? warp_totals[lane] : 0);
          if (is_warp_total) {
            warp_totals[lane] = total;
          }
        }
        __syncthreads();

        const unsigned count = carries[label] + prefix + (warp == 0 ? 0 : warp_totals[warp - 1]);
        // Only this lane reads and writes the carry for the next tile once
        // peers are done reading the current carry.
        __syncthreads();
        if (tid + 1 == blockDim.x) {
          carries[label] = count;
        }
        const double left = count;
        const double right = counts[node.class_offset + label] - count;
        sum_left += left * left;
        sum_right += right * right;
      }
      if (pos + 1 < node.samples && pos + 1 >= node.min_bucket && node.samples - pos - 1 >= node.min_bucket) {
        const auto lo = values[offset + pos];
        const auto hi = values[offset + pos + 1];
        if (lo != hi) {
          auto split = candidate(rank, pos, lo, hi, sum_left, sum_right, node.samples);
          if (better(split, best)) {
            best = split;
          }
        }
      }
    }
    // The final carry write must finish before the next feature resets it.
    __syncthreads();
  }

  winners[tid] = best;
  __syncthreads();
  for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride && better(winners[tid + stride], winners[tid])) {
      winners[tid] = winners[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    results[blockIdx.x] = winners[0];
  }
}

__global__ void gatherKeysKernel(const SortSegment* segments, const unsigned* sample_rows,
    const unsigned* sort_ranks, std::size_t sort_stride, const unsigned* labels, unsigned* keys) {
  const auto segment = segments[blockIdx.x];
  for (std::size_t i = threadIdx.x; i < segment.samples; i += blockDim.x) {
    const auto row = sample_rows[segment.sample_offset + i];
    keys[segment.key_offset + i] = (sort_ranks[row * sort_stride + segment.column] << 8) | labels[row];
  }
}

__device__ unsigned findJob(const SortJob* jobs, unsigned count, unsigned chunk) {
  unsigned lo = 0, hi = count;  // last job whose chunk_begin <= chunk
  while (hi - lo > 1) {
    const unsigned mid = (lo + hi) / 2;
    if (jobs[mid].chunk_begin <= chunk) lo = mid; else hi = mid;
  }
  return lo;
}

// Stage one chunk of sorted keys coalesced into shared memory, then let each
// thread count the classes of its own contiguous run of items.
__device__ void stageAndCount(const SortJob& job, unsigned chunk_in_job, const unsigned* keys,
    unsigned classes, unsigned* sh_keys, unsigned* sh_counts) {
  const unsigned tid = threadIdx.x;
  const std::size_t base = std::size_t(chunk_in_job) * scan_chunk;
  for (unsigned i = tid; i <= scan_chunk; i += scan_threads) {
    const auto pos = base + i;
    sh_keys[i] = pos < job.samples ? keys[job.key_offset + pos] : 0;
  }
  for (unsigned i = tid; i < scan_threads * classes; i += scan_threads) sh_counts[i] = 0;
  __syncthreads();
  for (unsigned k = 0; k < scan_items; ++k) {
    const unsigned i = tid * scan_items + k;
    if (base + i < job.samples) ++sh_counts[tid * classes + (sh_keys[i] & 0xffu)];
  }
  __syncthreads();
}

__global__ void chunkCountKernel(const SortJob* jobs, unsigned job_count, const unsigned* keys,
    unsigned classes, unsigned* chunk_counts) {
  __shared__ unsigned sh_keys[scan_chunk + 1];
  __shared__ unsigned sh_counts[scan_threads * 32];
  const auto job_index = findJob(jobs, job_count, blockIdx.x);
  const auto job = jobs[job_index];
  stageAndCount(job, blockIdx.x - job.chunk_begin, keys, classes, sh_keys, sh_counts);
  if (threadIdx.x < classes) {
    unsigned total = 0;
    for (unsigned t = 0; t < scan_threads; ++t) total += sh_counts[t * classes + threadIdx.x];
    chunk_counts[std::size_t(blockIdx.x) * classes + threadIdx.x] = total;
  }
}

// Exclusive prefix of per-chunk class counts within each job, one thread per class.
__global__ void chunkPrefixKernel(const SortJob* jobs, unsigned job_count, unsigned total_chunks,
    unsigned classes, unsigned* chunk_counts) {
  const unsigned job_index = blockIdx.x;
  const auto first = jobs[job_index].chunk_begin;
  const auto last = job_index + 1 < job_count ? jobs[job_index + 1].chunk_begin : total_chunks;
  if (threadIdx.x < classes) {
    unsigned running = 0;
    for (auto chunk = first; chunk < last; ++chunk) {
      auto& cell = chunk_counts[std::size_t(chunk) * classes + threadIdx.x];
      const unsigned count = cell;
      cell = running;
      running += count;
    }
  }
}

__global__ void chunkScanKernel(const Node* nodes, const SortJob* jobs, unsigned job_count,
    const unsigned* keys, const double* sort_values, const unsigned* counts, const unsigned* chunk_counts,
    unsigned classes, Split* chunk_best) {
  __shared__ unsigned sh_keys[scan_chunk + 1];
  __shared__ unsigned sh_counts[scan_threads * 32];
  __shared__ unsigned sh_total[32];
  __shared__ Split winners[scan_threads];
  const unsigned tid = threadIdx.x;
  const auto job = jobs[findJob(jobs, job_count, blockIdx.x)];
  const auto node = nodes[job.node];
  const unsigned chunk_in_job = blockIdx.x - job.chunk_begin;
  const std::size_t base = std::size_t(chunk_in_job) * scan_chunk;
  stageAndCount(job, chunk_in_job, keys, classes, sh_keys, sh_counts);
  if (tid < classes) {
    sh_total[tid] = counts[node.class_offset + tid];
    // Turn per-thread counts into exclusive prefixes that start at this chunk's global prefix.
    unsigned running = chunk_counts[std::size_t(blockIdx.x) * classes + tid];
    for (unsigned t = 0; t < scan_threads; ++t) {
      const unsigned count = sh_counts[t * classes + tid];
      sh_counts[t * classes + tid] = running;
      running += count;
    }
  }
  __syncthreads();

  Split best = no_split;
  scanItems(sh_counts + tid * classes, sh_keys, sh_total, classes, base, job.samples, node.min_bucket, job.rank,
      sort_values + job.value_offset, best);
  winners[tid] = best;
  __syncthreads();
  for (unsigned stride = scan_threads / 2; stride > 0; stride /= 2) {
    if (tid < stride && better(winners[tid + stride], winners[tid])) winners[tid] = winners[tid + stride];
    __syncthreads();
  }
  if (tid == 0) chunk_best[blockIdx.x] = winners[0];
}

__device__ unsigned findJob2(const HistJob* jobs, unsigned count, unsigned chunk) {
  unsigned lo = 0, hi = count;
  while (hi - lo > 1) {
    const unsigned mid = (lo + hi) / 2;
    if (jobs[mid].chunk_begin <= chunk) lo = mid; else hi = mid;
  }
  return lo;
}

__global__ void histogramKernel(const HistJob* jobs, unsigned job_count, ResidentView resident,
    unsigned classes, unsigned* histograms) {
  __shared__ unsigned cells[max_histogram_values * 32];
  const auto job = jobs[findJob2(jobs, job_count, blockIdx.x)];
  const std::size_t base = std::size_t(blockIdx.x - job.chunk_begin) * hist_chunk;
  const unsigned used = static_cast<unsigned>(job.bins) * classes;
  for (unsigned i = threadIdx.x; i < used; i += blockDim.x) cells[i] = 0;
  __syncthreads();
  const auto last = base + hist_chunk < job.samples ? base + hist_chunk : job.samples;
  for (auto i = base + threadIdx.x; i < last; i += blockDim.x) {
    const auto row = resident.sample_rows[job.sample_offset + i];
    const auto rank = resident.ranks[std::size_t(row) * resident.stride + job.column];
    atomicAdd(&cells[rank * classes + resident.labels[row]], 1u);
  }
  __syncthreads();
  for (unsigned i = threadIdx.x; i < used; i += blockDim.x) {
    if (cells[i]) atomicAdd(&histograms[job.hist_offset + i], cells[i]);
  }
}

// One warp per histogram: each lane owns one distinct value, class prefixes come from warp scans.
__global__ void histogramScanKernel(const Node* nodes, const HistJob* jobs, const unsigned* counts,
    const unsigned* histograms, ResidentView resident, unsigned classes, Split* job_best) {
  const auto job = jobs[blockIdx.x];
  const auto node = nodes[job.node];
  const unsigned lane = threadIdx.x;
  Split best = no_split;
  if (job.bins > 1) {
    std::size_t left_samples = 0, bin_samples = 0;
    double sum_left = 0, sum_right = 0;
    for (unsigned label = 0; label < classes; ++label) {
      const unsigned count = lane < job.bins ? histograms[job.hist_offset + lane * classes + label] : 0;
      const auto prefix = warpInclusive(count);
      left_samples += prefix;
      bin_samples += count;
      const double left = prefix;
      const double right = counts[node.class_offset + label] - prefix;
      sum_left += left * left;
      sum_right += right * right;
    }
    const auto occupied = __ballot_sync(0xffffffffu, bin_samples != 0);
    const auto later = occupied & (0xfffffffeu << lane);
    const std::size_t next = later ? __ffs(later) - 1 : job.bins;
    if (bin_samples && next < job.bins && left_samples >= node.min_bucket &&
        node.samples - left_samples >= node.min_bucket) {
      const auto* cut_values = resident.values + job.column * max_histogram_values;
      best = candidate(job.rank, left_samples - 1, cut_values[lane], cut_values[next], sum_left, sum_right, node.samples);
    }
  }
  // Only lane results that beat the incumbent matter; reduce through shuffles.
  for (unsigned offset = 16; offset > 0; offset /= 2) {
    Split other;
    other.rank = __shfl_down_sync(0xffffffffu, best.rank, offset);
    other.position = __shfl_down_sync(0xffffffffu, best.position, offset);
    other.threshold = __shfl_down_sync(0xffffffffu, best.threshold, offset);
    other.score = __shfl_down_sync(0xffffffffu, best.score, offset);
    if (better(other, best)) best = other;
  }
  if (lane == 0) job_best[blockIdx.x] = best;
}

// Fold every chunk winner of a node into the node's result.
__global__ void mergeKernel(const unsigned* node_chunks, const Split* chunk_best,
    const unsigned* node_hists, const Split* hist_best, Split* results) {
  __shared__ Split winners[scan_threads];
  const unsigned tid = threadIdx.x;
  Split best = results[blockIdx.x];
  for (auto chunk = node_chunks[blockIdx.x] + tid; chunk < node_chunks[blockIdx.x + 1]; chunk += scan_threads) {
    if (better(chunk_best[chunk], best)) best = chunk_best[chunk];
  }
  for (auto job = node_hists[blockIdx.x] + tid; job < node_hists[blockIdx.x + 1]; job += scan_threads) {
    if (better(hist_best[job], best)) best = hist_best[job];
  }
  winners[tid] = best;
  __syncthreads();
  for (unsigned stride = scan_threads / 2; stride > 0; stride /= 2) {
    if (tid < stride && better(winners[tid + stride], winners[tid])) winners[tid] = winners[tid + stride];
    __syncthreads();
  }
  if (tid == 0) results[blockIdx.x] = winners[0];
}

} // namespace

__global__ void partitionKernel(const PartitionTask* tasks, const double* x, std::size_t rows,
    const unsigned* source, unsigned* target, unsigned classes, const unsigned* labels, unsigned* left_counts,
    const unsigned* task_ids) {
  __shared__ unsigned counts[32];
  __shared__ unsigned warp_left[8], warp_valid[8];
  const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32, warps = blockDim.x / 32;
  //hybrid function: node-level partition runs on the subset of tasks in task_ids (all tasks when null)
  const unsigned task_id = task_ids ? task_ids[blockIdx.x] : blockIdx.x;
  const auto task = tasks[task_id];
  const double* column = x + task.column * rows;
  if (tid < classes) counts[tid] = 0;
  unsigned carry_left = 0, carry_right = 0;
  __syncthreads();
  for (std::size_t base = 0; base < task.count; base += blockDim.x) {
    const auto index = base + tid;
    const bool valid = index < task.count;
    const unsigned row = valid ? source[task.start + index] : 0;
    const bool go_left = valid && column[row] <= task.threshold;
    const auto left_mask = __ballot_sync(0xffffffffu, go_left);
    const auto valid_mask = __ballot_sync(0xffffffffu, valid);
    const unsigned below = (1u << lane) - 1u;
    if (lane == 0) {
      warp_left[warp] = __popc(left_mask);
      warp_valid[warp] = __popc(valid_mask);
    }
    __syncthreads();
    unsigned before_left = 0, before_right = 0, chunk_left = 0, chunk_valid = 0;
    for (unsigned w = 0; w < warps; ++w) {
      if (w < warp) {
        before_left += warp_left[w];
        before_right += warp_valid[w] - warp_left[w];
      }
      chunk_left += warp_left[w];
      chunk_valid += warp_valid[w];
    }
    if (valid) {
      const unsigned left_rank = carry_left + before_left + __popc(left_mask & below);
      const unsigned right_rank = carry_right + before_right + __popc(valid_mask & ~left_mask & below);
      target[task.start + (go_left ? left_rank : task.left + right_rank)] = row;
      if (go_left) atomicAdd(&counts[labels[row]], 1u);
    }
    carry_left += chunk_left;
    carry_right += chunk_valid - chunk_left;
    __syncthreads();
  }
  if (tid < classes) left_counts[std::size_t(task_id) * classes + tid] = counts[tid];
}

//hybrid function: data-level partition. Count, scan chunk offsets per task, then stable scatter per chunk.
__device__ unsigned findPartitionJob(const PartitionJob* jobs, unsigned count, unsigned chunk) {
  unsigned lo = 0, hi = count;  // last job whose chunk_begin <= chunk
  while (hi - lo > 1) {
    const unsigned mid = (lo + hi) / 2;
    if (jobs[mid].chunk_begin <= chunk) lo = mid; else hi = mid;
  }
  return lo;
}

__global__ void partitionCountKernel(const PartitionTask* tasks, const PartitionJob* jobs, unsigned job_count,
    const double* x, std::size_t rows, const unsigned* source, unsigned classes, const unsigned* labels,
    unsigned* chunk_left, unsigned* left_counts) {
  __shared__ unsigned counts[32];
  __shared__ unsigned warp_left[part_threads / 32];
  const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const auto job = jobs[findPartitionJob(jobs, job_count, blockIdx.x)];
  const auto task = tasks[job.task];
  const double* column = x + task.column * rows;
  const std::size_t base = std::size_t(blockIdx.x - job.chunk_begin) * part_chunk;
  const std::size_t last = base + part_chunk < task.count ? base + part_chunk : task.count;
  if (tid < classes) counts[tid] = 0;
  __syncthreads();
  unsigned left = 0;
  for (auto i = base + tid; i < last; i += part_threads) {
    const unsigned row = source[task.start + i];
    if (column[row] <= task.threshold) {
      ++left;
      atomicAdd(&counts[labels[row]], 1u);
    }
  }
  for (unsigned offset = 16; offset > 0; offset /= 2) left += __shfl_down_sync(0xffffffffu, left, offset);
  if (lane == 0) warp_left[warp] = left;
  __syncthreads();
  if (tid == 0) {
    unsigned total = 0;
    for (unsigned w = 0; w < part_threads / 32; ++w) total += warp_left[w];
    chunk_left[blockIdx.x] = total;
  }
  if (tid < classes && counts[tid]) atomicAdd(&left_counts[std::size_t(job.task) * classes + tid], counts[tid]);
}

// Exclusive prefix of the left counts of each task's chunks. One block per task; tasks have few chunks.
__global__ void partitionPrefixKernel(const PartitionJob* jobs, unsigned job_count, unsigned total_chunks,
    unsigned* chunk_left) {
  if (threadIdx.x != 0) return;
  const auto first = jobs[blockIdx.x].chunk_begin;
  const auto last = blockIdx.x + 1 < job_count ? jobs[blockIdx.x + 1].chunk_begin : total_chunks;
  unsigned running = 0;
  for (auto chunk = first; chunk < last; ++chunk) {
    const unsigned count = chunk_left[chunk];
    chunk_left[chunk] = running;
    running += count;
  }
}

// Same stable order as partitionKernel: chunk c's left samples start after the left samples of chunks < c.
__global__ void partitionScatterKernel(const PartitionTask* tasks, const PartitionJob* jobs, unsigned job_count,
    const double* x, std::size_t rows, const unsigned* source, unsigned* target, const unsigned* chunk_left) {
  __shared__ unsigned warp_left[part_threads / 32], warp_valid[part_threads / 32];
  const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32, warps = part_threads / 32;
  const auto job = jobs[findPartitionJob(jobs, job_count, blockIdx.x)];
  const auto task = tasks[job.task];
  const double* column = x + task.column * rows;
  const std::size_t chunk_base = std::size_t(blockIdx.x - job.chunk_begin) * part_chunk;
  const std::size_t last = chunk_base + part_chunk < task.count ? chunk_base + part_chunk : task.count;
  unsigned carry_left = chunk_left[blockIdx.x];
  unsigned carry_right = static_cast<unsigned>(chunk_base) - carry_left;
  for (std::size_t base = chunk_base; base < last; base += part_threads) {
    const auto index = base + tid;
    const bool valid = index < last;
    const unsigned row = valid ? source[task.start + index] : 0;
    const bool go_left = valid && column[row] <= task.threshold;
    const auto left_mask = __ballot_sync(0xffffffffu, go_left);
    const auto valid_mask = __ballot_sync(0xffffffffu, valid);
    const unsigned below = (1u << lane) - 1u;
    if (lane == 0) {
      warp_left[warp] = __popc(left_mask);
      warp_valid[warp] = __popc(valid_mask);
    }
    __syncthreads();
    unsigned before_left = 0, before_right = 0, step_left = 0, step_valid = 0;
    for (unsigned w = 0; w < warps; ++w) {
      if (w < warp) {
        before_left += warp_left[w];
        before_right += warp_valid[w] - warp_left[w];
      }
      step_left += warp_left[w];
      step_valid += warp_valid[w];
    }
    if (valid) {
      const unsigned left_rank = carry_left + before_left + __popc(left_mask & below);
      const unsigned right_rank = carry_right + before_right + __popc(valid_mask & ~left_mask & below);
      target[task.start + (go_left ? left_rank : task.left + right_rank)] = row;
    }
    carry_left += step_left;
    carry_right += step_valid - step_left;
    __syncthreads();
  }
}

void launchSortedScan(const Node* nodes, const SortJob* jobs, unsigned job_count, unsigned total_chunks,
    const unsigned* node_chunks, unsigned node_count, const unsigned* keys, const double* sort_values,
    const unsigned* counts, unsigned classes, unsigned* chunk_counts, Split* chunk_best, Split* results,
    cudaStream_t stream) {
  chunkCountKernel<<<total_chunks, scan_threads, 0, stream>>>(jobs, job_count, keys, classes, chunk_counts);
  chunkPrefixKernel<<<job_count, 32, 0, stream>>>(jobs, job_count, total_chunks, classes, chunk_counts);
  chunkScanKernel<<<total_chunks, scan_threads, 0, stream>>>(nodes, jobs, job_count, keys, sort_values,
      counts, chunk_counts, classes, chunk_best);
}

void launchHistograms(const Node* nodes, const HistJob* jobs, unsigned job_count, unsigned total_chunks,
    const unsigned* counts, ResidentView resident, unsigned classes, unsigned* histograms, Split* job_best,
    cudaStream_t stream) {
  histogramKernel<<<total_chunks, hist_threads, 0, stream>>>(jobs, job_count, resident, classes, histograms);
  histogramScanKernel<<<job_count, 32, 0, stream>>>(nodes, jobs, counts, histograms, resident, classes, job_best);
}

void launchMerge(const unsigned* node_chunks, const Split* chunk_best, const unsigned* node_hists,
    const Split* hist_best, unsigned node_count, Split* results, cudaStream_t stream) {
  mergeKernel<<<node_count, scan_threads, 0, stream>>>(node_chunks, chunk_best, node_hists, hist_best, results);
}

void launchPartition(const PartitionTask* tasks, const unsigned* task_ids, unsigned count, const double* x,
    std::size_t rows, const unsigned* source, unsigned* target, unsigned classes, const unsigned* labels,
    unsigned* left_counts, cudaStream_t stream) {
  partitionKernel<<<count, 128, 0, stream>>>(tasks, x, rows, source, target, classes, labels, left_counts, task_ids);
}

//hybrid function
void launchChunkedPartition(const PartitionTask* tasks, const PartitionJob* jobs, unsigned job_count,
    unsigned total_chunks, const double* x, std::size_t rows, const unsigned* source, unsigned* target,
    unsigned classes, const unsigned* labels, unsigned* chunk_left, unsigned* left_counts, cudaStream_t stream) {
  partitionCountKernel<<<total_chunks, part_threads, 0, stream>>>(tasks, jobs, job_count, x, rows, source, classes,
      labels, chunk_left, left_counts);
  partitionPrefixKernel<<<job_count, 32, 0, stream>>>(jobs, job_count, total_chunks, chunk_left);
  partitionScatterKernel<<<total_chunks, part_threads, 0, stream>>>(tasks, jobs, job_count, x, rows, source, target,
      chunk_left);
}

void launchGatherKeys(const SortSegment* segments, unsigned count, const unsigned* sample_rows,
    const unsigned* sort_ranks, std::size_t sort_stride, const unsigned* labels, unsigned* keys,
    cudaStream_t stream) {
  gatherKeysKernel<<<count, 256, 0, stream>>>(segments, sample_rows, sort_ranks, sort_stride, labels, keys);
}

void launchSplitKernel(const Node* nodes, const Feature* features, const double* values,
    const unsigned* labels, const unsigned* counts, const double* histogram_values,
    const unsigned* histogram_counts, ResidentView resident, std::size_t classes, Split* results,
    unsigned blocks, int threads, cudaStream_t stream) {
  splitKernel<<<blocks, threads, classes * sizeof(unsigned), stream>>>(
      nodes, features, values, labels, counts, histogram_values, histogram_counts, resident, classes, results);
}

} // namespace node_level
} // namespace ranger
