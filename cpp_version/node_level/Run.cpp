#include "Run.h"
#ifdef RANGER_HYBRID_API
#include "HybridBackend.h"
#endif

#include <fstream>
#include <stdexcept>
#include <utility>

namespace ranger {
namespace node_level {

void Run::initialize(std::ostream& log) {
  if (!batched()) {
    return;
  }
  const auto start = Clock::now();
  backend = mode == Mode::cpu ? makeCpuBackend() : makeCudaBackend(log);
  //hybrid function
#ifdef RANGER_HYBRID_API
  if (hybrid_api) backend = hybrid::makeHybridBackend(std::move(backend));
#endif
  if (hybrid_partition) backend->setPartitionThreshold(partition_threshold);
  if (mode == Mode::verify) {
    reference = makeCpuBackend();
  }
  warmup = elapsed(start);
  if (optimization != PrepOptimization::none) {
    const auto cache_start = Clock::now();
    cache.build(*indexed_data);
    rank_cache_build = elapsed(cache_start);
    if (optimization == PrepOptimization::gpusort || optimization == PrepOptimization::chunked) {
      cache.build_sort(*indexed_data, device_partition);
      if (device_partition || hybrid_api) cache.build_partition(*indexed_data);
    }
    if (usesResident(optimization)) {
      const auto upload_start = Clock::now();
      resident_bytes = backend->loadResident(cache, *labels);
      resident_upload = elapsed(upload_start);
    }
    data_setup = elapsed(cache_start);
  }
}

void Run::write() const {
  if (profile.empty()) {
    return;
  }
  std::ofstream summary(profile + ".summary.csv");
  std::ofstream tree_out(profile + ".trees.csv");
  std::ofstream level_out(profile + ".levels.csv");
  std::ofstream node_out(profile + ".nodes.csv");
  const char* names[] = {"native", "batch-cpu", "node-v2", "verify"};
  summary << "backend,load_ms,init_ms,tree_init_ms,warmup_ms,input_validation_ms,grow_ms,verification_ms,workspace_cleanup_ms,oob_ms,verified_nodes,prepare_mode,index_build_ms,rank_cache_build_ms,resident_upload_ms,resident_upload_bytes,hybrid_threshold,partition_threshold,hybrid_engine,data_setup_ms\n";
  double verification = 0;
  for (const auto& level : levels) {
    verification += level.verify;
  }
  summary << names[static_cast<int>(mode)] << ',' << load << ',' << init << ',' << tree_init << ',' << warmup
          << ',' << validation << ',' << grow << ',' << verification << ',' << cleanup << ',' << oob << ',' << checked << ','
          << (optimization == PrepOptimization::fused ? "fused" :
              optimization == PrepOptimization::ranked ? "ranked" :
              optimization == PrepOptimization::resident ? "resident" :
              optimization == PrepOptimization::gpusort && hybrid ? (device_partition ? "gpusort-hybrid+device" : "gpusort-hybrid") :
              optimization == PrepOptimization::gpusort ? (device_partition ? "gpusort+device" : "gpusort") :
              optimization == PrepOptimization::chunked ? (device_partition ? "gpusort-chunked+device" : "gpusort-chunked") :
              compressed ? "compressed" : (indexed ? "indexed" : "sort"))
          << ',' << index_build << ',' << rank_cache_build << ',' << resident_upload << ',' << resident_bytes << ',';
  if (hybrid) summary << hybrid_threshold;
  summary << ',';
  if (hybrid_partition) summary << partition_threshold;
  summary << ',';
  if (hybrid) summary << (hybrid_api ? "api" : "chunked");
  summary << ',' << data_setup << '\n';
  tree_out << "tree,nodes,grow_ms\n";
  for (std::size_t i = 0; i < trees.size(); ++i) {
    tree_out << i << ',' << trees[i].nodes << ',' << trees[i].ms << '\n';
  }
  level_out << "tree,depth,ready,searched,packed_occurrences,min_node_samples,max_node_samples,prepare_ms,search_ms,"
            << "verification_ms,apply_ms,level_ms,allocation_ms,h2d_ms,kernel_wait_ms,kernel_event_ms,d2h_ms,h2d_bytes,d2h_bytes,"
            "gather_ms,sort_ms,index_count_ms,pack_ms,sorted_features,indexed_features,histogram_values,gpu_sort_ms,gpu_partition_ms,"
            "data_level_nodes,data_level_partitions,data_level_api_calls,data_level_api_ms\n";
  for (const auto& l : levels) {
    const auto& d = l.device;
    level_out << l.tree << ',' << l.depth << ',' << l.ready << ',' << l.searched << ',' << l.packed << ','
              << l.min_samples << ',' << l.max_samples << ',' << l.prepare << ',' << l.search << ',' << l.verify << ','
              << l.apply << ',' << l.total << ',' << d.allocation << ',' << d.upload << ',' << d.kernel_wait << ','
              << d.kernel_event << ',' << d.download << ',' << d.upload_bytes << ',' << d.download_bytes << ','
              << l.preparation.gather << ',' << l.preparation.sort << ',' << l.preparation.index << ','
              << l.preparation.pack << ',' << l.preparation.sorted_features << ',' << l.preparation.indexed_features << ',' << l.histogram_values
              << ',' << d.gpu_sort << ',' << d.partition << ',' << l.data_level_nodes << ',' << d.data_level_partitions
              << ',' << d.data_level_calls << ',' << d.data_level_search << '\n';
  }
  node_out << "tree,depth,node,samples,batch_size,data_level\n";
  for (const auto& node : nodes) {
    node_out << node.tree << ',' << node.depth << ',' << node.id << ',' << node.samples << ',' << node.batch_size << ','
             << node.data_level << '\n';
  }
  if (profile_cardinality) {
    std::array<SortBucket, 25> buckets{};
    for (const auto& level : levels) {
      for (std::size_t i = 0; i < buckets.size(); ++i) {
        buckets[i].features += level.preparation.sorting[i].features;
        buckets[i].ms += level.preparation.sorting[i].ms;
      }
    }
    std::ofstream cardinality(profile + ".cardinality.csv");
    cardinality << "min_node_samples,min_global_distinct_values,sorted_candidates,gather_sort_pack_ms\n";
    for (std::size_t i = 0; i < buckets.size(); ++i) {
      if (buckets[i].features) {
        cardinality << node_size_edges[i / 5] << ',' << cardinality_edges[i % 5] << ','
                    << buckets[i].features << ',' << buckets[i].ms << '\n';
      }
    }
    if (!cardinality.flush()) {
      throw std::runtime_error("Could not write cardinality profile: " + profile);
    }
  }
  if (!summary.flush() || !tree_out.flush() || !level_out.flush() || !node_out.flush()) {
    throw std::runtime_error("Could not write node-level profile: " + profile);
  }
}

} // namespace node_level
} // namespace ranger
