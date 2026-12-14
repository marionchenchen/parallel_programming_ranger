// Hybrid split search: routes every node of a level to one of two teammates' APIs.
//   samples >  T : data-level, pp::CudaSplitter  (cpp_version/data_level, one node per call, many blocks)
//   samples <= T : node-level, node_level::Backend (cpp_version/node_level, one batch per level, one block per node)
// RangerBatch.cpp applies T and marks the data-level nodes with Node::chunked.
#pragma once

#include "SplitBackend.h"

#include <memory>

namespace ranger {
namespace hybrid {

// Takes over the node-level CUDA backend, which keeps the samples on the GPU and partitions them.
std::unique_ptr<node_level::Backend> makeHybridBackend(std::unique_ptr<node_level::Backend> node_api);

} // namespace hybrid
} // namespace ranger
