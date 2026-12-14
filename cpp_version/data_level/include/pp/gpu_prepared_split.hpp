#pragma once
#include "pp/split.hpp"
#include <utility>

namespace pp {
// Experimental all-four backend with GPU rank encoding and resident node IDs.
// Features remain a small host list; all node operations execute serially.
class GpuPreparedSplitter {
 public:
  class DeviceNode {
   public:
    DeviceNode() = default;
    std::size_t size() const;
   private:
    struct Storage;
    std::shared_ptr<Storage> storage_;
    friend class GpuPreparedSplitter;
  };
  explicit GpuPreparedSplitter(const Dataset&, bool profile = false);
  ~GpuPreparedSplitter();
  GpuPreparedSplitter(const GpuPreparedSplitter&) = delete;
  GpuPreparedSplitter& operator=(const GpuPreparedSplitter&) = delete;
  // Upload/validate once, preserving bootstrap multiplicity and ordering.
  DeviceNode upload_node(const std::vector<Index>&);
  Split split(const DeviceNode&, const std::vector<Index>& features, Index min_leaf = 1);
  // Stable partition on GPU; returned child IDs do not pass through the CPU.
  std::pair<DeviceNode, DeviceNode> partition(const DeviceNode&, const Split&);
  std::vector<Index> download_node(const DeviceNode&); // diagnostic only
  Split split(const Node&); // includes upload and GPU ID validation on each call
  std::vector<Index> class_counts(const Node&);
  Timings timings() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
