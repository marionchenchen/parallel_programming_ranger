#include "pp/split.hpp"
#include <stdexcept>
namespace pp {
struct CudaSplitter::Impl {};
bool cuda_available(std::string& reason) {reason = "compiled with PP_ENABLE_CUDA=OFF"; return false;}
CudaSplitter::CudaSplitter(const Dataset&, bool) {throw std::runtime_error("CUDA backend was not built");}
CudaSplitter::~CudaSplitter() = default;
Split CudaSplitter::split(const Node&) {throw std::runtime_error("CUDA backend was not built");}
std::vector<Index> CudaSplitter::class_counts(const Node&) {throw std::runtime_error("CUDA backend was not built");}
Timings CudaSplitter::timings() const {throw std::runtime_error("CUDA backend was not built");}
}
