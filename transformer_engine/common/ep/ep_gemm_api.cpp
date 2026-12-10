/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/ep_gemm.h>

#include "../util/logging.h"

#if defined(NVTE_WITH_NCCL_EP)

#include <cuda_runtime.h>
#include <tvm/ffi/error.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../cast/mxfp8/requantize_mxfp8_cutedsl.cuh"
#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/tensor_utils.h"
#include "ep_backend.h"
#include "ep_gemm_config.h"
#include "ep_gemm_utils.h"
#include "ep_overlap_workspace.h"

namespace ep = transformer_engine::ep;

namespace {

constexpr size_t kWorkspaceAlign = 128;
constexpr int kBf16DispatchReservedSms = 32;
// What a missing CuTeDSL kernel needs.
constexpr const char* kCutedslNeeds =
    "needs NVTE_MOE_OVERLAP=1, nvidia-cudnn-frontend 1.35.0 or newer with the EP grouped GEMM "
    "kernels, and SM 10.0, 10.3 or 10.7";
using ep::check_expert_token_offsets;
using ep::check_mxfp8_dims;
using ep::kClusterSize;
using ep::kRowsPerTile;
using ep::kTileN;
using ep::overlap_scaling_mode;
using transformer_engine::check_mxfp8;
using transformer_engine::check_vector;
using transformer_engine::DLTensorWrapper;
using transformer_engine::is_mxfp8;
using transformer_engine::wrap_columnwise;
using transformer_engine::wrap_raw;
using transformer_engine::wrap_rowwise;
using transformer_engine::wrap_scales;

size_t align_up(size_t value) {
  return (value + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

// Whether `weight` or `weight_grad` carries a discrete int64[num_local_experts] device pointer
// table instead of a dense 3D [num_local_experts, m, n] tensor.
bool is_discrete_ptrs(NVTETensor t) {
  if (t == nullptr) return false;
  const NVTEShape shape = nvte_tensor_shape(t);
  return shape.ndim == 1 && nvte_tensor_type(t) == kNVTEInt64;
}

bool is_discrete_weight(NVTETensor weight, bool mxfp8, bool columnwise) {
  const NVTEBasicTensor meta =
      nvte_get_tensor_param(weight, (mxfp8 && columnwise) ? kNVTEColumnwiseData : kNVTERowwiseData);
  return meta.shape.ndim == 1 && meta.dtype == kNVTEInt64;
}

// Wrap a discrete int64[num_experts] device pointer table stored in a tensor's rowwise or
// columnwise data or scale_inv slot.
DLTensorWrapper wrap_ptrs(NVTETensor t, NVTETensorParam param, size_t num_experts,
                          const char* name) {
  const NVTEBasicTensor data = nvte_get_tensor_param(t, param);
  NVTE_CHECK(data.data_ptr != nullptr && data.dtype == kNVTEInt64 && data.shape.ndim == 1 &&
                 data.shape.data[0] == num_experts,
             name, " must be a 1D int64[", num_experts, "] device pointer table");
  return wrap_raw(data.data_ptr, kNVTEInt64, num_experts);
}

// Logical output dtype of a discrete weight_grad pointer table: carried on kNVTEColumnwiseData
// (data_ptr unused, dtype = kNVTEBFloat16 or kNVTEFloat32).
NVTEDType discrete_wgrad_dtype(NVTETensor t) {
  const NVTEBasicTensor meta = nvte_get_tensor_param(t, kNVTEColumnwiseData);
  NVTE_CHECK(meta.dtype == kNVTEBFloat16 || meta.dtype == kNVTEFloat32,
             "discrete weight_grad must carry output dtype (bfloat16 or float32)");
  return meta.dtype;
}

void check_discrete_weight(NVTETensor weight, bool mxfp8, bool columnwise, size_t num_experts,
                           const char* name) {
  const NVTEBasicTensor data =
      nvte_get_tensor_param(weight, columnwise ? kNVTEColumnwiseData : kNVTERowwiseData);
  NVTE_CHECK(data.data_ptr != nullptr && data.dtype == kNVTEInt64 && data.shape.ndim == 1 &&
                 data.shape.data[0] == num_experts,
             name, " discrete data pointers must be int64[", num_experts, "]");
  if (mxfp8) {
    NVTE_CHECK(is_mxfp8(weight), name, " must have MXFP8 scaling mode");
    const NVTEBasicTensor scales =
        nvte_get_tensor_param(weight, columnwise ? kNVTEColumnwiseScaleInv : kNVTERowwiseScaleInv);
    NVTE_CHECK(scales.data_ptr != nullptr && scales.dtype == kNVTEInt64 && scales.shape.ndim == 1 &&
                   scales.shape.data[0] == num_experts,
               name, " discrete scale pointers must be int64[", num_experts, "]");
  }
}

// Hidden columns per combine flag: configured (or NVTE_EP_OVERLAP_COMBINE_CHUNK_COLS), else one
// NCCL EP push tile (1024 bfloat16 elements or the row when shorter).
size_t combine_chunk(size_t n, int configured) {
  NVTE_CHECK(n % kTileN == 0, "output columns (", n, ") must be a multiple of ", kTileN);
  static const size_t env_chunk =
      transformer_engine::getenv<size_t>("NVTE_EP_OVERLAP_COMBINE_CHUNK_COLS");
  const size_t chunk = env_chunk > 0 ? env_chunk : (configured > 0 ? static_cast<size_t>(configured) : 0);
  if (chunk == 0) return std::min<size_t>(n, 1024);
  NVTE_CHECK(chunk >= kTileN && chunk % kTileN == 0, "combine_chunk_hidden (", chunk,
             ") must be a multiple of ", kTileN, " and at least ", kTileN);
  NVTE_CHECK(chunk <= n, "combine_chunk_hidden (", chunk,
             ") must not exceed the hidden dimension (", n, ")");
  return chunk;
}

// SMs an entry point's GEMMs leave to other work (e.g. a caller's shared expert beside a
// communication-bound call, or the receive quantizer of a BF16 dispatch):
// NVTE_EP_OVERLAP_RESERVE_SMS_{DISPATCH_FWD,COMBINE_FWD,DISPATCH_BWD,COMBINE_BWD}.
// Unset: kBf16DispatchReservedSms for a BF16 dispatch, 0 otherwise.
int reserved_sms(int NVTEEpSmConfig::*comm_sms, bool bf16_dispatch) {
  const auto read = [](const char* name) -> std::optional<int> {
    if (std::getenv(name) == nullptr) return std::nullopt;
    return transformer_engine::getenv<int>(name);
  };
  static const std::optional<int> dispatch_fwd = read("NVTE_EP_OVERLAP_RESERVE_SMS_DISPATCH_FWD");
  static const std::optional<int> combine_fwd = read("NVTE_EP_OVERLAP_RESERVE_SMS_COMBINE_FWD");
  static const std::optional<int> dispatch_bwd = read("NVTE_EP_OVERLAP_RESERVE_SMS_DISPATCH_BWD");
  static const std::optional<int> combine_bwd = read("NVTE_EP_OVERLAP_RESERVE_SMS_COMBINE_BWD");
  const std::optional<int>& set = comm_sms == &NVTEEpSmConfig::dispatch_fwd_num_sms ? dispatch_fwd
                                  : comm_sms == &NVTEEpSmConfig::combine_fwd_num_sms ? combine_fwd
                                  : comm_sms == &NVTEEpSmConfig::dispatch_bwd_num_sms
                                      ? dispatch_bwd
                                      : combine_bwd;
  return set.value_or(bf16_dispatch ? kBf16DispatchReservedSms : 0);
}

// Group and layer state checked by every entry point.
struct EpGemmContext {
  ep::EPBackend& backend;
  const NVTEEpGroupConfig& group;
  NVTEEpLayerConfig layer_cfg;
  int num_clusters;
  int all_clusters;  // clusters of every SM the call may use (all but the reserved ones)
  // max_recv_tokens_per_rank == 0: the caller sized the recv buffers with nvte_ep_prepare.
  bool eager;

  size_t alignment() const { return layer_cfg.dispatch_output_per_expert_alignment; }
  // Rows the dispatch writes per readiness flag and the GEMM waits on.
  size_t signal_unit_tokens() const { return alignment(); }
};

// comm_sms: the group's SM count of the NCCL EP call that the entry point overlaps; the GEMM runs
// on the other SMs, less any reserved SMs.
EpGemmContext make_context(const NVTEEpLayerConfig* layer_cfg, int NVTEEpSmConfig::*comm_sms,
                           bool bf16_dispatch = false) {
  const NVTEEpLayerConfig cfg = ep::normalize_layer_config(layer_cfg);
  const size_t alignment = cfg.dispatch_output_per_expert_alignment;
  NVTE_CHECK(alignment == kRowsPerTile, "dispatch_output_per_expert_alignment must be ",
             kRowsPerTile, " for the overlapped ops, got ", alignment);
  ep::EPBackend& backend = ep::EPBackend::get();
  const NVTEEpGroupConfig& group = backend.group_config();
  NVTE_CHECK(group.num_comm_sms > 0, "the overlapped ops need an explicit num_comm_sms");
  NVTE_CHECK(!group.zero_copy, "the overlapped ops do not support zero-copy");
  // These variables would change the NCCL EP SM counts but not the GEMMs' share.
  for (const char* name : {"NCCL_EP_COMM_SMS", "NCCL_EP_DISPATCH_SMS", "NCCL_EP_COMBINE_SMS",
                           "NCCL_EP_DISPATCH_BWD_SMS", "NCCL_EP_COMBINE_BWD_SMS"}) {
    NVTE_CHECK(std::getenv(name) == nullptr,
               "the overlapped ops split the SMs by the ep_bootstrap "
               "counts; unset ",
               name);
  }
  const int sm_count = transformer_engine::cuda::sm_count();
  const int comm_sms_count = group.sm_config.*comm_sms;
  NVTE_CHECK(sm_count - comm_sms_count >= static_cast<int>(kClusterSize), "fewer than ",
             kClusterSize, " SMs left beside the ", comm_sms_count, " communication SMs");
  // The GEMM tails take the clusters of every SM.
  const int max_clusters =
      transformer_engine::cuda::max_active_clusters(static_cast<int>(kClusterSize));
  NVTE_CHECK(max_clusters == sm_count / static_cast<int>(kClusterSize), "the device runs ",
             max_clusters, " clusters of ", kClusterSize, " SMs at once, not ", sm_count, " / ",
             kClusterSize);
  const int dispatch_chunk = group.overlap_config.dispatch_chunk_tokens;
  NVTE_CHECK(dispatch_chunk == 0 || static_cast<size_t>(dispatch_chunk) == alignment,
             "dispatch_chunk_tokens (", dispatch_chunk,
             ") is not supported yet: set it to the alignment (", alignment,
             ") or leave it 0 until the dispatch kernel supports coarser granularity");
  const int reserved = reserved_sms(comm_sms, bf16_dispatch);
  NVTE_CHECK(reserved >= 0 &&
                 sm_count - comm_sms_count - reserved >= static_cast<int>(kClusterSize),
             "fewer than ", kClusterSize, " SMs left beside ", comm_sms_count,
             " communication SMs and ", reserved, " reserved SMs");
  EpGemmContext ctx{backend,
                    group,
                    cfg,
                    (sm_count - comm_sms_count - reserved) / static_cast<int>(kClusterSize),
                    (sm_count - reserved) / static_cast<int>(kClusterSize),
                    group.max_recv_tokens_per_rank == 0};
  return ctx;
}

// Clusters of a BF16 dispatch's GEMM tail: every SM's, including those freed by the receive
// quantizer once every slot is quantized.
int bf16_wire_tail_clusters(const EpGemmContext& ctx) {
  static const bool all_sms =
      transformer_engine::getenv<bool>("NVTE_EP_OVERLAP_BF16_TAIL_ALL_SMS", true);
  return all_sms ? transformer_engine::cuda::sm_count() / static_cast<int>(kClusterSize)
                 : ctx.all_clusters;
}

// A 2D tensor of the given shape.
void check_2d(const NVTETensor t, size_t rows, size_t cols, const char* name) {
  const NVTEShape shape = nvte_tensor_shape(t);
  NVTE_CHECK(shape.ndim == 2 && shape.data[0] == rows && shape.data[1] == cols, name, " must be [",
             rows, ", ", cols, "]");
}

// Rows: the group capacity, or any multiple of the flag rows in eager mode.
void check_rows(const EpGemmContext& ctx, size_t rows, const char* name) {
  NVTE_CHECK(rows % ctx.signal_unit_tokens() == 0, name, " rows (", rows,
             ") must be a multiple of ", ctx.signal_unit_tokens());
  NVTE_CHECK(ctx.eager || rows == static_cast<size_t>(ctx.group.max_recv_tokens_per_rank), name,
             " has ", rows, " rows, max_recv_tokens_per_rank is ",
             ctx.group.max_recv_tokens_per_rank);
}

// Whether the forward dispatch counts the routing and writes the expert layout itself.
bool dispatch_writes_layout(const EpGemmContext& ctx, size_t num_local_experts) {
  return !ctx.eager && !ctx.group.drop_on_overflow && num_local_experts <= 65536 / 32;
}

// The forward combine_gemm GEMM of [rows, k] inputs and n output columns.
ep::EpCombineGemmConfig combine_fwd_config(const EpGemmContext& ctx, size_t rows, size_t k,
                                           size_t n, size_t num_experts,
                                           NVTEScalingMode scaling_mode,
                                           bool discrete_weight = false) {
  return ep::EpCombineGemmConfig{rows,
                                 k,
                                 n,
                                 num_experts,
                                 ctx.num_clusters,
                                 combine_chunk(n, ctx.group.overlap_config.combine_chunk_hidden),
                                 true,
                                 false,
                                 scaling_mode,
                                 ctx.alignment(),
                                 ctx.all_clusters,
                                 discrete_weight,
                                 false};
}

// The forward dispatch_gemm GEMM of [rows, hidden] tokens and n output columns.
ep::EpDispatchGemmConfig dispatch_fwd_config(const EpGemmContext& ctx, size_t rows, size_t hidden,
                                             size_t n, size_t num_experts,
                                             NVTEScalingMode scaling_mode,
                                             bool discrete_weight = false) {
  ep::EpDispatchGemmConfig config{
      rows,         hidden,           n,
      num_experts,  ctx.num_clusters, false,
      scaling_mode, ctx.alignment(),  dispatch_writes_layout(ctx, num_experts)};
  config.glu_gate_then_up = ctx.layer_cfg.glu_gate_then_up != 0;
  config.discrete_weight = discrete_weight;
  return config;
}

// The backward combine_gemm GEMM: the data gradient of [rows, hidden] inputs and ffn output
// columns. The routing-weight gradient is summed in a fixed order unless atomics are allowed.
ep::EpDispatchGemmConfig combine_bwd_config(const EpGemmContext& ctx, size_t rows, size_t hidden,
                                            size_t ffn, size_t num_experts,
                                            NVTEScalingMode scaling_mode,
                                            bool discrete_weight = false) {
  ep::EpDispatchGemmConfig config{
      rows, hidden, ffn, num_experts, ctx.num_clusters, true, scaling_mode, ctx.alignment()};
  config.deterministic = ctx.layer_cfg.allow_nondeterministic == 0;
  config.glu_gate_then_up = ctx.layer_cfg.glu_gate_then_up != 0;
  config.discrete_weight = discrete_weight;
  return config;
}

bool env_unsignaled_bwd_combine() {
  static const bool v =
      transformer_engine::getenv<bool>("NVTE_EP_OVERLAP_UNSIGNALED_BWD_COMBINE", false);
  return v;
}

// When the dispatch backward starts behind the weight gradient's base (or unsignaled bwd combine
// is forced across LSA teams), the GEMM publishes nothing and runs in the stock tile order.
bool dispatch_bwd_plain(const EpGemmContext& ctx, bool with_wgrad) {
  return (with_wgrad && ctx.num_clusters > 0) || env_unsignaled_bwd_combine();
}

// Where the forward dispatch writes the layout (or unsignaled bwd combine is requested), a dispatch
// backward runs unsignaled: NCCL EP launches its push as the programmatic dependent of the wgrad
// base (or after a stream-ordering memset when no wgrad runs).
bool dispatch_bwd_unsignaled(const EpGemmContext& ctx, bool with_wgrad, size_t num_experts) {
  return env_unsignaled_bwd_combine() ||
         (dispatch_bwd_plain(ctx, with_wgrad) && dispatch_writes_layout(ctx, num_experts));
}

// The backward dispatch_gemm GEMM of [rows, k] inputs and hidden output columns; plain, it runs
// alone on every SM.
ep::EpCombineGemmConfig dispatch_bwd_config(const EpGemmContext& ctx, size_t rows, size_t k,
                                            size_t hidden, size_t num_experts,
                                            NVTEScalingMode scaling_mode, bool with_wgrad,
                                            bool discrete_weight = false) {
  const bool plain = dispatch_bwd_plain(ctx, with_wgrad);
  const size_t chunk = combine_chunk(hidden, ctx.group.overlap_config.combine_chunk_hidden);
  return ep::EpCombineGemmConfig{rows,
                                 k,
                                 hidden,
                                 num_experts,
                                 plain ? ctx.all_clusters : ctx.num_clusters,
                                 plain ? 0 : chunk,
                                 !plain,
                                 true,
                                 scaling_mode,
                                 ctx.alignment(),
                                 0,
                                 discrete_weight,
                                 false};
}

// Words of the receive quantizer's flags buffer: dispatch flags [slots] + done counts [slots].
size_t quant_flag_words(size_t rows, size_t slot_rows) { return 2 * (rows / slot_rows); }

// Which optional slices the per-call scratch holds, and their sizes.
struct ScratchSpec {
  size_t num_experts;
  size_t rows;
  size_t wgrad_bytes = 0;        // weight-gradient workspace(s), empty when no weight gradient
  size_t dprob_slots_bytes = 0;  // [rows, slots per row] float32 of a deterministic gradient
  size_t chunk_flag_words = 0;   // int32 chunk flags of a combine the GEMM does not publish
  size_t quant_flag_words = 0;   // int32 dispatch flags + done counts for BF16 receive quantizer
};

// Byte offsets of the per-call scratch in the caller's workspace, after the GEMM's own bytes.
struct ScratchLayout {
  size_t ones;             // [max(num_experts, rows)] float32 of 1
  size_t requant_offsets;  // [num_experts + 1] int64 element offsets of the MXFP8 requant tensor
  size_t wgrad;
  size_t dprob_slots;
  size_t chunk_flags;
  size_t quant_flags;
  size_t order_word;       // single int32 word for CUDA-graph-safe stream ordering when needed
  size_t total;            // end offset: the bytes the caller must provide
};

ScratchLayout scratch_layout(size_t gemm_bytes, const ScratchSpec& spec) {
  ScratchLayout l;
  l.ones = align_up(gemm_bytes);
  l.requant_offsets = l.ones + align_up(sizeof(float) * std::max(spec.num_experts, spec.rows));
  l.wgrad = l.requant_offsets + align_up(sizeof(int64_t) * (spec.num_experts + 1));
  l.dprob_slots = l.wgrad + align_up(spec.wgrad_bytes);
  l.chunk_flags = l.dprob_slots + align_up(spec.dprob_slots_bytes);
  l.quant_flags = l.chunk_flags + align_up(sizeof(int32_t) * spec.chunk_flag_words);
  l.order_word = l.quant_flags + align_up(sizeof(int32_t) * spec.quant_flag_words);
  l.total = l.order_word + align_up(sizeof(int32_t));
  return l;
}

// Pointers into the workspace slices, and the initialization of the words a call reads.
struct GemmScratch {
  uint8_t* base;
  uint8_t* wgrad = nullptr;
  int64_t* expert_offsets = nullptr;  // [num_experts + 1]
  float* ones = nullptr;              // [max(num_experts, rows)]
  float* dprob_slots = nullptr;       // [rows * slots per row]
  int64_t* requant_offsets = nullptr; // [num_experts + 1]
  int32_t* signal = nullptr;          // [signal_capacity] flags the GEMM waits on or publishes
  int32_t* chunk_flags = nullptr;     // [chunk flag words] chunk flags the GEMM does not publish
  int32_t* quant_flags = nullptr;     // [2 * slots] BF16 receive quantizer flags + done counts
  int32_t* order_word = nullptr;      // single int32 word for stream ordering
  int signal_capacity = 0;
  int num_experts = 0;
  ep::WorkspaceInit init;

  void init_tile_flags(const ep::WorkspaceLayout& layout, size_t num_flags) {
    signal = reinterpret_cast<int32_t*>(base + layout.signal);
    signal_capacity = static_cast<int>(num_flags);
    init.fill_words(base + layout.counter, 1, ep::kFillZero);
    init.fill_words(signal, signal_capacity, ep::kFillMinusOne);
    init.fill_bytes(base + layout.state, layout.total_bytes - layout.state, ep::kFillZero);
  }

  void init_chunk_flags(const ep::WorkspaceLayout& layout, size_t num_chunks) {
    signal = reinterpret_cast<int32_t*>(base + layout.signal);
    signal_capacity = static_cast<int>(num_chunks);
    // Only reset scheduler words after any prebuilt TMA descriptors? No: init_workspace runs
    // BEFORE descriptors_only, so zeroing [0, layout.signal) here is safe and clean.
    init.fill_bytes(base, layout.signal, ep::kFillZero);
    init.fill_words(signal, signal_capacity, ep::kFillMinusOne);
  }

  void init_ready_chunk_flags(const ep::WorkspaceLayout& layout, size_t num_chunks) {
    signal = chunk_flags;
    signal_capacity = static_cast<int>(num_chunks);
    init.fill_bytes(base, layout.total_bytes, ep::kFillZero);
    if (num_chunks > 0) {
      init.fill_iota(chunk_flags, signal_capacity);
    }
  }

  void init_quant_flags(size_t words) {
    init.fill_words(quant_flags, static_cast<int>(words), ep::kFillMinusOne);
  }

  void bind_expert_offsets(NVTETensor expert_token_offsets) {
    expert_offsets = static_cast<int64_t*>(nvte_tensor_data(expert_token_offsets));
    init.expert_offsets = expert_offsets;
    init.num_experts = num_experts;
  }

  void unset_expert_offsets() {
    init.fill_bytes(expert_offsets, sizeof(int64_t) * (num_experts + 1), ep::kFillMinusOne);
  }

  void init_wgrad_counter(const ep::WorkspaceLayout& wgrad_layout, uint8_t* wgrad_base = nullptr) {
    uint8_t* const ptr = wgrad_base != nullptr ? wgrad_base : wgrad;
    init.fill_words(ptr + wgrad_layout.counter, 1, ep::kFillZero);
  }

  void init_requant_offsets(size_t cols) {
    init.requant_offsets = requant_offsets;
    init.requant_cols = static_cast<int64_t>(cols);
  }
};

GemmScratch claim_scratch(uint8_t* base, size_t workspace_bytes, size_t gemm_bytes,
                          const ScratchSpec& spec) {
  const ScratchLayout l = scratch_layout(gemm_bytes, spec);
  NVTE_CHECK(l.total <= workspace_bytes, "the EP overlap workspace needs ", l.total, " bytes, got ",
             workspace_bytes, "; size it with nvte_ep_overlap_workspace_size");
  GemmScratch scratch{base};
  scratch.num_experts = static_cast<int>(spec.num_experts);
  if (spec.wgrad_bytes > 0) {
    scratch.wgrad = base + l.wgrad;
  }
  if (spec.dprob_slots_bytes > 0) {
    scratch.dprob_slots = reinterpret_cast<float*>(base + l.dprob_slots);
  }
  if (spec.chunk_flag_words > 0) {
    scratch.chunk_flags = reinterpret_cast<int32_t*>(base + l.chunk_flags);
  }
  if (spec.quant_flag_words > 0) {
    scratch.quant_flags = reinterpret_cast<int32_t*>(base + l.quant_flags);
  }
  scratch.order_word = reinterpret_cast<int32_t*>(base + l.order_word);
  scratch.ones = reinterpret_cast<float*>(base + l.ones);
  scratch.requant_offsets = reinterpret_cast<int64_t*>(base + l.requant_offsets);
  scratch.init.fill_words(scratch.ones, static_cast<int>(std::max(spec.num_experts, spec.rows)),
                          ep::kFillOne);
  return scratch;
}

std::pair<uint8_t*, size_t> workspace_span(const NVTETensor workspace) {
  NVTE_CHECK(workspace != nullptr, "the EP overlap ops need a workspace tensor");
  void* const ptr = nvte_tensor_data(workspace);
  NVTE_CHECK(ptr != nullptr && nvte_tensor_type(workspace) == kNVTEByte,
             "the EP overlap workspace must be a non-null uint8 tensor");
  NVTE_CHECK(reinterpret_cast<uintptr_t>(ptr) % kWorkspaceAlign == 0,
             "the EP overlap workspace must be ", kWorkspaceAlign, "-byte aligned");
  return {static_cast<uint8_t*>(ptr), nvte_tensor_numel(workspace)};
}

DLTensorWrapper wrap_row_ends(const GemmScratch& scratch) {
  return wrap_raw(scratch.expert_offsets + 1, kNVTEInt64, scratch.num_experts);
}

template <typename Config>
tvm::ffi::Function get_gemm(const Config& config, ep::WorkspaceLayout* layout) {
  auto kernel = config.get_kernel();
  NVTE_CHECK(kernel.has_value(), "the EP grouped GEMM is not available: ", kCutedslNeeds);
  const auto offsets = config.workspace_layout();
  NVTE_CHECK(offsets.has_value(), "cannot query the GEMM workspace layout");
  *layout = *offsets;
  return *kernel;
}

tvm::ffi::Function get_tail_gemm(ep::EpDispatchGemmConfig config, int clusters,
                                 const ep::WorkspaceLayout& layout, const char* name) {
  config.num_clusters = clusters;
  ep::WorkspaceLayout tail_layout;
  const tvm::ffi::Function tail = get_gemm(config, &tail_layout);
  NVTE_CHECK(tail_layout.total_bytes == layout.total_bytes &&
                 tail_layout.counter == layout.counter && tail_layout.signal == layout.signal &&
                 tail_layout.state == layout.state,
             name, " has another workspace layout");
  return tail;
}

struct Wgrad {
  NVTETensor grad;
  NVTETensor x;
  NVTETensor weight_grad;
  ep::EpWgradConfig config;
  ep::WorkspaceLayout layout;
};

std::optional<Wgrad> make_wgrad(const EpGemmContext& ctx, NVTETensor grad, NVTETensor x,
                                NVTETensor weight_grad, bool accumulate, size_t rows,
                                size_t num_experts, NVTEScalingMode scaling_mode,
                                size_t signal_unit_tokens = 0) {
  const bool mxfp8 = transformer_engine::is_mxfp8_scaling(scaling_mode);
  if (weight_grad == nullptr) {
    NVTE_CHECK(x == nullptr, "wgrad_input needs weight_grad");
    return std::nullopt;
  }
  NVTE_CHECK(x != nullptr, "weight_grad needs wgrad_input");
  NVTE_CHECK(rows > 0, "the chained weight gradient needs received rows");
  NVTE_CHECK(nvte_tensor_shape(grad).ndim == 2 && nvte_tensor_shape(x).ndim == 2,
             "wgrad_input and the gradient must be 2D");
  const bool discrete = is_discrete_ptrs(weight_grad);
  size_t m = nvte_tensor_shape(grad).data[1];
  size_t n = nvte_tensor_shape(x).data[1];
  NVTEDType out_type = kNVTEBFloat16;
  if (discrete) {
    const NVTEShape shape = nvte_tensor_shape(weight_grad);
    NVTE_CHECK(shape.ndim == 1 && shape.data[0] == num_experts,
               "discrete weight_grad must be int64[num_local_experts]");
    out_type = discrete_wgrad_dtype(weight_grad);
  } else {
    const NVTEShape shape = nvte_tensor_shape(weight_grad);
    NVTE_CHECK(shape.ndim == 3 && shape.data[0] == num_experts,
               "weight_grad must be [num_local_experts, m, n]");
    NVTE_CHECK(reinterpret_cast<uintptr_t>(nvte_tensor_data(weight_grad)) % 16 == 0,
               "weight_grad must be 16-byte aligned");
    NVTE_CHECK(shape.data[1] == m && shape.data[2] == n,
               "weight_grad must be [num_local_experts, ", m, ", ", n, "]");
    out_type = nvte_tensor_type(weight_grad);
  }
  NVTE_CHECK(nvte_tensor_shape(x).data[0] == rows, "wgrad_input must be [recv_capacity, n]");
  if (mxfp8) {
    check_mxfp8(x, true, "wgrad_input");
    const auto check_columnwise = [rows](NVTETensor t, size_t cols, const char* name) {
      const NVTEBasicTensor data = nvte_get_tensor_param(t, kNVTEColumnwiseData);
      const NVTEBasicTensor scales = nvte_get_tensor_param(t, kNVTEColumnwiseScaleInv);
      size_t scale_count = 1;
      for (size_t i = 0; i < scales.shape.ndim; ++i) {
        scale_count *= scales.shape.data[i];
      }
      NVTE_CHECK(data.data_ptr != nullptr && scales.data_ptr != nullptr,
                 "the MXFP8 weight gradient needs columnwise ", name, " data and scales");
      NVTE_CHECK(data.shape.ndim == 2 && data.shape.data[0] == rows && data.shape.data[1] == cols,
                 "the columnwise MXFP8 ", name, " must be [", rows, ", ", cols, "]");
      NVTE_CHECK(scale_count == rows * cols / 32, "the columnwise MXFP8 ", name, " needs ",
                 rows * cols / 32, " scales, got ", scale_count);
    };
    check_columnwise(grad, m, "gradient");
    check_columnwise(x, n, "wgrad_input");
  } else {
    NVTE_CHECK(nvte_tensor_type(x) == kNVTEBFloat16, "wgrad_input must be bfloat16");
  }
  NVTE_CHECK(out_type == kNVTEBFloat16 || out_type == kNVTEFloat32,
             "weight_grad must be bfloat16 or float32");
  const size_t routed_tokens =
      static_cast<size_t>(ctx.group.max_tokens_per_rank) * ctx.layer_cfg.top_k;
  Wgrad wgrad{grad,
              x,
              weight_grad,
              {rows, m, n, num_experts, 1, out_type == kNVTEFloat32, accumulate, false,
               signal_unit_tokens, scaling_mode, ctx.alignment(), routed_tokens, discrete, false},
              {}};
  const auto layout = wgrad.config.workspace_layout();
  NVTE_CHECK(layout.has_value(), "cannot query the weight-gradient workspace layout");
  wgrad.layout = *layout;
  return wgrad;
}

bool needs_descriptors(const Wgrad& wgrad) {
  return (wgrad.config.discrete_weight || wgrad.config.is_mxfp8()) &&
         wgrad.config.reads_descriptors();
}

// Where the deferred second weight gradient runs: NVTE_EP_OVERLAP_BWD_WGRAD2_ORDER.
enum class Wgrad2Order { kSplit, kBefore, kAfter };
Wgrad2Order second_wgrad_order() {
  static const Wgrad2Order order = [] {
    const std::string value =
        transformer_engine::getenv<std::string>("NVTE_EP_OVERLAP_BWD_WGRAD2_ORDER");
    if (value.empty() || value == "split") return Wgrad2Order::kSplit;
    if (value == "before") return Wgrad2Order::kBefore;
    NVTE_CHECK(value == "after", "NVTE_EP_OVERLAP_BWD_WGRAD2_ORDER must be split, before or after");
    return Wgrad2Order::kAfter;
  }();
  return order;
}

int second_wgrad_clusters(int clusters, const Wgrad& first, const Wgrad& second) {
  static const int requested =
      transformer_engine::getenv<int>("NVTE_EP_OVERLAP_BWD_WGRAD2_CLUSTERS");
  const double first_size = static_cast<double>(first.config.m) * first.config.n;
  const double second_size = static_cast<double>(second.config.m) * second.config.n;
  const double proportional = clusters * second_size / (first_size + second_size);
  const int share = requested > 0 ? requested : static_cast<int>(proportional + 0.5);
  return std::clamp(share, 1, clusters - 1);
}

void launch_wgrad(const Wgrad& wgrad, const GemmScratch& scratch, int num_clusters,
                  bool wait_primary_at_start, size_t signal_unit_tokens, cudaStream_t stream,
                  bool descriptors_only = false) {
  if (num_clusters <= 0) {
    return;
  }
  ep::EpWgradConfig config = wgrad.config;
  config.num_clusters = num_clusters;
  config.wait_primary_at_start = wait_primary_at_start;
  config.signal_unit_tokens = signal_unit_tokens;
  config.descriptors_only = descriptors_only;
  ep::WorkspaceLayout layout;
  const tvm::ffi::Function gemm = get_gemm(config, &layout);
  NVTE_CHECK(
      layout.total_bytes <= wgrad.layout.total_bytes && layout.counter == wgrad.layout.counter,
      "weight-gradient launches must share one workspace and tile counter");
  auto out = config.discrete_weight
                 ? wrap_ptrs(wgrad.weight_grad, kNVTERowwiseData, config.num_experts, "weight_grad")
                 : wrap_rowwise(wgrad.weight_grad, false);
  auto row_ends = wrap_row_ends(scratch);
  auto ws = wrap_raw(scratch.wgrad, kNVTEByte, layout.total_bytes);
  auto counter = wrap_raw(scratch.wgrad + layout.counter, kNVTEInt32, 1);
  if (config.is_mxfp8()) {
    auto grad = wrap_columnwise(wgrad.grad, true);
    auto x = wrap_columnwise(wgrad.x, true);
    auto grad_scales = wrap_scales(wgrad.grad, true, config.rows, config.m);
    auto x_scales = wrap_scales(wgrad.x, true, config.rows, config.n);
    gemm(&grad, &x, &grad_scales, &x_scales, &out, &row_ends, &ws, &counter,
         static_cast<void*>(stream));
    return;
  }
  auto grad = wrap_rowwise(wgrad.grad, true);
  auto x = wrap_rowwise(wgrad.x, true);
  if (signal_unit_tokens > 0) {
    auto signal = wrap_raw(scratch.signal, kNVTEInt32, config.rows / signal_unit_tokens);
    gemm(&grad, &x, &out, &row_ends, &ws, &counter, &signal, static_cast<void*>(stream));
    return;
  }
  gemm(&grad, &x, &out, &row_ends, &ws, &counter, static_cast<void*>(stream));
}

void launch_requant(NVTETensor t, const GemmScratch& scratch, size_t rows, size_t cols,
                    size_t num_experts, cudaStream_t stream) {
  using namespace transformer_engine;
  const NVTEBasicTensor row_data{nvte_tensor_data(t), nvte_tensor_type(t), nvte_tensor_shape(t)};
  const NVTEBasicTensor row_sf = nvte_get_tensor_param(t, kNVTERowwiseScaleInv);
  const NVTEBasicTensor col_data = nvte_get_tensor_param(t, kNVTEColumnwiseData);
  const NVTEBasicTensor col_sf = nvte_get_tensor_param(t, kNVTEColumnwiseScaleInv);
  const std::vector<size_t> shape{rows, cols};
  const std::vector<size_t> scale_shape{rows * cols / 32};
  const std::vector<size_t> offset_shape{num_experts + 1};
  GroupedTensorWrapper input(num_experts, shape, NVTE_MXFP8_1D_SCALING);
  input.set_rowwise_data(row_data.data_ptr, static_cast<DType>(row_data.dtype), shape);
  input.set_rowwise_scale_inv(row_sf.data_ptr, DType::kFloat8E8M0, scale_shape);
  input.set_tensor_offsets(scratch.requant_offsets, DType::kInt64, offset_shape);
  GroupedTensorWrapper output(num_experts, shape, NVTE_MXFP8_1D_SCALING);
  output.set_columnwise_data(col_data.data_ptr, static_cast<DType>(col_data.dtype), shape);
  output.set_columnwise_scale_inv(col_sf.data_ptr, DType::kFloat8E8M0, scale_shape);
  output.set_tensor_offsets(scratch.requant_offsets, DType::kInt64, offset_shape);
  output.set_with_gemm_swizzled_scales(true);
  GroupedTensor* const in = convertNVTEGroupedTensorCheck(input.data());
  GroupedTensor* const out = convertNVTEGroupedTensorCheck(output.data());
  const bool ok = cutedsl_backend::mxfp8_requantize_cutedsl(*in, out, nullptr, stream,
                                                            /*force_warp_tile=*/true);
  NVTE_CHECK(ok, "the EP MXFP8 requant is not available: ", kCutedslNeeds);
}

void launch_receive_quantize(NVTETensor received, NVTETensor t, const GemmScratch& scratch,
                             size_t rows, size_t cols, size_t num_experts, size_t slot_rows,
                             int num_ctas, bool columnwise, cudaStream_t stream) {
  const ep::EpQuantizeConfig config{rows, cols, num_experts, slot_rows, num_ctas, columnwise};
  const auto kernel = config.get_kernel();
  NVTE_CHECK(kernel.has_value(), "the EP MXFP8 receive quantizer is not available: ", kCutedslNeeds);
  NVTE_CHECK(static_cast<int>(rows / slot_rows) == scratch.signal_capacity,
             "the receive quantizer publishes one GEMM flag per slot");
  auto x = wrap_rowwise(received, true);
  auto codes = wrap_rowwise(t, true);
  auto scales = wrap_scales(t, false, rows, cols);
  auto row_ends = wrap_row_ends(scratch);
  auto flags = wrap_raw(scratch.quant_flags, kNVTEInt32, quant_flag_words(rows, slot_rows));
  auto ready = wrap_raw(scratch.signal, kNVTEInt32, rows / slot_rows);
  if (columnwise) {
    auto col_codes = wrap_columnwise(t, true);
    auto col_scales = wrap_scales(t, true, rows, cols);
    (*kernel)(&x, &codes, &scales, &col_codes, &col_scales, &row_ends, &flags, &ready,
              static_cast<void*>(stream));
    return;
  }
  (*kernel)(&x, &codes, &scales, &row_ends, &flags, &ready, static_cast<void*>(stream));
}

int check_bf16_wire(const EpGemmContext& ctx, NVTETensor sent, NVTETensor received, size_t rows,
                    size_t cols, int NVTEEpSmConfig::*comm_sms, const char* name) {
  NVTE_CHECK(!ctx.eager, name,
             " (a bfloat16 dispatch into MXFP8 GEMMs) needs a fixed receive capacity");
  NVTE_CHECK(!ctx.group.drop_on_overflow, name,
             " (a bfloat16 dispatch into MXFP8 GEMMs) does not support drop_on_overflow");
  NVTE_CHECK(nvte_tensor_scaling_mode(sent) == NVTE_DELAYED_TENSOR_SCALING &&
                 nvte_tensor_type(sent) == kNVTEBFloat16,
             "the tokens sent into ", name, " must be bfloat16");
  const NVTEShape shape = nvte_tensor_shape(received);
  NVTE_CHECK(nvte_tensor_type(received) == kNVTEBFloat16 && shape.ndim == 2 &&
                 shape.data[0] == rows && shape.data[1] == cols,
             name, " must be bfloat16 [", rows, ", ", cols, "]");
  NVTE_CHECK(cols % 256 == 0, name, " columns (", cols, ") must be a multiple of 256");
  const int sms = reserved_sms(comm_sms, true);
  NVTE_CHECK(sms > 0, name,
             " needs SMs for its receive quantizer: NVTE_EP_OVERLAP_RESERVE_SMS_DISPATCH_FWD "
             "(forward) or NVTE_EP_OVERLAP_RESERVE_SMS_DISPATCH_BWD (backward) must be unset (",
             kBf16DispatchReservedSms, " SMs) or above 0");
  return sms;
}

size_t wgrad_workspace_bytes(const EpGemmContext& ctx, size_t rows, size_t m, size_t n,
                             size_t num_experts, NVTEScalingMode scaling_mode) {
  const size_t routed_tokens =
      static_cast<size_t>(ctx.group.max_tokens_per_rank) * ctx.layer_cfg.top_k;
  const bool discrete_supported = transformer_engine::cuda::sm_arch() != 107;
  size_t bytes = 0;
  std::string skipped;
  for (const bool fp32_out : {false, true}) {
    for (const bool discrete : {false, true}) {
      if (discrete && !discrete_supported) continue;
      const ep::EpWgradConfig config{rows,
                                     m,
                                     n,
                                     num_experts,
                                     1,
                                     fp32_out,
                                     false,
                                     false,
                                     0,
                                     scaling_mode,
                                     ctx.alignment(),
                                     routed_tokens,
                                     discrete,
                                     false};
      try {
        const auto layout = config.workspace_layout();
        if (layout.has_value()) {
          bytes = std::max(bytes, layout->total_bytes);
        } else {
          skipped = "its workspace layout is not available";
        }
      } catch (const tvm::ffi::Error& e) {
        skipped = e.message();
      }
    }
  }
  NVTE_CHECK(bytes > 0, "no EP weight-gradient GEMM supports weight gradients of [", m, ", ", n,
             "]: ", skipped);
  return bytes;
}

template <typename Config>
size_t gemm_workspace_bytes(const Config& config) {
  const auto layout = config.workspace_layout();
  NVTE_CHECK(layout.has_value(), "the EP grouped GEMM is not available: ", kCutedslNeeds);
  return layout->total_bytes;
}

template <typename Config>
size_t max_weight_mode_workspace_bytes(Config config) {
  size_t bytes = gemm_workspace_bytes(config);
  if (transformer_engine::cuda::sm_arch() != 107) {
    config.discrete_weight = true;
    bytes = std::max(bytes, gemm_workspace_bytes(config));
  }
  return bytes;
}

}  // namespace

extern "C" {

size_t nvte_ep_overlap_workspace_size(size_t hidden_dim, size_t ffn_dim, size_t num_local_experts,
                                      size_t recv_capacity, int with_weight_grad, int mxfp8,
                                      const NVTEEpLayerConfig* layer_cfg) {
  NVTE_API_CALL(nvte_ep_overlap_workspace_size);
  using namespace transformer_engine;
  const size_t ne = num_local_experts;
  const size_t rows = recv_capacity;
  const NVTEScalingMode mx = mxfp8 != 0 ? NVTE_MXFP8_1D_SCALING : NVTE_DELAYED_TENSOR_SCALING;
  const bool wg = with_weight_grad != 0;
  size_t need = 0;
  const auto consider = [&](const auto& config, const ScratchSpec& spec) {
    need = std::max(need, scratch_layout(max_weight_mode_workspace_bytes(config), spec).total);
  };

  const auto can_bf16_dispatch = [&](int NVTEEpSmConfig::*comm_sms) {
    if (mxfp8 == 0) return false;
    const NVTEEpGroupConfig& group = ep::EPBackend::get().group_config();
    const int reserved = reserved_sms(comm_sms, true);
    return reserved > 0 &&
           cuda::sm_count() - group.sm_config.*comm_sms - reserved >=
               static_cast<int>(kClusterSize);
  };

  // Forward dispatch: FC1 + GLU, no weight gradient.
  {
    const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::dispatch_fwd_num_sms);
    ScratchSpec spec{ne, rows};
    consider(dispatch_fwd_config(ctx, rows, hidden_dim, 2 * ffn_dim, ne, mx), spec);
    if (can_bf16_dispatch(&NVTEEpSmConfig::dispatch_fwd_num_sms)) {
      const EpGemmContext bf16_ctx =
          make_context(layer_cfg, &NVTEEpSmConfig::dispatch_fwd_num_sms, true);
      spec.quant_flag_words = quant_flag_words(rows, bf16_ctx.signal_unit_tokens());
      consider(dispatch_fwd_config(bf16_ctx, rows, hidden_dim, 2 * ffn_dim, ne, mx), spec);
    }
  }
  // Forward combine: FC2.
  {
    const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::combine_fwd_num_sms);
    consider(combine_fwd_config(ctx, rows, ffn_dim, hidden_dim, ne, mx), {ne, rows});
  }
  // Backward combine: FC2 dgrad + GLU backward, with the FC2 weight gradient [hidden, ffn].
  size_t fc2_wgrad_bytes = 0;
  {
    const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::dispatch_bwd_num_sms);
    ScratchSpec spec{ne, rows};
    fc2_wgrad_bytes = wg ? wgrad_workspace_bytes(ctx, rows, hidden_dim, ffn_dim, ne, mx) : 0;
    spec.wgrad_bytes = fc2_wgrad_bytes;
    const bool bf16_bwd = can_bf16_dispatch(&NVTEEpSmConfig::dispatch_bwd_num_sms);
    if (bf16_bwd) {
      spec.quant_flag_words = quant_flag_words(rows, ctx.signal_unit_tokens());
    }
    auto consider_bwd = [&](const EpGemmContext& c) {
      ep::EpDispatchGemmConfig config = combine_bwd_config(c, rows, hidden_dim, ffn_dim, ne, mx);
      for (const bool deterministic : {false, true}) {
        config.deterministic = deterministic;
        spec.dprob_slots_bytes =
            deterministic ? rows * ep::dprob_slots_per_row(ffn_dim) * sizeof(float) : 0;
        consider(config, spec);
      }
    };
    consider_bwd(ctx);
    if (bf16_bwd) {
      consider_bwd(make_context(layer_cfg, &NVTEEpSmConfig::dispatch_bwd_num_sms, true));
    }
  }
  // Backward dispatch: FC1 dgrad, with FC1 wgrad [2 * ffn, hidden] and optional deferred FC2 wgrad.
  {
    const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::combine_bwd_num_sms);
    const bool plain = dispatch_bwd_plain(ctx, wg);
    const size_t chunk = combine_chunk(hidden_dim, ctx.group.overlap_config.combine_chunk_hidden);
    ScratchSpec spec{ne, rows};
    const size_t fc1_wgrad_bytes =
        wg ? wgrad_workspace_bytes(ctx, rows, 2 * ffn_dim, hidden_dim, ne, mx) : 0;
    spec.wgrad_bytes = wg ? align_up(fc1_wgrad_bytes) + fc2_wgrad_bytes : 0;
    spec.chunk_flag_words =
        plain && !dispatch_bwd_unsignaled(ctx, wg, ne) ? DIVUP(hidden_dim, chunk) : 0;
    consider(dispatch_bwd_config(ctx, rows, 2 * ffn_dim, hidden_dim, ne, mx, wg), spec);
  }
  return need;
}

void nvte_ep_dispatch_gemm_fwd(NVTETensor handle_mem, const NVTETensor topk_idx,
                               const NVTETensor tokens, NVTECommWindow tokens_win,
                               const NVTETensor topk_weights, const NVTETensor weight,
                               NVTETensor recv_tokens, NVTETensor recv_topk_weights,
                               NVTETensor gemm_out, NVTETensor act_out,
                               NVTETensor recv_tokens_per_expert, NVTETensor expert_token_offsets,
                               NVTETensor total_recv_tokens, NVTETensor workspace,
                               NVTE_Activation_Type activation, const NVTEEpLayerConfig* layer_cfg,
                               cudaStream_t stream, NVTETensor recv_tokens_bf16) {
  NVTE_API_CALL(nvte_ep_dispatch_gemm_fwd);
  using namespace transformer_engine;
  NVTE_CHECK(activation == NVTE_Activation_Type::SWIGLU,
             "nvte_ep_dispatch_gemm_fwd supports only the SwiGLU/SiTU-GLU activation");
  const bool bf16_wire = recv_tokens_bf16 != nullptr;
  const EpGemmContext ctx =
      make_context(layer_cfg, &NVTEEpSmConfig::dispatch_fwd_num_sms, bf16_wire);
  checkCuDriverContext(stream);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);

  const NVTEScalingMode scaling_mode = overlap_scaling_mode(bf16_wire ? recv_tokens : tokens);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  NVTE_CHECK(!bf16_wire || mxfp8, "recv_tokens_bf16 needs MXFP8 recv_tokens");
  const bool discrete_weight = is_discrete_weight(weight, mxfp8, false);
  NVTE_CHECK(nvte_tensor_shape(tokens).ndim == 2 && nvte_tensor_shape(recv_tokens).ndim == 2 &&
                 (discrete_weight || nvte_tensor_shape(weight).ndim == 3),
             "tokens and recv_tokens must be 2D and weight [num_local_experts, 2 * ffn_dim, "
             "hidden_dim] or discrete int64[num_local_experts]");
  const size_t rows = nvte_tensor_shape(recv_tokens).data[0];
  const size_t hidden = nvte_tensor_shape(tokens).data[1];
  const size_t num_experts = nvte_tensor_shape(weight).data[0];
  const size_t n =
      discrete_weight ? nvte_tensor_shape(gemm_out).data[1] : nvte_tensor_shape(weight).data[1];
  check_rows(ctx, rows, "recv_tokens");
  NVTE_CHECK((discrete_weight || nvte_tensor_shape(weight).data[2] == hidden) &&
                 nvte_tensor_shape(recv_tokens).data[1] == hidden,
             "weight columns and recv_tokens columns must equal the tokens columns (", hidden, ")");
  NVTE_CHECK(num_experts * ctx.group.ep_size == static_cast<size_t>(ctx.group.num_experts),
             "weight has ", num_experts, " experts, expected num_experts / ep_size = ",
             ctx.group.num_experts / ctx.group.ep_size);
  NVTE_CHECK(n % 2 == 0, "weight rows (", n, ") must be 2 * the act_out columns: GLU");
  check_2d(act_out, rows, n / 2, "act_out");
  check_2d(gemm_out, rows, n, "gemm_out");
  check_expert_token_offsets(expert_token_offsets, num_experts, recv_tokens_per_expert);
  check_vector(recv_topk_weights, rows, kNVTEFloat32, "recv_topk_weights");
  NVTE_CHECK(total_recv_tokens == nullptr || (nvte_tensor_numel(total_recv_tokens) == 1 &&
                                              nvte_tensor_type(total_recv_tokens) == kNVTEInt64),
             "total_recv_tokens must be an int64 tensor of 1 element");
  const int quant_ctas =
      bf16_wire ? check_bf16_wire(ctx, tokens, recv_tokens_bf16, rows, hidden,
                                  &NVTEEpSmConfig::dispatch_fwd_num_sms, "recv_tokens_bf16")
                : 0;
  if (mxfp8) {
    if (!bf16_wire) {
      check_mxfp8(tokens, false, "tokens");
    }
    check_mxfp8(recv_tokens, false, "recv_tokens");
    if (discrete_weight) {
      check_discrete_weight(weight, true, false, num_experts, "weight");
    } else {
      check_mxfp8(weight, true, "weight");
    }
    check_mxfp8(act_out, true, "act_out");
    NVTE_CHECK(nvte_tensor_type(gemm_out) == kNVTEBFloat16, "gemm_out must be bfloat16");
    check_mxfp8_dims(hidden, n / 2);
  } else {
    NVTE_CHECK(nvte_tensor_type(tokens) == kNVTEBFloat16, "tokens must be bfloat16 or MXFP8");
    if (discrete_weight) {
      check_discrete_weight(weight, false, false, num_experts, "weight");
    } else {
      NVTE_CHECK(nvte_tensor_type(weight) == kNVTEBFloat16, "weight must be bfloat16 or MXFP8");
    }
  }

  ep::WorkspaceLayout layout;
  const ep::EpDispatchGemmConfig config =
      dispatch_fwd_config(ctx, rows, hidden, n, num_experts, scaling_mode, discrete_weight);
  const bool device_layout = config.device_layout;
  std::vector<tvm::ffi::Function> gemms{get_gemm(config, &layout)};
  const int tail_clusters =
      (bf16_wire ? bf16_wire_tail_clusters(ctx) : ctx.all_clusters) - ctx.num_clusters;
  if (tail_clusters > 0) {
    gemms.push_back(get_tail_gemm(config, tail_clusters, layout, "the GEMM tail"));
  }
  std::optional<tvm::ffi::Function> desc_gemm;
  if (discrete_weight) {
    ep::EpDispatchGemmConfig desc_cfg = config;
    desc_cfg.descriptors_only = true;
    ep::WorkspaceLayout desc_layout;
    desc_gemm = get_gemm(desc_cfg, &desc_layout);
    NVTE_CHECK(desc_layout.total_bytes == layout.total_bytes &&
                   desc_layout.counter == layout.counter && desc_layout.signal == layout.signal &&
                   desc_layout.state == layout.state,
               "discrete dispatch_fwd descriptors_only has another workspace layout");
  }
  ScratchSpec scratch_spec{num_experts, rows};
  if (bf16_wire) {
    scratch_spec.quant_flag_words = quant_flag_words(rows, ctx.signal_unit_tokens());
  }
  GemmScratch scratch = claim_scratch(ws_base, ws_bytes, layout.total_bytes, scratch_spec);
  scratch.init_tile_flags(layout, rows / ctx.signal_unit_tokens());
  if (bf16_wire) {
    scratch.init_quant_flags(scratch_spec.quant_flag_words);
  }
  scratch.bind_expert_offsets(expert_token_offsets);
  TensorWrapper expert_starts(scratch.expert_offsets, std::vector<size_t>{num_experts},
                              DType::kInt64);

  auto a = wrap_rowwise(recv_tokens, true);
  auto b = discrete_weight ? wrap_ptrs(weight, kNVTERowwiseData, num_experts, "weight")
                           : wrap_rowwise(weight, false);
  auto c = wrap_rowwise(gemm_out, true);
  auto d = wrap_rowwise(act_out, true);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.ones, kNVTEFloat32, num_experts);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  const auto launch_fwd_gemm = [&](const tvm::ffi::Function& fn) {
    if (mxfp8) {
      auto sfb = discrete_weight
                     ? wrap_ptrs(weight, kNVTERowwiseScaleInv, num_experts, "weight scales")
                     : wrap_scales(weight, false, num_experts * n, hidden);
      auto sfa = wrap_scales(recv_tokens, false, rows, hidden);
      auto sfd = wrap_scales(act_out, false, rows, n / 2);
      auto norm_const = wrap_raw(scratch.ones, kNVTEFloat32, 1);
      fn(&a, &b, &sfb, &sfa, &c, &d, &sfd, &row_ends, &alpha, &norm_const, &ws,
         static_cast<void*>(stream));
    } else {
      auto prob = wrap_rowwise(recv_topk_weights, false);
      fn(&a, &b, &c, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
    }
  };

  TensorWrapper signal(bf16_wire ? scratch.quant_flags : scratch.signal,
                       std::vector<size_t>{static_cast<size_t>(scratch.signal_capacity)},
                       DType::kInt32);
  const ep::EpSignal dispatch_signal{signal.data(), ctx.signal_unit_tokens()};
  NVTECommWindow no_window{};
  NVTETensor const received = bf16_wire ? recv_tokens_bf16 : recv_tokens;
  if (device_layout) {
    scratch.unset_expert_offsets();
    ep::init_workspace(scratch.init, stream);
    if (desc_gemm.has_value()) {
      launch_fwd_gemm(*desc_gemm);
    }
    TensorWrapper total(scratch.expert_offsets + num_experts, std::vector<size_t>{1},
                        DType::kInt64);
    ctx.backend.prepare_and_dispatch(handle_mem, topk_idx, tokens, tokens_win, topk_weights,
                                     no_window, received, no_window, recv_topk_weights,
                                     no_window, recv_tokens_per_expert, total.data(),
                                     expert_starts.data(), &dispatch_signal, ctx.layer_cfg, stream);
  } else {
    if (!ctx.eager) {
      ctx.backend.prepare(handle_mem, topk_idx, recv_tokens_per_expert, total_recv_tokens,
                          expert_starts.data(), ctx.layer_cfg, stream);
    }
    scratch.init.padded_counts =
        static_cast<const int64_t*>(nvte_tensor_data(recv_tokens_per_expert));
    ep::init_workspace(scratch.init, stream);
    if (desc_gemm.has_value()) {
      launch_fwd_gemm(*desc_gemm);
    }
    ctx.backend.dispatch(handle_mem, topk_idx, tokens, tokens_win, topk_weights, no_window,
                         received, no_window, recv_topk_weights, no_window, &dispatch_signal,
                         ctx.layer_cfg, stream);
  }
  if (bf16_wire) {
    const bool col = nvte_get_tensor_param(recv_tokens, kNVTEColumnwiseData).data_ptr != nullptr;
    launch_receive_quantize(recv_tokens_bf16, recv_tokens, scratch, rows, hidden, num_experts,
                            ctx.signal_unit_tokens(), quant_ctas, col, stream);
  }

  for (const tvm::ffi::Function& gemm : gemms) {
    launch_fwd_gemm(gemm);
  }
  if (device_layout && total_recv_tokens != nullptr) {
    NVTE_CHECK_CUDA(cudaMemcpyAsync(nvte_tensor_data(total_recv_tokens),
                                    scratch.expert_offsets + num_experts, sizeof(int64_t),
                                    cudaMemcpyDefault, stream));
  }
}

void nvte_ep_combine_gemm_fwd(NVTETensor handle_mem, const NVTETensor gemm_in,
                              const NVTETensor recv_topk_weights,
                              const NVTETensor expert_token_offsets, const NVTETensor weight,
                              NVTETensor expert_out, NVTETensor result, NVTETensor workspace,
                              const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_combine_gemm_fwd);
  using namespace transformer_engine;
  const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::combine_fwd_num_sms);
  checkCuDriverContext(stream);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);

  const NVTEScalingMode scaling_mode = overlap_scaling_mode(gemm_in);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  const bool discrete_weight = is_discrete_weight(weight, mxfp8, false);
  NVTE_CHECK(nvte_tensor_shape(gemm_in).ndim == 2 &&
                 (discrete_weight || nvte_tensor_shape(weight).ndim == 3),
             "gemm_in must be 2D and weight [num_local_experts, hidden_dim, ffn_dim] or discrete");
  const size_t rows = nvte_tensor_shape(gemm_in).data[0];
  const size_t k = nvte_tensor_shape(gemm_in).data[1];
  const size_t num_experts = nvte_tensor_shape(weight).data[0];
  const size_t n =
      discrete_weight ? nvte_tensor_shape(expert_out).data[1] : nvte_tensor_shape(weight).data[1];
  check_rows(ctx, rows, "gemm_in");
  NVTE_CHECK(discrete_weight || nvte_tensor_shape(weight).data[2] == k,
             "weight columns must equal gemm_in columns");
  check_2d(expert_out, rows, n, "expert_out");
  NVTE_CHECK(nvte_tensor_shape(result).ndim == 2 && nvte_tensor_shape(result).data[1] == n,
             "result must be [T, ", n, "]");
  if (mxfp8) {
    check_mxfp8(gemm_in, true, "gemm_in");
    if (discrete_weight) {
      check_discrete_weight(weight, true, false, num_experts, "weight");
    } else {
      check_mxfp8(weight, true, "weight");
    }
    check_mxfp8_dims(n, k);
  } else {
    NVTE_CHECK(nvte_tensor_type(gemm_in) == kNVTEBFloat16, "gemm_in must be bfloat16 or MXFP8");
    if (discrete_weight) {
      check_discrete_weight(weight, false, false, num_experts, "weight");
    } else {
      NVTE_CHECK(nvte_tensor_type(weight) == kNVTEBFloat16, "weight must be bfloat16 or MXFP8");
    }
  }
  check_expert_token_offsets(expert_token_offsets, num_experts);
  const bool weighted = recv_topk_weights != nullptr;
  NVTE_CHECK(!weighted || (nvte_tensor_type(recv_topk_weights) == kNVTEFloat32 &&
                           nvte_tensor_numel(recv_topk_weights) == rows),
             "recv_topk_weights must be float32 [recv_capacity]");

  ep::WorkspaceLayout layout;
  const ep::EpCombineGemmConfig config =
      combine_fwd_config(ctx, rows, k, n, num_experts, scaling_mode, discrete_weight);
  const size_t n_chunk = config.n_chunk;
  const tvm::ffi::Function gemm = get_gemm(config, &layout);
  std::optional<tvm::ffi::Function> desc_gemm;
  if (discrete_weight) {
    ep::EpCombineGemmConfig desc_cfg = config;
    desc_cfg.descriptors_only = true;
    ep::WorkspaceLayout desc_layout;
    desc_gemm = get_gemm(desc_cfg, &desc_layout);
    NVTE_CHECK(desc_layout.total_bytes == layout.total_bytes &&
                   desc_layout.signal == layout.signal,
               "discrete combine_fwd descriptors_only has another workspace layout");
  }
  GemmScratch scratch =
      claim_scratch(ws_base, ws_bytes, layout.total_bytes, ScratchSpec{num_experts, rows});
  scratch.init_chunk_flags(layout, DIVUP(n, n_chunk));
  scratch.bind_expert_offsets(expert_token_offsets);
  ep::init_workspace(scratch.init, stream);

  auto a = wrap_rowwise(gemm_in, true);
  auto b = discrete_weight ? wrap_ptrs(weight, kNVTERowwiseData, num_experts, "weight")
                           : wrap_rowwise(weight, false);
  auto d = wrap_rowwise(expert_out, true);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.ones, kNVTEFloat32, num_experts);
  auto prob = weighted ? wrap_rowwise(recv_topk_weights, false)
                       : wrap_raw(scratch.ones, kNVTEFloat32, rows);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  const auto launch_comb_gemm = [&](const tvm::ffi::Function& fn) {
    if (mxfp8) {
      auto sfb = discrete_weight
                     ? wrap_ptrs(weight, kNVTERowwiseScaleInv, num_experts, "weight scales")
                     : wrap_scales(weight, false, num_experts * n, k);
      auto sfa = wrap_scales(gemm_in, false, rows, k);
      fn(&a, &b, &sfb, &sfa, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
    } else {
      fn(&a, &b, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
    }
  };
  if (desc_gemm.has_value()) {
    launch_comb_gemm(*desc_gemm);
  }
  launch_comb_gemm(gemm);

  NVTECommWindow no_window{};
  TensorWrapper signal(scratch.base + layout.signal, std::vector<size_t>{DIVUP(n, n_chunk)},
                       DType::kInt32);
  const ep::EpSignal combine_signal{signal.data(), n_chunk};
  ctx.backend.combine(handle_mem, expert_out, no_window, result, &combine_signal, ctx.layer_cfg,
                      stream);
}

void nvte_ep_combine_gemm_bwd(
    NVTETensor handle_mem, const NVTETensor grad_result, NVTECommWindow grad_result_win,
    const NVTETensor gemm_out, const NVTETensor recv_topk_weights,
    const NVTETensor expert_token_offsets, const NVTETensor weight, const NVTETensor wgrad_input,
    NVTETensor grad_expert_out, NVTETensor grad_gemm_out, NVTETensor grad_recv_topk_weights,
    NVTETensor act_out, NVTETensor weight_grad, int accumulate_weight_grad, NVTETensor workspace,
    NVTE_Activation_Type activation, const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream,
    NVTETensor grad_expert_out_bf16) {
  NVTE_API_CALL(nvte_ep_combine_gemm_bwd);
  using namespace transformer_engine;
  NVTE_CHECK(activation == NVTE_Activation_Type::SWIGLU,
             "nvte_ep_combine_gemm_bwd supports only the SwiGLU/SiTU-GLU activation");
  const bool bf16_wire = grad_expert_out_bf16 != nullptr;
  const EpGemmContext ctx =
      make_context(layer_cfg, &NVTEEpSmConfig::dispatch_bwd_num_sms, bf16_wire);
  checkCuDriverContext(stream);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);

  const NVTEScalingMode scaling_mode =
      overlap_scaling_mode(bf16_wire ? grad_expert_out : grad_result);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  NVTE_CHECK(!bf16_wire || mxfp8, "grad_expert_out_bf16 needs MXFP8 grad_expert_out");
  const bool discrete_weight = is_discrete_weight(weight, mxfp8, true);
  const NVTEBasicTensor w_data_meta =
      nvte_get_tensor_param(weight, mxfp8 ? kNVTEColumnwiseData : kNVTERowwiseData);
  NVTE_CHECK(nvte_tensor_shape(grad_expert_out).ndim == 2 &&
                 (discrete_weight || w_data_meta.shape.ndim == 3),
             "grad_expert_out must be 2D and weight [num_local_experts, hidden_dim, ffn_dim]");
  const size_t rows = nvte_tensor_shape(grad_expert_out).data[0];
  const size_t hidden = nvte_tensor_shape(grad_expert_out).data[1];
  const size_t num_experts = w_data_meta.shape.data[0];
  const size_t ffn =
      discrete_weight ? nvte_tensor_shape(gemm_out).data[1] / 2 : w_data_meta.shape.data[2];
  check_rows(ctx, rows, "grad_expert_out");
  NVTE_CHECK(discrete_weight || w_data_meta.shape.data[1] == hidden,
             "weight must be [experts, hidden, ffn] with hidden the grad_expert_out columns");
  check_2d(gemm_out, rows, 2 * ffn, "gemm_out");
  check_2d(grad_gemm_out, rows, 2 * ffn, "grad_gemm_out");
  NVTE_CHECK(
      nvte_tensor_shape(grad_result).ndim == 2 && nvte_tensor_shape(grad_result).data[1] == hidden,
      "grad_result must be [T, ", hidden, "]");
  NVTE_CHECK(nvte_tensor_type(gemm_out) == kNVTEBFloat16, "gemm_out must be bfloat16");
  const int quant_ctas =
      bf16_wire ? check_bf16_wire(ctx, grad_result, grad_expert_out_bf16, rows, hidden,
                                  &NVTEEpSmConfig::dispatch_bwd_num_sms, "grad_expert_out_bf16")
                : 0;
  if (mxfp8) {
    if (!bf16_wire) {
      check_mxfp8(grad_result, false, "grad_result");
    }
    check_mxfp8(grad_expert_out, false, "grad_expert_out");
    if (discrete_weight) {
      check_discrete_weight(weight, true, true, num_experts, "weight");
    } else {
      check_mxfp8(weight, true, "weight");
    }
    check_mxfp8(grad_gemm_out, true, "grad_gemm_out");
    if (act_out != nullptr) {
      check_mxfp8(act_out, true, "act_out");
      NVTE_CHECK(nvte_tensor_shape(act_out).data[1] == ffn, "act_out must have ffn columns");
    }
    NVTE_CHECK(act_out != nullptr || weight_grad == nullptr,
               "the MXFP8 weight gradient reads the act_out this call writes");
    check_mxfp8_dims(hidden, ffn);
  } else {
    NVTE_CHECK(nvte_tensor_type(grad_result) == kNVTEBFloat16,
               "grad_result must be bfloat16 or MXFP8");
    if (discrete_weight) {
      check_discrete_weight(weight, false, false, num_experts, "weight");
    } else {
      NVTE_CHECK(nvte_tensor_type(weight) == kNVTEBFloat16, "weight must be bfloat16 or MXFP8");
    }
    NVTE_CHECK(act_out == nullptr, "act_out is written for MXFP8 only");
  }
  check_expert_token_offsets(expert_token_offsets, num_experts);
  check_vector(recv_topk_weights, rows, kNVTEFloat32, "recv_topk_weights");
  check_vector(grad_recv_topk_weights, rows, kNVTEFloat32, "grad_recv_topk_weights");

  const bool requant =
      mxfp8 && nvte_get_tensor_param(grad_expert_out, kNVTEColumnwiseData).data_ptr != nullptr;
  NVTE_CHECK(!mxfp8 || weight_grad == nullptr || requant,
             "the MXFP8 weight gradient needs the columnwise grad_expert_out");
  const size_t wgrad_signal_tokens = mxfp8 ? 0 : ctx.signal_unit_tokens();
  const std::optional<Wgrad> wgrad =
      make_wgrad(ctx, grad_expert_out, wgrad_input, weight_grad, accumulate_weight_grad, rows,
                 num_experts, scaling_mode, wgrad_signal_tokens);

  ep::WorkspaceLayout layout;
  ep::EpDispatchGemmConfig config =
      combine_bwd_config(ctx, rows, hidden, ffn, num_experts, scaling_mode, discrete_weight);
  config.d_col =
      mxfp8 && nvte_get_tensor_param(grad_gemm_out, kNVTEColumnwiseData).data_ptr != nullptr;
  config.h = act_out != nullptr;
  const size_t dprob_slots_per_row = ep::dprob_slots_per_row(ffn);
  NVTE_CHECK(rows * dprob_slots_per_row <= static_cast<size_t>(INT_MAX),
             "too many routing-weight gradient slots: ", rows, " x ", dprob_slots_per_row);
  tvm::ffi::Function gemm = get_gemm(config, &layout);
  std::optional<tvm::ffi::Function> desc_gemm;
  if (discrete_weight) {
    ep::EpDispatchGemmConfig desc_cfg = config;
    desc_cfg.descriptors_only = true;
    ep::WorkspaceLayout desc_layout;
    desc_gemm = get_gemm(desc_cfg, &desc_layout);
    NVTE_CHECK(desc_layout.total_bytes == layout.total_bytes &&
                   desc_layout.counter == layout.counter && desc_layout.signal == layout.signal &&
                   desc_layout.state == layout.state,
               "discrete combine_bwd descriptors_only has another workspace layout");
  }
  ScratchSpec scratch_spec{num_experts, rows};
  scratch_spec.wgrad_bytes = wgrad ? wgrad->layout.total_bytes : 0;
  scratch_spec.dprob_slots_bytes =
      config.deterministic ? rows * dprob_slots_per_row * sizeof(float) : 0;
  if (bf16_wire) {
    scratch_spec.quant_flag_words = quant_flag_words(rows, ctx.signal_unit_tokens());
  }
  GemmScratch scratch = claim_scratch(ws_base, ws_bytes, layout.total_bytes, scratch_spec);
  scratch.init_tile_flags(layout, rows / ctx.signal_unit_tokens());
  if (bf16_wire) {
    scratch.init_quant_flags(scratch_spec.quant_flag_words);
  }
  if (wgrad) {
    scratch.init_wgrad_counter(wgrad->layout);
  }
  if (config.deterministic) {
    scratch.init.fill_words(scratch.dprob_slots, static_cast<int>(rows * dprob_slots_per_row),
                            ep::kFillZero);
  } else {
    scratch.init.fill_words(nvte_tensor_data(grad_recv_topk_weights), static_cast<int>(rows),
                            ep::kFillZero);
  }
  scratch.bind_expert_offsets(expert_token_offsets);
  if (requant && !bf16_wire) {
    scratch.init_requant_offsets(hidden);
  }
  ep::init_workspace(scratch.init, stream);

  auto a = wrap_rowwise(grad_expert_out, true);
  auto c = wrap_rowwise(gemm_out, true);
  auto d = wrap_rowwise(grad_gemm_out, true);
  auto dprob = config.deterministic
                   ? wrap_raw(scratch.dprob_slots, kNVTEFloat32, rows * dprob_slots_per_row)
                   : wrap_rowwise(grad_recv_topk_weights, false);
  const auto reduce_dprob = [&] {
    if (config.deterministic) {
      ep::reduce_dprob_slots(scratch.dprob_slots,
                             static_cast<float*>(nvte_tensor_data(grad_recv_topk_weights)),
                             static_cast<int>(rows), static_cast<int>(dprob_slots_per_row), stream);
    }
  };
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.ones, kNVTEFloat32, num_experts);
  auto prob = wrap_rowwise(recv_topk_weights, false);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  const auto launch_bwd_gemm = [&](const tvm::ffi::Function& fn) {
    if (mxfp8) {
      auto b = discrete_weight ? wrap_ptrs(weight, kNVTEColumnwiseData, num_experts, "weight")
                               : wrap_columnwise(weight, false);
      auto sfb = discrete_weight
                     ? wrap_ptrs(weight, kNVTEColumnwiseScaleInv, num_experts, "weight scales")
                     : wrap_scales(weight, true, num_experts * hidden, ffn);
      auto sfa = wrap_scales(grad_expert_out, false, rows, hidden);
      DLTensorWrapper d_col, sfd_col, h, sfh_col;
      if (config.d_col) {
        d_col = wrap_columnwise(grad_gemm_out, true);
        sfd_col = wrap_scales(grad_gemm_out, true, rows, 2 * ffn);
      }
      if (config.h) {
        h = wrap_columnwise(act_out, true);
        sfh_col = wrap_scales(act_out, true, rows, ffn);
      }
      auto sfd_row = wrap_scales(grad_gemm_out, false, rows, 2 * ffn);
      auto norm_const = wrap_raw(scratch.ones, kNVTEFloat32, 1);
      fn(&a, &b, &sfb, &sfa, &c, &d, &d_col, &sfd_row, &sfd_col, &h, &sfh_col, &dprob, &row_ends,
         &alpha, &prob, &norm_const, &ws, static_cast<void*>(stream));
    } else {
      auto b = discrete_weight ? wrap_ptrs(weight, kNVTERowwiseData, num_experts, "weight")
                               : wrap_rowwise(weight, false);
      fn(&a, &b, &c, &d, &dprob, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
    }
  };
  if (desc_gemm.has_value()) {
    launch_bwd_gemm(*desc_gemm);
  }
  if (wgrad && needs_descriptors(*wgrad)) {
    launch_wgrad(*wgrad, scratch, 1, false, 0, stream, true);
  }

  TensorWrapper signal(bf16_wire ? scratch.quant_flags : scratch.signal,
                       std::vector<size_t>{static_cast<size_t>(scratch.signal_capacity)},
                       DType::kInt32);
  const ep::EpSignal dispatch_signal{signal.data(), ctx.signal_unit_tokens()};
  NVTECommWindow no_window{};
  ctx.backend.combine_bwd(handle_mem, grad_result, grad_result_win,
                          bf16_wire ? grad_expert_out_bf16 : grad_expert_out, no_window,
                          &dispatch_signal, ctx.layer_cfg, stream);
  if (bf16_wire) {
    launch_receive_quantize(grad_expert_out_bf16, grad_expert_out, scratch, rows, hidden,
                            num_experts, ctx.signal_unit_tokens(), quant_ctas, requant, stream);
  }

  launch_bwd_gemm(gemm);
  if (mxfp8) {
    const int tail_clusters =
        (bf16_wire ? bf16_wire_tail_clusters(ctx) : ctx.all_clusters) - ctx.num_clusters;
    if (tail_clusters > 0) {
      const tvm::ffi::Function tail = get_tail_gemm(config, tail_clusters, layout, "the dGLU tail");
      launch_bwd_gemm(tail);
    }
    if (requant && !bf16_wire) {
      launch_requant(grad_expert_out, scratch, rows, hidden, num_experts, stream);
    }
    if (wgrad) {
      const int wgrad_total = bf16_wire ? bf16_wire_tail_clusters(ctx) : ctx.all_clusters;
      launch_wgrad(*wgrad, scratch, ctx.num_clusters, true, 0, stream, false);
      launch_wgrad(*wgrad, scratch, wgrad_total - ctx.num_clusters, false, 0, stream, false);
    }
    reduce_dprob();
    return;
  }
  if (wgrad) {
    launch_wgrad(*wgrad, scratch, ctx.all_clusters, true, wgrad_signal_tokens, stream, false);
  }
  reduce_dprob();
}

void nvte_ep_dispatch_gemm_bwd(NVTETensor handle_mem, const NVTETensor grad_gemm_out,
                               const NVTETensor grad_recv_topk_weights,
                               const NVTETensor expert_token_offsets, const NVTETensor weight,
                               const NVTETensor wgrad_input, NVTETensor grad_recv_tokens,
                               NVTETensor grad_tokens, NVTETensor grad_topk_weights,
                               NVTETensor weight_grad, int accumulate_weight_grad,
                               NVTETensor workspace, const NVTEEpLayerConfig* layer_cfg,
                               cudaStream_t stream,
                               const NVTETensor wgrad2_grad,
                               const NVTETensor wgrad2_input,
                               NVTETensor weight_grad2,
                               int accumulate_weight_grad2,
                               cudaEvent_t dgrad_event) {
  NVTE_API_CALL(nvte_ep_dispatch_gemm_bwd);
  using namespace transformer_engine;
  const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::combine_bwd_num_sms);
  checkCuDriverContext(stream);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);

  const NVTEScalingMode scaling_mode = overlap_scaling_mode(grad_gemm_out);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  const bool discrete_weight = is_discrete_weight(weight, mxfp8, true);
  const NVTEBasicTensor w_data_meta =
      nvte_get_tensor_param(weight, mxfp8 ? kNVTEColumnwiseData : kNVTERowwiseData);
  NVTE_CHECK(nvte_tensor_shape(grad_gemm_out).ndim == 2 &&
                 nvte_tensor_shape(grad_recv_tokens).ndim == 2 &&
                 (discrete_weight || w_data_meta.shape.ndim == 3),
             "grad_gemm_out and grad_recv_tokens must be 2D and weight [num_local_experts, "
             "2 * ffn_dim, hidden_dim]");
  const size_t rows = nvte_tensor_shape(grad_gemm_out).data[0];
  const size_t k = nvte_tensor_shape(grad_gemm_out).data[1];
  const size_t hidden = nvte_tensor_shape(grad_recv_tokens).data[1];
  const size_t num_experts = w_data_meta.shape.data[0];
  check_rows(ctx, rows, "grad_gemm_out");
  NVTE_CHECK(discrete_weight ||
                 (w_data_meta.shape.data[1] == k && w_data_meta.shape.data[2] == hidden),
             "weight must be [experts, 2 * ffn, hidden]");
  check_2d(grad_recv_tokens, rows, hidden, "grad_recv_tokens");
  NVTE_CHECK(
      nvte_tensor_shape(grad_tokens).ndim == 2 && nvte_tensor_shape(grad_tokens).data[1] == hidden,
      "grad_tokens must be [T, ", hidden, "]");
  check_expert_token_offsets(expert_token_offsets, num_experts);
  check_vector(grad_recv_topk_weights, rows, kNVTEFloat32, "grad_recv_topk_weights");
  if (mxfp8) {
    check_mxfp8(grad_gemm_out, true, "grad_gemm_out");
    if (discrete_weight) {
      check_discrete_weight(weight, true, true, num_experts, "weight");
    } else {
      check_mxfp8(weight, true, "weight");
    }
    NVTE_CHECK(nvte_tensor_type(grad_recv_tokens) == kNVTEBFloat16,
               "grad_recv_tokens must be bfloat16");
    check_mxfp8_dims(hidden, k / 2);
  } else {
    NVTE_CHECK(nvte_tensor_type(grad_gemm_out) == kNVTEBFloat16,
               "grad_gemm_out must be bfloat16 or MXFP8");
    if (discrete_weight) {
      check_discrete_weight(weight, false, false, num_experts, "weight");
    } else {
      NVTE_CHECK(nvte_tensor_type(weight) == kNVTEBFloat16, "weight must be bfloat16 or MXFP8");
    }
  }
  const std::optional<Wgrad> wgrad =
      make_wgrad(ctx, grad_gemm_out, wgrad_input, weight_grad, accumulate_weight_grad, rows,
                 num_experts, scaling_mode);
  const bool requant =
      wgrad && mxfp8 && nvte_get_tensor_param(wgrad_input, kNVTERowwiseData).data_ptr != nullptr;
  std::optional<Wgrad> wgrad2;
  if (weight_grad2 != nullptr) {
    NVTE_CHECK(wgrad && mxfp8 && ctx.num_clusters >= 1,
               "a deferred second weight gradient needs the MXFP8 first weight gradient and at "
               "least one GEMM cluster");
    wgrad2 = make_wgrad(ctx, wgrad2_grad, wgrad2_input, weight_grad2, accumulate_weight_grad2, rows,
                        num_experts, scaling_mode);
  } else {
    NVTE_CHECK(wgrad2_grad == nullptr && wgrad2_input == nullptr,
               "wgrad2_grad and wgrad2_input need weight_grad2");
  }

  const bool unsignaled = dispatch_bwd_unsignaled(ctx, wgrad.has_value(), num_experts);
  const bool plain = dispatch_bwd_plain(ctx, wgrad.has_value());
  const size_t chunk = combine_chunk(hidden, ctx.group.overlap_config.combine_chunk_hidden);
  const size_t num_chunks = DIVUP(hidden, chunk);
  const size_t flag_words = plain && !unsignaled ? num_chunks : 0;

  ep::WorkspaceLayout layout;
  const ep::EpCombineGemmConfig config = dispatch_bwd_config(
      ctx, rows, k, hidden, num_experts, scaling_mode, wgrad.has_value(), discrete_weight);
  const tvm::ffi::Function gemm = get_gemm(config, &layout);
  std::optional<tvm::ffi::Function> desc_gemm;
  if (discrete_weight) {
    ep::EpCombineGemmConfig desc_cfg = config;
    desc_cfg.descriptors_only = true;
    ep::WorkspaceLayout desc_layout;
    desc_gemm = get_gemm(desc_cfg, &desc_layout);
    NVTE_CHECK(desc_layout.total_bytes == layout.total_bytes &&
                   desc_layout.signal == layout.signal,
               "discrete dispatch_bwd descriptors_only has another workspace layout");
  }
  const size_t wgrad1_bytes = wgrad ? align_up(wgrad->layout.total_bytes) : 0;
  ScratchSpec scratch_spec{num_experts, rows};
  scratch_spec.wgrad_bytes = wgrad1_bytes + (wgrad2 ? wgrad2->layout.total_bytes : 0);
  scratch_spec.chunk_flag_words = flag_words;
  GemmScratch scratch = claim_scratch(ws_base, ws_bytes, layout.total_bytes, scratch_spec);
  if (plain) {
    scratch.init_ready_chunk_flags(layout, flag_words);
  } else {
    scratch.init_chunk_flags(layout, num_chunks);
  }
  if (wgrad) {
    scratch.init_wgrad_counter(wgrad->layout);
  }
  if (wgrad2) {
    scratch.init_wgrad_counter(wgrad2->layout, scratch.wgrad + wgrad1_bytes);
  }
  scratch.bind_expert_offsets(expert_token_offsets);
  if (requant) {
    scratch.init_requant_offsets(hidden);
  }
  ep::init_workspace(scratch.init, stream);
  GemmScratch scratch2 = scratch;
  if (wgrad2) {
    scratch2.wgrad = scratch.wgrad + wgrad1_bytes;
  }

  auto a = wrap_rowwise(grad_gemm_out, true);
  auto d = wrap_rowwise(grad_recv_tokens, true);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.ones, kNVTEFloat32, num_experts);
  auto prob = wrap_raw(scratch.ones, kNVTEFloat32, rows);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  const auto launch_dgrad_gemm = [&](const tvm::ffi::Function& fn) {
    if (mxfp8) {
      auto b = discrete_weight ? wrap_ptrs(weight, kNVTEColumnwiseData, num_experts, "weight")
                               : wrap_columnwise(weight, false);
      auto sfb = discrete_weight
                     ? wrap_ptrs(weight, kNVTEColumnwiseScaleInv, num_experts, "weight scales")
                     : wrap_scales(weight, true, num_experts * k, hidden);
      auto sfa = wrap_scales(grad_gemm_out, false, rows, k);
      fn(&a, &b, &sfb, &sfa, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
    } else {
      auto b = discrete_weight ? wrap_ptrs(weight, kNVTERowwiseData, num_experts, "weight")
                               : wrap_rowwise(weight, false);
      fn(&a, &b, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
    }
  };
  if (desc_gemm.has_value()) {
    launch_dgrad_gemm(*desc_gemm);
  }
  if (wgrad && needs_descriptors(*wgrad)) {
    launch_wgrad(*wgrad, scratch, 1, false, 0, stream, true);
  }
  if (wgrad2 && needs_descriptors(*wgrad2)) {
    launch_wgrad(*wgrad2, scratch2, 1, false, 0, stream, true);
  }
  if (requant) {
    launch_requant(wgrad_input, scratch, rows, hidden, num_experts, stream);
  }

  launch_dgrad_gemm(gemm);
  if (dgrad_event != nullptr) {
    NVTE_CHECK_CUDA(cudaEventRecord(dgrad_event, stream));
  }

  // Launch wgrad base(s) ahead of dispatch_bwd (which launches as PDL dependent behind them).
  Wgrad2Order order = wgrad2 ? second_wgrad_order() : Wgrad2Order::kSplit;
  if (wgrad2 && order == Wgrad2Order::kSplit && ctx.num_clusters < 2) {
    order = Wgrad2Order::kAfter;
  }
  const int base2_clusters = wgrad2 && order == Wgrad2Order::kSplit
                                 ? second_wgrad_clusters(ctx.num_clusters, *wgrad, *wgrad2)
                                 : 0;
  if (wgrad2 && order == Wgrad2Order::kBefore) {
    launch_wgrad(*wgrad2, scratch2, ctx.num_clusters, true, 0, stream, false);
  }
  if (wgrad) {
    launch_wgrad(*wgrad, scratch, ctx.num_clusters - base2_clusters, true, 0, stream, false);
  }
  if (wgrad2 && order == Wgrad2Order::kSplit) {
    launch_wgrad(*wgrad2, scratch2, base2_clusters, false, 0, stream, false);
  }

  NVTECommWindow no_window{};
  TensorWrapper signal(scratch.signal, std::vector<size_t>{num_chunks}, DType::kInt32);
  const ep::EpSignal combine_signal{signal.data(), chunk};
  if (unsignaled && !wgrad) {
    NVTE_CHECK_CUDA(cudaMemsetAsync(scratch.order_word, 0, sizeof(int32_t), stream));
  }
  ctx.backend.dispatch_bwd(handle_mem, grad_recv_tokens, no_window, grad_recv_topk_weights,
                           no_window, grad_tokens, grad_topk_weights,
                           unsignaled ? nullptr : &combine_signal, ctx.layer_cfg, stream);
  // Tails on the SMs the dispatch backward frees (kept when wgrad2 runs split/before or wgrad has
  // leftover tiles).
  if (wgrad) {
    launch_wgrad(*wgrad, scratch, ctx.all_clusters - ctx.num_clusters, false, 0, stream, false);
  }
  if (wgrad2 && order != Wgrad2Order::kAfter) {
    launch_wgrad(*wgrad2, scratch2, ctx.all_clusters - ctx.num_clusters, false, 0, stream, false);
  }
  if (wgrad2 && order == Wgrad2Order::kAfter) {
    launch_wgrad(*wgrad2, scratch2, ctx.all_clusters, false, 0, stream, false);
  }
}

}  // extern "C"

#else  // !NVTE_WITH_NCCL_EP: throwing stubs.

namespace {
[[noreturn]] void ep_gemm_not_built() {
  NVTE_ERROR("The EP grouped GEMMs need TransformerEngine built with NVTE_WITH_NCCL_EP=1.");
}
}  // namespace

extern "C" {

size_t nvte_ep_overlap_workspace_size(size_t, size_t, size_t, size_t, int, int,
                                      const NVTEEpLayerConfig*) {
  ep_gemm_not_built();
}

void nvte_ep_dispatch_gemm_fwd(NVTETensor, NVTETensor, NVTETensor, NVTECommWindow, NVTETensor,
                               NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                               NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTE_Activation_Type,
                               const NVTEEpLayerConfig*, cudaStream_t, NVTETensor) {
  ep_gemm_not_built();
}

void nvte_ep_combine_gemm_fwd(NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                              NVTETensor, NVTETensor, NVTETensor, const NVTEEpLayerConfig*,
                              cudaStream_t) {
  ep_gemm_not_built();
}

void nvte_ep_combine_gemm_bwd(NVTETensor, NVTETensor, NVTECommWindow, NVTETensor, NVTETensor,
                              NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                              NVTETensor, NVTETensor, NVTETensor, int, NVTETensor,
                              NVTE_Activation_Type, const NVTEEpLayerConfig*, cudaStream_t,
                              NVTETensor) {
  ep_gemm_not_built();
}

void nvte_ep_dispatch_gemm_bwd(NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                               NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor, int,
                               NVTETensor, const NVTEEpLayerConfig*, cudaStream_t,
                               const NVTETensor, const NVTETensor, NVTETensor, int, cudaEvent_t) {
  ep_gemm_not_built();
}

}  // extern "C"

#endif
