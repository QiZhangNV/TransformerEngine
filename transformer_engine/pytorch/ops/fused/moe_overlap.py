# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused MoE layer with EP dispatch and combine overlapped with the grouped GEMMs."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, NamedTuple, Optional

import torch

import transformer_engine_torch as tex
from ....common.recipe import Format, MXFP8BlockScaling
from ...constants import DType
from ...cpu_offload import (
    is_cpu_offload_enabled,
    mark_activation_offload,
    mark_not_offload,
    start_offload,
)
from ...ep import (
    EpConfig,
    _moe_overlap_available,
    _moe_overlap_enabled,
    _sym_dispatch_buffers,
    quantize_for_ep,
)
from ...distributed_weight import is_distributed_weight
from ...quantization import Recipe
from ...tensor.mxfp8_tensor import MXFP8Quantizer
from ...tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from ...utils import clear_tensor_data, mark_grouped_tensor
from ..basic import (
    GroupedLinear,
    MoeCombine,
    MoeDispatch,
    ScaledClampedQGeGLU,
    ScaledSiTUGLU,
    ScaledSwiGLU,
)
from ..basic.dispatch import _validate_dispatch_input, _validate_routing_inputs
from ..basic.grouped_linear import GRAD_INPUT_BUFFER_KEY, OUTPUT_BUFFER_KEY
from ..fuser import register_forward_backward_fusion
from ..op import FusedOperation, FusibleOperation, OperationContext
from .._common import maybe_dequantize, validate_ep_buffer
from .grouped_mlp import (
    _bf16_packed_weight,
    _bf16_per_expert_weights,
    _bf16_weight_ptrs,
    _deterministic_algorithms_required,
    _postprocess_param_grads,
    _prepare_weight_grad,
    _quantize_unquantized_weights,
    _weight_quantizers,
    validate_grouped_mlp_dims,
)

# Recv rows are multiples of this tile, as are hidden_dim and the MXFP8 ffn_hidden_size.
_TILE = 256
# Each distinct recv-row count compiles a new GEMM, so eager rounds the recv rows up to a multiple
# of this to bound how many are compiled.
_EAGER_ROW_BUCKET = 1024
# Width of the FC1 gate and up blocks of the interleaved GLU layout.
_GLU_BLOCK = 32
# MXFP8 backward: compute FC2 wgrad in ep_dispatch_gemm_bwd beside dX push with FC1 wgrad.
_DEFER_FC2_WGRAD = os.environ.get("NVTE_EP_OVERLAP_DEFER_FC2_WGRAD", "1") != "0"
# Transport settings printed once per process.
_PRINTED_TRANSPORTS: set[tuple[bool, bool]] = set()
# Optional caller hook for side-stream shared-expert overlap:
#   "fwd_dispatch_done"  after ep_dispatch_gemm_fwd is enqueued (dispatch + FC1);
#   "bwd_start"          before the backward's first kernel;
#   "bwd_combine_done"   after ep_combine_gemm_bwd (dY dispatch + dGLU);
#   "bwd_dgrad_event"    returns a torch.cuda.Event recorded once FC1 dgrad is enqueued, or None;
#   "bwd_done"           after the backward's last call.
_STAGE_HOOK = None


def set_stage_hook(hook):
    """Set the stage hook of the next forwards (None: none); returns the previous one."""
    global _STAGE_HOOK
    previous, _STAGE_HOOK = _STAGE_HOOK, hook
    return previous


class FusedMoE(FusedOperation):
    """MoeDispatch, GroupedLinear, ScaledSwiGLU/ScaledSiTUGLU, GroupedLinear and MoeCombine as one op.

    Pipeline: dispatch -> FC1 -> GLU -> FC2 -> combine, with the dispatch overlapped with FC1
    and the combine overlapped with FC2, forward and backward.
    """

    @classmethod
    def is_supported(cls) -> bool:
        """Whether this fused operation can run on the current system."""
        return _moe_overlap_available()

    def __init__(
        self,
        *,
        dispatch: MoeDispatch,
        fc1: GroupedLinear,
        activation: ScaledSwiGLU | ScaledSiTUGLU,
        fc2: GroupedLinear,
        combine: MoeCombine,
        recipe: Optional[Recipe] = None,
        _validated: bool = False,
    ) -> None:
        super().__init__((dispatch, fc1, activation, fc2, combine))
        if not _validated:
            reason = _window_unsupported_reason(
                dispatch, fc1, activation, fc2, combine, recipe=recipe
            )
            if reason is not None:
                raise RuntimeError(f"FusedMoE is not supported: {reason}.")
        self._mxfp8 = recipe is not None
        self._glu = (
            ("situglu", activation.beta1, activation.beta2)
            if isinstance(activation, ScaledSiTUGLU)
            else ("swiglu", None, None)
        )
        self._operands = _MXFP8Operands() if self._mxfp8 else _Bf16Operands()
        # The FC1 gate and up rows are whole halves instead of alternating 32-row blocks.
        self._glu_gate_then_up = activation.glu_interleave_size is None
        self._weight_quantizers = {1: {}, 3: {}}

    def _select_glu(self) -> None:
        """Register the active GLU activation for the CuTeDSL EP grouped GEMMs."""
        from ....common.CuTeDSL.ep_gemm._loader import (  # pylint: disable=import-outside-toplevel
            set_glu_activation,
        )

        set_glu_activation(*self._glu)

    def fuser_forward(
        self,
        basic_op_ctxs: list[OperationContext],
        input_: torch.Tensor,
        *,
        basic_op_extra_inputs: list[tuple[torch.Tensor, ...]],
        prev_op_grad_output_quantizer,
        next_op_input_quantizer,
        basic_op_kwargs: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, Sequence[Sequence[torch.Tensor]]]:
        del prev_op_grad_output_quantizer, next_op_input_quantizer
        if any(
            key in kwargs
            for kwargs in basic_op_kwargs
            for key in (OUTPUT_BUFFER_KEY, GRAD_INPUT_BUFFER_KEY)
        ):
            raise ValueError("FusedMoE allocates its outputs and gradients; it takes no buffers.")
        topk_idx, topk_weights = basic_op_extra_inputs[0]

        backward = any(ctx.requires_grad for ctx in basic_op_ctxs)
        self._check_runtime_support()
        self._select_glu()
        config = self.basic_ops[0].config
        buffer = validate_ep_buffer("FusedMoE", config, self.basic_ops[0].buffer)
        input_shape = _validate_dispatch_input(input_, buffer)
        _validate_routing_inputs(topk_idx, topk_weights, device=buffer.device)
        if topk_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"topk_idx must be int32 or int64, got {topk_idx.dtype}.")
        if not buffer.eager and buffer.recv_capacity_per_rank % _TILE != 0:
            raise ValueError(
                f"FusedMoE needs the recv rows ({buffer.recv_capacity_per_rank}) to be a"
                f" multiple of {_TILE}."
            )
        buffer.num_local_tokens = input_shape[0]
        buffer.topk_idx_dtype = topk_idx.dtype

        bf16_fwd_wire, bf16_bwd_wire = (
            _bf16_dispatches(config, buffer, backward) if self._mxfp8 else (False, False)
        )
        stage_hook = _STAGE_HOOK
        operands = self._operands
        device = buffer.device
        hidden = buffer.hidden_dim
        ffn = self.basic_ops[3].in_features
        tokens_per_expert = buffer.tokens_per_expert
        expert_token_offsets = torch.empty(
            buffer.num_local_experts + 2, dtype=torch.int64, device=device
        )[1:]
        if buffer.eager and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Eager FusedMoE reads the recv total on the host and cannot be captured in a"
                " CUDA graph; bootstrap EP with recv_capacity_per_rank."
            )
        fc1_weight, fc2_weight = (self._weight_operands(idx, backward, device) for idx in (1, 3))
        if bf16_fwd_wire:
            tokens, symm_input = _require_contiguous(input_, "input"), False
            # Forward receive quantizer writes both rowwise (for FC1) and columnwise (for FC1 wgrad).
            recv_quantizer = (
                operands.dispatch_transport_columnwise if backward else operands.dispatch_transport
            )
            act_quantizer = operands.gemm_rowwise
        else:
            tokens, symm_input = operands.dispatch_input(
                _require_contiguous(input_, "input"), device
            )
            recv_quantizer, act_quantizer = operands.recv_quantizers()

        recv_tokens, recv_topk_weights, gemm_out, act_out = tex.ep_dispatch_gemm_fwd(
            buffer.handle_mem, topk_idx, tokens, topk_weights, operands.forward_weight(fc1_weight),
            tokens_per_expert, expert_token_offsets, buffer.top_k, buffer.alignment,
            buffer.total_recv_tokens, buffer.recv_capacity_per_rank, _EAGER_ROW_BUCKET,
            recv_quantizer, act_quantizer, symm_input=symm_input,
            glu_gate_then_up=self._glu_gate_then_up,
            bf16_transport=bf16_fwd_wire, ffn_hidden_size=ffn,
        )  # fmt: skip
        if stage_hook is not None:
            stage_hook("fwd_dispatch_done")
        rows = gemm_out.shape[0]
        expert_out = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        result = torch.empty(buffer.num_local_tokens, hidden, dtype=torch.bfloat16, device=device)
        tex.ep_combine_gemm_fwd(
            buffer.handle_mem, act_out, expert_token_offsets, operands.forward_weight(fc2_weight),
            expert_out, result, buffer.top_k, buffer.alignment, buffer.topk_idx_dtype,
            operands.combine_recv_topk_weights(recv_topk_weights),
        )  # fmt: skip

        row_tensors, other_tensors = operands.saved_tensors(
            recv_tokens,
            recv_topk_weights,
            gemm_out,
            act_out,
            fc1_weight,
            fc2_weight,
            backward,
            bf16_fwd_wire=bf16_fwd_wire,
        )
        self._save_for_backward(
            basic_op_ctxs,
            buffer,
            row_tensors,
            other_tensors,
            topk_weights,
            expert_token_offsets,
            bf16_fwd_wire=bf16_fwd_wire,
            bf16_bwd_wire=bf16_bwd_wire,
            stage_hook=stage_hook,
            fc1_weight=fc1_weight,
            fc2_weight=fc2_weight,
        )
        return result, [(tokens_per_expert, recv_topk_weights), (), (), (), ()]

    def _check_runtime_support(self) -> None:
        """Raise for a setting that can change between calls and the GEMMs do not support."""
        if torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != torch.bfloat16:
            raise RuntimeError("FusedMoE computes in BF16; keep the autocast dtype BF16.")
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        if fc1_op.need_backward_dw() or fc2_op.need_backward_dw():
            raise RuntimeError(
                "FusedMoE does not support delayed weight gradient computation"
                " (delay_wgrad_compute)."
            )

    def _save_for_backward(
        self,
        basic_op_ctxs,
        buffer,
        row_tensors,
        other_tensors,
        topk_weights,
        expert_token_offsets,
        *,
        bf16_fwd_wire: bool = False,
        bf16_bwd_wire: bool = False,
        stage_hook=None,
        fc1_weight=None,
        fc2_weight=None,
    ):
        """Save the tensors the backward reads, when any output needs a gradient."""
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        fc1_ctx, fc2_ctx = basic_op_ctxs[1], basic_op_ctxs[3]
        if any(ctx.requires_grad for ctx in basic_op_ctxs):
            fc1_ctx.weight_requires_grad = any(
                w.requires_grad for w in fc1_op._get_weight_tensors()
            )
            fc2_ctx.weight_requires_grad = any(
                w.requires_grad for w in fc2_op._get_weight_tensors()
            )
            fc1_ctx.dtype = fc2_ctx.dtype = torch.bfloat16
            operands = self._operands
            row_tensors = list(row_tensors)
            for ctx, wgrad_inputs in (
                (fc1_ctx, operands.fc1_wgrad_inputs),
                (fc2_ctx, operands.fc2_wgrad_inputs),
            ):
                if not ctx.weight_requires_grad:
                    for slot in wgrad_inputs:
                        row_tensors[slot] = None
            mark_grouped_tensor(*(t for t in row_tensors if t is not None))
            if is_cpu_offload_enabled():
                offloaded, kept = [], []
                for slot, tensor in enumerate(row_tensors):
                    if tensor is not None:
                        (offloaded if slot in operands.offload_slots else kept).append(tensor)
                start_offload(*offloaded)
                mark_activation_offload(*offloaded)
                mark_not_offload(*kept, *other_tensors)
            fc1_ctx.save_for_backward(*row_tensors, *other_tensors)
            fc1_ctx.buffer = buffer
            fc1_ctx.topk_weights_shape = topk_weights.shape
            fc1_ctx.expert_token_offsets = expert_token_offsets
            fc1_ctx.bf16_fwd_wire = bf16_fwd_wire
            fc1_ctx.bf16_bwd_wire = bf16_bwd_wire
            fc1_ctx.stage_hook = stage_hook
            fc1_ctx.discrete_weights = not (
                fc1_op.single_grouped_weight and fc2_op.single_grouped_weight
            )
            if self._mxfp8 and fc1_ctx.discrete_weights:
                fc1_ctx._w_col_keepalive = (
                    getattr(fc1_weight, "col_keepalive", None),
                    getattr(fc2_weight, "col_keepalive", None),
                )

    def _weight_operands(self, idx, for_backward, device):
        """GEMM operands of the weight of the GroupedLinear at ``idx``."""
        fc_op = self.basic_ops[idx]
        if self._mxfp8:
            return _mxfp8_weight_operands(
                fc_op, fc_op.num_groups, for_backward, self._weight_quantizers[idx], device
            )
        return _bf16_weight_operand(fc_op, fc_op.num_groups, device)

    def fuser_backward(
        self,
        basic_op_ctxs: list[OperationContext],
        grad_output: torch.Tensor,
        *,
        basic_op_grad_extra_outputs: list[tuple[Optional[torch.Tensor], ...]],
        **_unused,
    ):
        self._select_glu()
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        dispatch_ctx, fc1_ctx, _, fc2_ctx, _ = basic_op_ctxs
        operands = self._operands
        bf16_fwd_wire = getattr(fc1_ctx, "bf16_fwd_wire", False)
        bf16_bwd_wire = getattr(fc1_ctx, "bf16_bwd_wire", False)
        discrete_weights = getattr(fc1_ctx, "discrete_weights", False)
        stage_hook = getattr(fc1_ctx, "stage_hook", None)
        if stage_hook is not None:
            stage_hook("bwd_start")
        buffer = fc1_ctx.buffer
        device = buffer.device
        saved = operands.backward_inputs(
            fc1_ctx.saved_tensors,
            (fc1_op, fc2_op),
            device=device,
            bf16_fwd_wire=bf16_fwd_wire,
            discrete_weights=discrete_weights,
        )
        hidden = buffer.hidden_dim
        ffn = fc2_op.in_features
        rows = saved.gemm_out.shape[0]
        expert_token_offsets = fc1_ctx.expert_token_offsets
        grad_result = _bf16_grad_output(grad_output)
        num_tokens = grad_result.shape[0]
        if bf16_bwd_wire:
            symm_input = False
        else:
            grad_result, symm_input = operands.grad_input(grad_result, device)

        grad_expert_out, grad_gemm_out, act_columnwise = operands.backward_buffers(
            rows, hidden, ffn, device, fc1_ctx.weight_requires_grad, fc2_ctx.weight_requires_grad
        )
        grad_recv_topk_weights = torch.empty(rows, dtype=torch.float32, device=device)

        _, fc2_weight_grads, fc2_accumulate = _prepare_weight_grad(
            fc2_op, fc2_ctx, dtype=torch.bfloat16, device=device, label="FC2"
        )
        fc2_wg_arg, fc2_wg_dtype = _pack_weight_grad(fc2_op, fc2_ctx, fc2_weight_grads, device)
        fc2_wgrad_input = None
        if fc2_ctx.weight_requires_grad:
            fc2_wgrad_input = saved.act_out if act_columnwise is None else act_columnwise

        defer_fc2 = (
            self._mxfp8
            and _DEFER_FC2_WGRAD
            and fc2_wg_arg is not None
            and fc1_ctx.weight_requires_grad
            and dispatch_ctx.requires_grad
        )
        tex.ep_combine_gemm_bwd(
            buffer.handle_mem, grad_result, saved.gemm_out, saved.recv_topk_weights,
            expert_token_offsets, saved.fc2_weight, grad_expert_out, grad_gemm_out,
            grad_recv_topk_weights, buffer.top_k, buffer.alignment, buffer.topk_idx_dtype,
            act_out=act_columnwise, symm_input=symm_input,
            deterministic=_deterministic_algorithms_required(),
            glu_gate_then_up=self._glu_gate_then_up,
            wgrad_input=None if defer_fc2 else fc2_wgrad_input,
            weight_grad=None if defer_fc2 else fc2_wg_arg,
            accumulate_weight_grad=False if defer_fc2 else fc2_accumulate,
            bf16_transport=bf16_bwd_wire,
            weight_grad_dtype=None if defer_fc2 else fc2_wg_dtype,
        )  # fmt: skip
        if stage_hook is not None:
            stage_hook("bwd_combine_done")

        grad_recv_topk_weights_extra = basic_op_grad_extra_outputs[0][1]
        if grad_recv_topk_weights_extra is not None:
            grad_recv_topk_weights.add_(grad_recv_topk_weights_extra.to(torch.float32))
        _, fc1_weight_grads, fc1_accumulate = _prepare_weight_grad(
            fc1_op, fc1_ctx, dtype=torch.bfloat16, device=device, label="FC1"
        )
        fc1_wg_arg, fc1_wg_dtype = _pack_weight_grad(fc1_op, fc1_ctx, fc1_weight_grads, device)
        fc1_wgrad_input = None
        if fc1_ctx.weight_requires_grad:
            fc1_wgrad_input = operands.fc1_wgrad_input(
                saved.recv_tokens, rows, hidden, device, bf16_fwd_wire=bf16_fwd_wire
            )
        grad_recv_tokens = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        grad_tokens = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device=device)
        grad_topk_weights = torch.empty(
            fc1_ctx.topk_weights_shape, dtype=torch.float32, device=device
        )
        dgrad_event = stage_hook("bwd_dgrad_event") if stage_hook is not None else None
        dgrad_event_ptr = int(dgrad_event.cuda_event) if dgrad_event is not None else 0
        tex.ep_dispatch_gemm_bwd(
            buffer.handle_mem, grad_gemm_out, grad_recv_topk_weights, expert_token_offsets,
            saved.fc1_weight, grad_recv_tokens, grad_tokens, grad_topk_weights, buffer.top_k,
            buffer.alignment, buffer.topk_idx_dtype,
            wgrad_input=fc1_wgrad_input, weight_grad=fc1_wg_arg,
            accumulate_weight_grad=fc1_accumulate,
            wgrad2_grad=grad_expert_out if defer_fc2 else None,
            wgrad2_input=fc2_wgrad_input if defer_fc2 else None,
            weight_grad2=fc2_wg_arg if defer_fc2 else None,
            accumulate_weight_grad2=fc2_accumulate if defer_fc2 else False,
            dgrad_event_ptr=dgrad_event_ptr,
            weight_grad_dtype=fc1_wg_dtype,
            weight_grad2_dtype=fc2_wg_dtype if defer_fc2 else None,
        )  # fmt: skip
        if stage_hook is not None:
            stage_hook("bwd_done")
        fc2_grads = _postprocess_param_grads(fc2_op, fc2_ctx, fc2_weight_grads)
        fc1_grads = _postprocess_param_grads(fc1_op, fc1_ctx, fc1_weight_grads)
        if not dispatch_ctx.requires_grad:
            grad_tokens = grad_topk_weights = None

        operands.release(saved, bf16_fwd_wire=bf16_fwd_wire)
        if hasattr(fc1_ctx, "_w_col_keepalive"):
            del fc1_ctx._w_col_keepalive
        return (
            grad_tokens,
            [(), fc1_grads, (), fc2_grads, ()],
            [(None, grad_topk_weights), (None,), (None,), (None,), (None,)],
        )


def _pack_weight_grad(
    fc_op: GroupedLinear, ctx: OperationContext, weight_grads: list, device: torch.device
):
    """Pack ``weight_grads`` for the C++ overlap op: 3D tensor (dense) or int64[E] ptrs (discrete)."""
    if not ctx.weight_requires_grad:
        return None, None
    if fc_op.single_grouped_weight:
        return weight_grads[0], None
    return tex.copy_data_ptrs_to_device(weight_grads, device), weight_grads[0].dtype


class _BackwardInputs(NamedTuple):
    """Tensors the backward reads."""

    recv_tokens: Any
    gemm_out: torch.Tensor
    recv_topk_weights: torch.Tensor
    act_out: Optional[torch.Tensor]
    fc1_weight: Any
    fc2_weight: Any
    keepalive: Any = None


class _Bf16Operands:
    """Operands of the forward GEMM calls with BF16 GEMMs and EP transport."""

    fc1_wgrad_inputs = (0,)
    fc2_wgrad_inputs = (2,)
    offload_slots = (0, 1, 2)

    @staticmethod
    def dispatch_input(input_, device):
        del device
        return input_, False

    @staticmethod
    def grad_input(grad, device):
        del device
        return grad, False

    @staticmethod
    def forward_weight(weight):
        return weight[0] if isinstance(weight, tuple) else weight

    @staticmethod
    def recv_quantizers():
        return None, None

    @staticmethod
    def combine_recv_topk_weights(recv_topk_weights):
        del recv_topk_weights

    @staticmethod
    def saved_tensors(
        recv_tokens, recv_topk_weights, gemm_out, act_out, fc1_weight, fc2_weight, backward,
        *, bf16_fwd_wire: bool = False,
    ):
        del fc1_weight, fc2_weight, backward, bf16_fwd_wire
        return (recv_tokens, gemm_out, act_out, recv_topk_weights), ()

    @staticmethod
    def backward_inputs(saved, fc_ops, *, device, bf16_fwd_wire: bool = False, discrete_weights: bool = False):
        del bf16_fwd_wire, discrete_weights
        recv_tokens, gemm_out, act_out, recv_topk_weights = saved
        w1 = _bf16_weight_operand(fc_ops[0], fc_ops[0].num_groups, device)
        w2 = _bf16_weight_operand(fc_ops[1], fc_ops[1].num_groups, device)
        w1_val, w1_ka = w1 if isinstance(w1, tuple) else (w1, None)
        w2_val, w2_ka = w2 if isinstance(w2, tuple) else (w2, None)
        return _BackwardInputs(
            recv_tokens, gemm_out, recv_topk_weights, act_out, w1_val, w2_val, (w1_ka, w2_ka)
        )

    @staticmethod
    def backward_buffers(rows, hidden, ffn, device, fc1_wgrad, fc2_wgrad):
        del fc1_wgrad, fc2_wgrad
        return (
            torch.empty(rows, hidden, dtype=torch.bfloat16, device=device),
            torch.empty(rows, 2 * ffn, dtype=torch.bfloat16, device=device),
            None,
        )

    @staticmethod
    def fc1_wgrad_input(recv_tokens, rows, hidden, device, *, bf16_fwd_wire: bool = False):
        del rows, hidden, device, bf16_fwd_wire
        return recv_tokens

    @staticmethod
    def release(saved, *, bf16_fwd_wire: bool = False):
        del bf16_fwd_wire
        clear_tensor_data(saved.recv_tokens, saved.act_out)


class _MXFP8Operands:
    """Operands of the forward GEMM calls with MXFP8 GEMMs and MXFP8 or BF16 EP transport."""

    fc1_wgrad_inputs = (0, 1)
    fc2_wgrad_inputs = ()
    offload_slots = (0, 1, 2)

    def __init__(self) -> None:
        self.dispatch_transport = _mxfp8_quantizer(rowwise=True, columnwise=False, swizzled=False)
        self.dispatch_transport_columnwise = _mxfp8_quantizer(
            rowwise=True, columnwise=True, swizzled=False
        )
        self.combine_bwd_transport = _mxfp8_quantizer(
            rowwise=True, columnwise=False, swizzled=False
        )
        self.combine_bwd_transport_columnwise = _mxfp8_quantizer(
            rowwise=True, columnwise=True, swizzled=False
        )
        self.gemm_rowwise = _mxfp8_quantizer(rowwise=True, columnwise=False, swizzled=True)
        self.gemm_both = _mxfp8_quantizer(rowwise=True, columnwise=True, swizzled=True)
        self.gemm_columnwise = _mxfp8_quantizer(rowwise=False, columnwise=True, swizzled=True)

    def dispatch_input(self, input_, device):
        return self._transport_input(input_, self.dispatch_transport, device)

    def grad_input(self, grad, device):
        return self._transport_input(grad, self.combine_bwd_transport, device)

    @staticmethod
    def _transport_input(input_, quantizer, device):
        window = _sym_dispatch_buffers(device, quantizer)
        quantized, _ = quantize_for_ep(input_, quantizer, window)
        return quantized, window is not None

    @staticmethod
    def forward_weight(weight):
        return weight.rowwise

    def recv_quantizers(self):
        return self.dispatch_transport, self.gemm_rowwise

    @staticmethod
    def combine_recv_topk_weights(recv_topk_weights):
        return recv_topk_weights

    @staticmethod
    def saved_tensors(
        recv_tokens, recv_topk_weights, gemm_out, act_out, fc1_weight, fc2_weight, backward,
        *, bf16_fwd_wire: bool = False,
    ):
        del act_out
        if bf16_fwd_wire and backward:
            # Forward receive quantizer wrote the columnwise copy directly for FC1 wgrad.
            recv_pair = (recv_tokens._columnwise_data, recv_tokens._columnwise_scale_inv)
        else:
            recv_pair = (recv_tokens._rowwise_data, recv_tokens._rowwise_scale_inv)
        if not backward:
            w_saved = ()
        elif isinstance(fc1_weight.columnwise, tuple):
            # Discrete weights: (col_b_ptrs, col_sfb_ptrs, True)
            w_saved = (
                fc1_weight.columnwise[0],
                fc1_weight.columnwise[1],
                fc2_weight.columnwise[0],
                fc2_weight.columnwise[1],
            )
        else:
            w_saved = (
                fc1_weight.columnwise._columnwise_data,
                fc1_weight.columnwise._columnwise_scale_inv,
                fc2_weight.columnwise._columnwise_data,
                fc2_weight.columnwise._columnwise_scale_inv,
            )
        return (*recv_pair, gemm_out, recv_topk_weights), w_saved

    @staticmethod
    def backward_inputs(
        saved, fc_ops, *, device, bf16_fwd_wire: bool = False, discrete_weights: bool = False
    ):
        del fc_ops, device
        (
            recv_data, recv_scale, gemm_out, recv_topk_weights, fc1_col, fc1_col_scale, fc2_col,
            fc2_col_scale,
        ) = saved  # fmt: skip
        if bf16_fwd_wire:
            recv_storage = (
                _make_mxfp8_storage(columnwise=(recv_data, recv_scale), swizzled=True)
                if recv_data is not None
                else None
            )
        else:
            recv_storage = (
                _make_mxfp8_storage(recv_data, recv_scale) if recv_data is not None else None
            )
        if discrete_weights:
            w1 = (fc1_col, fc1_col_scale, True)
            w2 = (fc2_col, fc2_col_scale, True)
        else:
            w1 = _make_mxfp8_storage(columnwise=(fc1_col, fc1_col_scale), swizzled=True)
            w2 = _make_mxfp8_storage(columnwise=(fc2_col, fc2_col_scale), swizzled=True)
        return _BackwardInputs(recv_storage, gemm_out, recv_topk_weights, None, w1, w2)

    def backward_buffers(self, rows, hidden, ffn, device, fc1_wgrad, fc2_wgrad):
        def empty(quantizer, cols):
            return quantizer.make_empty((rows, cols), dtype=torch.bfloat16, device=device)

        return (
            empty(
                self.combine_bwd_transport_columnwise if fc2_wgrad else self.combine_bwd_transport,
                hidden,
            ),
            empty(self.gemm_both if fc1_wgrad else self.gemm_rowwise, 2 * ffn),
            empty(self.gemm_columnwise, ffn) if fc2_wgrad else None,
        )

    def fc1_wgrad_input(self, recv_tokens, rows, hidden, device, *, bf16_fwd_wire: bool = False):
        if bf16_fwd_wire:
            # Columnwise copy with GEMM-swizzled scales was already written by the forward receive
            # quantizer; no requant is needed in backward.
            return recv_tokens
        x_col = self.gemm_columnwise.make_empty((rows, hidden), dtype=torch.bfloat16, device=device)
        return _make_mxfp8_storage(
            recv_tokens._rowwise_data,
            recv_tokens._rowwise_scale_inv,
            columnwise=(x_col._columnwise_data, x_col._columnwise_scale_inv),
            swizzled=True,
        )

    @staticmethod
    def release(saved, *, bf16_fwd_wire: bool = False):
        if saved.recv_tokens is None:
            return
        if bf16_fwd_wire:
            clear_tensor_data(
                saved.recv_tokens._columnwise_data, saved.recv_tokens._columnwise_scale_inv
            )
        else:
            clear_tensor_data(
                saved.recv_tokens._rowwise_data, saved.recv_tokens._rowwise_scale_inv
            )


def _bf16_dispatches(config: EpConfig, buffer, backward: bool) -> tuple[bool, bool]:
    """Whether forward dispatch and backward dY dispatch send BF16 rows (when transport recipe is
    None under MXFP8 GEMMs)."""
    if "NVTE_EP_OVERLAP_BF16_WIRE" in os.environ:
        raise RuntimeError(
            "NVTE_EP_OVERLAP_BF16_WIRE is no longer read: the EpConfig transport recipes choose the"
            " EP transport of FusedMoE (Megatron: moe_dispatch_fwd_dtype / moe_combine_bwd_dtype);"
            " unset it."
        )
    fwd = config.dispatch_fwd_quant_recipe is None
    bwd = config.combine_bwd_quant_recipe is None
    bf16 = [name for name, on in (("forward dispatch", fwd), ("backward dY dispatch", bwd)) if on]
    if bf16 and (fwd or backward):
        fix = (
            "; set dispatch_fwd_quant_recipe / combine_bwd_quant_recipe to MXFP8BlockScaling to"
            " send MXFP8 instead"
        )
        if buffer.eager:
            raise NotImplementedError(
                f"FusedMoE sends the {' and '.join(bf16)} in BF16 (transport recipe unset), which"
                f" needs a fixed receive capacity (recv_capacity_per_rank){fix}."
            )
        if config.drop_on_overflow:
            raise NotImplementedError(
                f"FusedMoE sends the {' and '.join(bf16)} in BF16 (transport recipe unset), which"
                f" does not support drop_on_overflow{fix}."
            )
    if (fwd, bwd) not in _PRINTED_TRANSPORTS:
        _PRINTED_TRANSPORTS.add((fwd, bwd))
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        print(
            f"[TE FusedMoE rank {rank}] EP transport: forward dispatch {'bf16' if fwd else 'mxfp8'},"
            f" backward dY dispatch {'bf16' if bwd else 'mxfp8'}",
            flush=True,
        )
    return fwd, bwd


def _require_contiguous(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not tensor.is_contiguous():
        raise ValueError(f"FusedMoE requires a contiguous {name}, got strides {tensor.stride()}.")
    return tensor


def _bf16_grad_output(grad_output) -> torch.Tensor:
    return maybe_dequantize(grad_output, torch.bfloat16).contiguous()


class _MXFP8WeightOperands(NamedTuple):
    """MXFP8 operands of a weight: rowwise and (for backward) columnwise; for discrete weights,
    each entry is a tuple ``(data_ptrs, scale_ptrs, columnwise)`` backed by keepalive tuples."""

    rowwise: Any
    columnwise: Any = None
    row_keepalive: Any = None
    col_keepalive: Any = None


def _mxfp8_quantizer(*, rowwise: bool, columnwise: bool, swizzled: bool) -> MXFP8Quantizer:
    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=rowwise, columnwise=columnwise)
    quantizer.internal = True
    quantizer.optimize_for_gemm = swizzled
    return quantizer


def _make_mxfp8_storage(
    rowwise: Optional[torch.Tensor] = None,
    rowwise_scale_inv: Optional[torch.Tensor] = None,
    *,
    columnwise: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    swizzled: bool = False,
) -> MXFP8TensorStorage:
    col_data, col_scale = columnwise if columnwise is not None else (None, None)
    return MXFP8TensorStorage(
        rowwise, rowwise_scale_inv, col_data, col_scale, DType.kFloat8E4M3, None, swizzled,
        fake_dtype=torch.bfloat16,
    )  # fmt: skip


def _mxfp8_weight_operands(
    fc_op: GroupedLinear,
    num_groups: int,
    columnwise: bool,
    quantizer_cache: dict,
    device: torch.device,
) -> _MXFP8WeightOperands:
    if not fc_op.single_grouped_weight:
        raw_weights = [getattr(fc_op, f"weight{i}") for i in range(num_groups)]
        dev = device or raw_weights[0].device
        quantizers = _weight_quantizers(fc_op, num_groups)
        for w in raw_weights:
            q = getattr(w, "_quantizer", None)
            if q is not None:
                q.set_usage(rowwise=True, columnwise=True if columnwise else None)
                if columnwise and getattr(w, "_columnwise_data", None) is None:
                    raise RuntimeError(
                        "FusedMoE needs columnwise data in the MXFP8 weight parameters."
                    )
        q_weights = _quantize_unquantized_weights(
            raw_weights, quantizers, rowwise=True, columnwise=columnwise
        )
        row_datas = [w._rowwise_data for w in q_weights]
        row_scales = [w._rowwise_scale_inv for w in q_weights]
        b_ptrs, sfb_ptrs, row_swizzled = (
            tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
                row_datas, row_scales, "mxfp8_rowwise", dev
            )
        )
        row_keepalive = (q_weights, row_datas, row_swizzled)
        if columnwise:
            col_datas = [w._columnwise_data for w in q_weights]
            col_scales = [w._columnwise_scale_inv for w in q_weights]
            col_b_ptrs, col_sfb_ptrs, col_swizzled = (
                tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
                    col_datas, col_scales, "mxfp8_columnwise", dev
                )
            )
            col_keepalive = (q_weights, col_datas, col_swizzled)
            return _MXFP8WeightOperands(
                (b_ptrs, sfb_ptrs, False),
                (col_b_ptrs, col_sfb_ptrs, True),
                row_keepalive=row_keepalive,
                col_keepalive=col_keepalive,
            )
        return _MXFP8WeightOperands((b_ptrs, sfb_ptrs, False), row_keepalive=row_keepalive)

    weight = fc_op.weight
    if weight.quantizer is not None:
        weight.quantizer.set_usage(rowwise=True, columnwise=True if columnwise else None)
        if columnwise and weight.columnwise_data is None:
            raise RuntimeError("FusedMoE needs columnwise data in the MXFP8 weight parameters.")
        weight = weight.copy()
        tex.grouped_swizzle_for_gemm(weight, rowwise=True, columnwise=columnwise)
    else:
        base = fc_op.get_quantizer("forward", 1)
        cached = quantizer_cache.get(columnwise)
        if cached is None or cached[0] is not base:
            quantizer = base.copy()
            quantizer.set_usage(rowwise=True, columnwise=columnwise)
            quantizer.optimize_for_gemm = True
            cached = quantizer_cache[columnwise] = (base, quantizer)
        quantizer = cached[1]
        weight = tex.group_quantize(
            weight.rowwise_data.view(weight.logical_shape), quantizer, num_groups, None
        )
    uint8 = torch.uint8
    return _MXFP8WeightOperands(
        _make_mxfp8_storage(weight.rowwise_data.view(uint8), weight.scale_inv, swizzled=True),
        (
            _make_mxfp8_storage(
                columnwise=(
                    weight.columnwise_data.view(uint8),
                    weight.columnwise_scale_inv,
                ),
                swizzled=True,
            )
            if columnwise
            else None
        ),
    )


def _bf16_weight_operand(fc_op: GroupedLinear, num_groups: int, device: torch.device):
    """Expert-major BF16 weight (packed) or ``(ptrs, keepalive)`` (discrete)."""
    if not fc_op.single_grouped_weight:
        weights = _bf16_per_expert_weights(fc_op, num_groups)
        materialized = [w.to(torch.bfloat16).contiguous() for w in weights]
        ptrs = _bf16_weight_ptrs(fc_op, num_groups, device, materialized)
        return ptrs, materialized
    return _bf16_packed_weight(fc_op, num_groups).to(torch.bfloat16)


def _routing_extras_internal(dispatch, fc1, activation, fc2) -> bool:
    channels = dispatch._extra_output_channels
    return (
        not any(dispatch._extra_output_to_caller)
        and channels[0] is not None
        and channels[1] is not None
        and fc1._extra_input_channels[0] == channels[0]
        and fc2._extra_input_channels[0] == channels[0]
        and activation._extra_input_channels[0] == channels[1]
    )


def _moe_overlap_unsupported_reason(
    config: EpConfig,
    ffn_hidden_size: int,
    *,
    params_dtype: torch.dtype,
    activation: str = "swiglu",
    glu_interleave_size: Optional[int] = None,
    bias: bool = False,
    single_grouped_weight: bool = False,
    recipe: Optional[Recipe] = None,
    primary_weights_in_fp8: bool = False,
) -> Optional[str]:
    """Why a window cannot run as one ``FusedMoE``, or ``None`` when it can."""
    if not FusedMoE.is_supported():
        return (
            "needs SM 10.0, 10.3 or 10.7, nvidia-cudnn-frontend 1.35.0 or newer and "
            "NVTE_MOE_OVERLAP=1"
        )
    if config.payload_dtype is not torch.bfloat16:
        return "needs a BF16 payload"
    if config.alignment != _TILE:
        return f"the EP alignment must be {_TILE}"
    if config.zero_copy:
        return "zero-copy EP is not supported"
    if recipe is not None:
        if not isinstance(recipe, MXFP8BlockScaling):
            return "quantized GEMMs other than MXFP8BlockScaling are not supported"
        if recipe.fp8_format != Format.E4M3 or recipe.backward_override is not None:
            return "MXFP8 needs fp8_format E4M3 and no backward_override"
        for name in ("dispatch_fwd_quant_recipe", "combine_bwd_quant_recipe"):
            transport_recipe = getattr(config, name)
            if transport_recipe is not None and not isinstance(transport_recipe, MXFP8BlockScaling):
                return (
                    f"MXFP8 FusedMoE needs {name} to be MXFP8BlockScaling or None (BF16 transport)"
                )
        if (
            config.dispatch_fwd_quant_recipe is None or config.combine_bwd_quant_recipe is None
        ) and config.recv_capacity_per_rank is None:
            return "BF16 EP transport into MXFP8 GEMMs needs a fixed recv_capacity_per_rank"
        if (
            config.dispatch_fwd_quant_recipe is None or config.combine_bwd_quant_recipe is None
        ) and config.drop_on_overflow:
            return "BF16 EP transport into MXFP8 GEMMs does not support drop_on_overflow"
        if config.hidden_dim % 512 != 0 or ffn_hidden_size % _TILE != 0:
            return f"MXFP8 needs hidden_dim a multiple of 512 and ffn_hidden_size of {_TILE}"
    elif (
        config.dispatch_fwd_quant_recipe is not None or config.combine_bwd_quant_recipe is not None
    ):
        return "BF16 FusedMoE cannot use a quantized EP transport recipe"
    if config.hidden_dim % _TILE != 0:
        return f"hidden_dim must be a multiple of {_TILE}"
    capacity = config.recv_capacity_per_rank
    if capacity is not None and capacity % _TILE != 0:
        return f"recv_capacity_per_rank must be a multiple of {_TILE}"
    if ffn_hidden_size % 64 != 0:
        return "ffn_hidden_size must be a multiple of 64"
    if activation == "situglu":
        if recipe is None or torch.cuda.get_device_capability() == (10, 7):
            return "SiTU-GLU FusedMoE requires MXFP8 on SM 10.0 / 10.3"
    elif activation != "swiglu":
        return "needs the SwiGLU or SiTU-GLU activation"
    if glu_interleave_size not in (_GLU_BLOCK, None):
        return f"needs glu_interleave_size {_GLU_BLOCK} or None"
    if glu_interleave_size is None and ffn_hidden_size % 128 != 0:
        return "glu_interleave_size None needs ffn_hidden_size to be a multiple of 128"
    if not single_grouped_weight and torch.cuda.get_device_capability() == (10, 7):
        return "discrete weights (single_grouped_weight=False) are supported on SM 10.0 / 10.3 only"
    if bias:
        return "biases are not supported"
    if params_dtype != torch.bfloat16:
        return "needs BF16 weights"
    if primary_weights_in_fp8 and recipe is None:
        return "quantized weight parameters need the MXFP8BlockScaling recipe"
    return None


def _window_unsupported_reason(
    dispatch, fc1, activation, fc2, combine, recipe=None
) -> Optional[str]:
    config = dispatch.config
    dtypes = {w.dtype for fc in (fc1, fc2) for w in fc._get_weight_tensors()}
    if isinstance(activation, ScaledSwiGLU):
        act_name = "swiglu"
    elif isinstance(activation, ScaledSiTUGLU):
        act_name = "situglu"
    else:
        act_name = type(activation).__name__
    reason = _moe_overlap_unsupported_reason(
        config,
        fc2.in_features,
        params_dtype=dtypes.pop() if len(dtypes) == 1 else None,
        activation=act_name,
        glu_interleave_size=activation.glu_interleave_size,
        bias=fc1.has_bias or fc2.has_bias,
        single_grouped_weight=fc1.single_grouped_weight and fc2.single_grouped_weight,
        recipe=recipe,
        primary_weights_in_fp8=any(
            getattr(w, "quantizer", None) is not None
            for fc in (fc1, fc2)
            for w in fc._get_weight_tensors()
        ),
    )
    if reason is not None:
        return reason
    if any(
        not isinstance(getattr(w, "quantizer", None), (type(None), MXFP8Quantizer))
        for fc in (fc1, fc2)
        for w in fc._get_weight_tensors()
    ):
        return "quantized weight parameters must be MXFP8"
    if combine.config != config:
        return "dispatch and combine must use the same EpConfig"
    if dispatch.buffer is not combine.buffer:
        return "dispatch and combine must share one EpBuffer"
    if not _routing_extras_internal(dispatch, fc1, activation, fc2):
        return "the dispatch extra outputs must feed the grouped MLP and not the caller"
    if any(is_distributed_weight(w) for fc in (fc1, fc2) for w in fc._get_weight_tensors()):
        return "distributed (sharded) weights are not supported"
    try:
        validate_grouped_mlp_dims(fc1, activation, fc2, allow_gate_then_up=True)
    except (TypeError, ValueError) as err:
        return str(err)
    if fc1.in_features != config.hidden_dim or fc2.out_features != config.hidden_dim:
        return "the GroupedLinear sizes do not match the EP hidden_dim"
    return None


_WINDOW = (
    MoeDispatch,
    GroupedLinear,
    (ScaledSwiGLU, ScaledClampedQGeGLU, ScaledSiTUGLU),
    GroupedLinear,
    MoeCombine,
)


def fuse_moe_overlap_ops(
    ops: list[FusibleOperation],
    *,
    recipe=None,
    **_unused,
) -> list[FusibleOperation]:
    """Fuse dispatch, grouped MLP and combine."""
    out = []
    idx = 0
    while idx < len(ops):
        window = ops[idx : idx + 5]
        if len(window) == len(_WINDOW) and all(map(isinstance, window, _WINDOW)):
            reason = _window_unsupported_reason(*window, recipe=recipe)
            if reason is None:
                out.append(FusedMoE(
                    dispatch=window[0], fc1=window[1], activation=window[2],
                    fc2=window[3], combine=window[4], recipe=recipe, _validated=True,
                ))  # fmt: skip
                idx += 5
                continue
            if _moe_overlap_enabled():
                raise RuntimeError(f"FusedMoE is not supported: {reason}.")
        out.append(ops[idx])
        idx += 1
    return out


register_forward_backward_fusion(fuse_moe_overlap_ops, prepend=True)
