# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused MoE layer with EP dispatch and combine overlapped with the grouped GEMMs."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, Optional

import torch

import transformer_engine_torch as tex
from ....common.recipe import Format, MXFP8BlockScaling
from ...constants import DType, MXFP8_BLOCK_SCALING_SIZE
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
    GroupedMLP_CuTeGEMMGLU,
    GroupedMLP_CuTeGEMMGLUBf16,
    _bf16_packed_weight,
    _compute_grad_params,
    _deterministic_algorithms_required,
    validate_grouped_mlp_dims,
)

# Recv rows are multiples of this tile, as are hidden_dim and the MXFP8 ffn_hidden_size.
_TILE = 256
# Each distinct recv-row count compiles a new GEMM, so eager rounds the recv rows up to a multiple
# of this to bound how many are compiled.
_EAGER_ROW_BUCKET = 1024
_SF_VEC = MXFP8_BLOCK_SCALING_SIZE
# Width of the FC1 gate and up blocks of the interleaved GLU layout.
_GLU_BLOCK = 32


class FusedMoE(FusedOperation):
    """MoeDispatch, GroupedLinear, ScaledSwiGLU, GroupedLinear and MoeCombine as one op.

    Pipeline: dispatch -> FC1 -> SwiGLU -> FC2 -> combine, with the dispatch overlapped with FC1
    and the combine overlapped with FC2, forward and backward.

    Requirements:
      - Packed weights (``single_grouped_weight=True``) without bias: BF16 parameters, or MXFP8
        primary weights (``quantized_model_init``) under ``MXFP8BlockScaling``.
      - ``ScaledSwiGLU`` with ``glu_interleave_size`` of 32 (the FC1 gate and up rows in
        alternating blocks of 32) or of ``None`` (the gate rows then the up rows, which needs an
        FFN size multiple of 128).
      - Contiguous forward inputs.
      - EP within one NVLink domain.
      - ``EpConfig`` ``alignment`` of 256, with the receive capacity a multiple of 256.
      - Recipe of none or ``MXFP8BlockScaling``.

    Notes:
      - With the overlap enabled (``NVTE_MOE_OVERLAP=1``), a ``Sequential`` of these ops that does
        not meet the requirements raises an error naming the reason, instead of running unfused.
      - The calls of an EP group must run on one CUDA stream.
      - With a fixed receive capacity the op can be captured in a CUDA graph after a warmup call;
        with eager receive sizing (no ``recv_capacity_per_rank``) it synchronizes the host and
        cannot be captured.
      - Without a recipe the routing weights are applied in the activation. Under
        ``MXFP8BlockScaling`` the GEMMs and the EP transport run in MXFP8 (an unset transport
        recipe defaults to MXFP8) and the routing weights scale the second GEMM's output. Their
        gradient goes to the dispatch's ``topk_weights`` either way.
      - The weights are prepared for the GEMMs (quantized to MXFP8) at each forward.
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
        activation: ScaledSwiGLU,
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
        # BF16 and MXFP8 differ in the EP transport, the GEMM operands, the tensors the backward
        # reads and the buffers it writes. One operands object per precision holds those
        # differences, so the forward and the backward read the same for both.
        self._operands = _MXFP8Operands() if self._mxfp8 else _Bf16Operands()
        # The FC1 gate and up rows are whole halves instead of alternating 32-row blocks.
        self._glu_gate_then_up = activation.glu_interleave_size is None
        self._weight_quantizers = {1: {}, 3: {}}
        # The dispatch and combine share one EpBuffer; it is read from basic_ops[0] at each forward.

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
        buffer = validate_ep_buffer("FusedMoE", self.basic_ops[0].config, self.basic_ops[0].buffer)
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

        operands = self._operands
        device = buffer.device
        hidden = buffer.hidden_dim
        tokens_per_expert = buffer.tokens_per_expert
        # Expert layout the GEMMs read: expert 0's start (0), then each expert's padded row end. One
        # element of front padding keeps the row ends (expert_token_offsets[1:]) 16-byte aligned.
        expert_token_offsets = torch.empty(
            buffer.num_local_experts + 2, dtype=torch.int64, device=device
        )[1:]
        if buffer.eager and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Eager FusedMoE reads the recv total on the host and cannot be captured in a"
                " CUDA graph; bootstrap EP with recv_capacity_per_rank."
            )
        fc1_weight, fc2_weight = (self._weight_operands(idx, backward) for idx in (1, 3))
        tokens, symm_input = operands.dispatch_input(_require_contiguous(input_, "input"), device)

        # Eager sizes the recv rows in whole buckets, so the number of compiled GEMMs stays bounded.
        recv_tokens, recv_topk_weights, gemm_out, act_out = tex.ep_dispatch_gemm_fwd(
            buffer.handle_mem, topk_idx, tokens, topk_weights, operands.forward_weight(fc1_weight),
            tokens_per_expert, expert_token_offsets, buffer.top_k, buffer.alignment,
            buffer.total_recv_tokens, buffer.recv_capacity_per_rank, _EAGER_ROW_BUCKET,
            *operands.recv_quantizers(), symm_input=symm_input,
            glu_gate_then_up=self._glu_gate_then_up,
        )  # fmt: skip
        rows = gemm_out.shape[0]
        expert_out = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        result = torch.empty(buffer.num_local_tokens, hidden, dtype=torch.bfloat16, device=device)
        tex.ep_combine_gemm_fwd(
            buffer.handle_mem, act_out, expert_token_offsets, operands.forward_weight(fc2_weight),
            expert_out, result, buffer.top_k, buffer.alignment, buffer.topk_idx_dtype,
            operands.combine_recv_topk_weights(recv_topk_weights),
        )  # fmt: skip

        row_tensors, other_tensors = operands.saved_tensors(
            recv_tokens, recv_topk_weights, gemm_out, act_out, fc1_weight, fc2_weight, backward
        )
        self._save_for_backward(
            basic_op_ctxs, buffer, row_tensors, other_tensors, topk_weights, expert_token_offsets
        )
        return result, [(tokens_per_expert, recv_topk_weights), (), (), (), ()]

    def _check_runtime_support(self) -> None:
        """Raise for a setting that can change between calls and the GEMMs do not support."""
        # TODO(phuonguyen): revisit once non-BF16 compute dtypes are supported.
        if torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != torch.bfloat16:
            raise RuntimeError("FusedMoE computes in BF16; keep the autocast dtype BF16.")
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        if fc1_op.need_backward_dw() or fc2_op.need_backward_dw():
            raise RuntimeError(
                "FusedMoE does not support delayed weight gradient computation"
                " (delay_wgrad_compute)."
            )

    def _save_for_backward(
        self, basic_op_ctxs, buffer, row_tensors, other_tensors, topk_weights, expert_token_offsets
    ):
        """Save the tensors the backward reads, when any output needs a gradient. The operands of
        the weight gradient of a frozen weight are not saved."""
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        fc1_ctx, fc2_ctx = basic_op_ctxs[1], basic_op_ctxs[3]
        if any(ctx.requires_grad for ctx in basic_op_ctxs):
            fc1_ctx.weight_requires_grad = fc1_op.weight.requires_grad
            fc2_ctx.weight_requires_grad = fc2_op.weight.requires_grad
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
            # Paged stashing keeps only the received rows of each row-sized tensor.
            mark_grouped_tensor(*(t for t in row_tensors if t is not None))
            # CPU offload takes the activations, as the unfused ops do, not the routing weights.
            # The weight copies saved for backward stay on the GPU, as in TE modules.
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
            # The backward GEMMs read the forward's expert layout.
            fc1_ctx.expert_token_offsets = expert_token_offsets

    def _weight_operands(self, idx, for_backward):
        """GEMM operands of the weight of the GroupedLinear at ``idx``, as ``_MXFP8WeightOperands``
        or the BF16 weight. The backward reads the columnwise MXFP8 operands, so it asks for them
        here. Prepared fresh at each forward."""
        fc_op = self.basic_ops[idx]
        if self._mxfp8:
            return _mxfp8_weight_operands(
                fc_op, fc_op.num_groups, for_backward, self._weight_quantizers[idx]
            )
        return _bf16_weight_operand(fc_op, fc_op.num_groups)

    def fuser_backward(
        self,
        basic_op_ctxs: list[OperationContext],
        grad_output: torch.Tensor,
        *,
        basic_op_grad_extra_outputs: list[tuple[Optional[torch.Tensor], ...]],
        **_unused,
    ):
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        dispatch_ctx, fc1_ctx, _, fc2_ctx, _ = basic_op_ctxs
        operands = self._operands
        saved = operands.backward_inputs(fc1_ctx.saved_tensors, (fc1_op, fc2_op))
        buffer = fc1_ctx.buffer
        device = buffer.device
        hidden = buffer.hidden_dim
        ffn = fc2_op.in_features
        rows = saved.gemm_out.shape[0]
        expert_token_offsets = fc1_ctx.expert_token_offsets
        grad_result = _bf16_grad_output(grad_output)
        num_tokens = grad_result.shape[0]
        grad_result, symm_input = operands.grad_input(grad_result, device)
        grad_params = functools.partial(self._grad_params, device=device)

        grad_expert_out, grad_gemm_out, act_columnwise = operands.backward_buffers(
            rows, hidden, ffn, device, fc1_ctx.weight_requires_grad, fc2_ctx.weight_requires_grad
        )
        grad_recv_topk_weights = torch.empty(rows, dtype=torch.float32, device=device)

        fc2_wgrad = _WgradOperands()
        fc2_grads = grad_params(
            fc2_op, fc2_ctx, saved.act_out if act_columnwise is None else act_columnwise, "FC2",
            fc2_wgrad,
        )  # fmt: skip
        tex.ep_combine_gemm_bwd(
            buffer.handle_mem, grad_result, saved.gemm_out, saved.recv_topk_weights,
            expert_token_offsets, saved.fc2_weight, grad_expert_out, grad_gemm_out,
            grad_recv_topk_weights, buffer.top_k, buffer.alignment, buffer.topk_idx_dtype,
            act_out=act_columnwise, symm_input=symm_input,
            deterministic=_deterministic_algorithms_required(),
            glu_gate_then_up=self._glu_gate_then_up, **fc2_wgrad,
        )  # fmt: skip

        # A later op that also reads the dispatch's routing weights delivers their gradient here;
        # fold it into the routing-weight gradient the dispatch backward scatters to topk_weights.
        # The reverse dispatch is a collective: every rank runs it, as a peer may need its gradient.
        grad_recv_topk_weights_extra = basic_op_grad_extra_outputs[0][1]
        if grad_recv_topk_weights_extra is not None:
            grad_recv_topk_weights.add_(grad_recv_topk_weights_extra.to(torch.float32))
        fc1_wgrad = _WgradOperands()
        fc1_grads = grad_params(
            fc1_op, fc1_ctx,
            operands.fc1_wgrad_input(saved.recv_tokens, rows, hidden, device)
            if fc1_ctx.weight_requires_grad
            else None,
            "FC1", fc1_wgrad,
        )  # fmt: skip
        grad_recv_tokens = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        grad_tokens = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device=device)
        grad_topk_weights = torch.empty(
            fc1_ctx.topk_weights_shape, dtype=torch.float32, device=device
        )
        tex.ep_dispatch_gemm_bwd(
            buffer.handle_mem, grad_gemm_out, grad_recv_topk_weights, expert_token_offsets,
            saved.fc1_weight, grad_recv_tokens, grad_tokens, grad_topk_weights, buffer.top_k,
            buffer.alignment, buffer.topk_idx_dtype, **fc1_wgrad,
        )  # fmt: skip
        if not dispatch_ctx.requires_grad:
            grad_tokens = grad_topk_weights = None

        operands.release(saved)
        # The routing-weight gradient is part of the dispatch's ``topk_weights`` gradient.
        return (
            grad_tokens,
            [(), fc1_grads, (), fc2_grads, ()],
            [(None, grad_topk_weights), (None,), (None,), (None,), (None,)],
        )

    def _grad_params(self, fc_op, ctx, wgrad_input, label, wgrad_args, *, device):
        """Parameter gradients of ``fc_op``, in registration order. The weight gradient is computed
        by the backward call: ``wgrad_args`` records its operands, with ``wgrad_input`` as the
        input. A frozen weight reads neither."""
        num_groups = fc_op.num_groups
        shape = (fc_op.out_features, fc_op.in_features)
        mxfp8 = self._mxfp8
        wgrad_kernel_fn = factory = None
        if ctx.weight_requires_grad:
            kernel_class = GroupedMLP_CuTeGEMMGLU if mxfp8 else GroupedMLP_CuTeGEMMGLUBf16
            wgrad_kernel_fn = kernel_class.grouped_gemm_wgrad_kernel()
            factory = wgrad_args.gemm_fn_factory(num_groups, shape)
        grads = _compute_grad_params(
            fc_op=fc_op, ctx=ctx, num_groups=num_groups, weight_shape=shape,
            grouped_x=wgrad_input, grouped_dy=None, dtype=torch.bfloat16, device=device,
            bias_grads=None, bias_grad_packed=None, label=label,
            cudnn_wgrad_kernel_fn=wgrad_kernel_fn, use_nvfp4=False,
            data_dtype=torch.float8_e4m3fn if mxfp8 else torch.bfloat16,
            scale_view_dtype=torch.float8_e8m0fnu if mxfp8 else None,
            sf_vec_size=_SF_VEC if mxfp8 else None,
            offsets=None, use_dense_single_group=False, wgrad_gemm_fn_factory=factory,
        )  # fmt: skip
        if ctx.weight_requires_grad:
            wgrad_args.require_recorded()
        return grads


class _BackwardInputs(NamedTuple):
    """Tensors the backward reads: the received rows, the FC1 output, the routing weights, the
    activation output (BF16 only, for the FC2 weight gradient) and the GEMM operands of the
    weights, columnwise for MXFP8."""

    recv_tokens: Any
    gemm_out: torch.Tensor
    recv_topk_weights: torch.Tensor
    act_out: Optional[torch.Tensor]
    fc1_weight: Any
    fc2_weight: Any


class _Bf16Operands:
    """Operands of the forward GEMM calls with BF16 GEMMs and EP transport."""

    # Positions in the saved row tensors: the inputs of the FC1 and FC2 weight gradients, which a
    # frozen weight does not need, and the activations CPU offload takes.
    fc1_wgrad_inputs = (0,)
    fc2_wgrad_inputs = (2,)
    offload_slots = (0, 1, 2)

    @staticmethod
    def dispatch_input(input_, device):
        """Dispatch input and whether the dispatch reads it in place from a symm-mem window."""
        del device
        return input_, False

    @staticmethod
    def grad_input(grad, device):
        """Backward combine input (the result gradient), as ``dispatch_input``."""
        del device
        return grad, False

    @staticmethod
    def forward_weight(weight):
        """GEMM operand of a weight."""
        return weight

    @staticmethod
    def recv_quantizers():
        """Quantizers of the recv tokens and the activation output: none, as they are BF16."""
        return None, None

    @staticmethod
    def combine_recv_topk_weights(recv_topk_weights):
        """Routing weights the combine GEMM call scales its output rows with: none, as the
        activation applies them."""
        del recv_topk_weights

    @staticmethod
    def saved_tensors(
        recv_tokens, recv_topk_weights, gemm_out, act_out, fc1_weight, fc2_weight, backward
    ):
        """Row-sized tensors and the other tensors saved for the backward."""
        del fc1_weight, fc2_weight, backward
        # The BF16 SwiGLU backward GEMM cannot write the SwiGLU output, so the FC2 wgrad reads it.
        return (recv_tokens, gemm_out, act_out, recv_topk_weights), ()

    @staticmethod
    def backward_inputs(saved, fc_ops):
        """Backward inputs from the saved tensors; the weights are read from ``fc_ops`` again."""
        recv_tokens, gemm_out, act_out, recv_topk_weights = saved
        fc1_weight, fc2_weight = (_bf16_weight_operand(fc_op, fc_op.num_groups) for fc_op in fc_ops)
        return _BackwardInputs(
            recv_tokens, gemm_out, recv_topk_weights, act_out, fc1_weight, fc2_weight
        )

    @staticmethod
    def backward_buffers(rows, hidden, ffn, device, fc1_wgrad, fc2_wgrad):
        """Buffers the backward calls write: the gradients of the FC2 input (expert output) and of
        the FC1 output, and no columnwise activation."""
        del fc1_wgrad, fc2_wgrad
        return (
            torch.empty(rows, hidden, dtype=torch.bfloat16, device=device),
            torch.empty(rows, 2 * ffn, dtype=torch.bfloat16, device=device),
            None,
        )

    @staticmethod
    def fc1_wgrad_input(recv_tokens, rows, hidden, device):
        """Input of the FC1 weight gradient."""
        del rows, hidden, device
        return recv_tokens

    @staticmethod
    def release(saved):
        """Free the saved tensors the backward is done with."""
        clear_tensor_data(saved.recv_tokens, saved.act_out)


class _MXFP8Operands:
    """Operands of the forward GEMM calls with MXFP8 GEMMs and EP transport."""

    fc1_wgrad_inputs = (0, 1)
    fc2_wgrad_inputs = ()
    offload_slots = (0, 1, 2)

    def __init__(self) -> None:
        # Transport tensors have compact scales, GEMM operands GEMM-swizzled ones. Each direction
        # has its own transport quantizer, independent of the GEMM operands'.
        self.dispatch_transport = _mxfp8_quantizer(rowwise=True, columnwise=False, swizzled=False)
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
        """Forward dispatch input quantized to MXFP8, and whether the dispatch reads it in place
        from a symm-mem window: the quantized rows are in the window whenever it exists, alike on
        every rank."""
        return self._transport_input(input_, self.dispatch_transport, device)

    def grad_input(self, grad, device):
        """Backward combine input (the result gradient), as ``dispatch_input``."""
        return self._transport_input(grad, self.combine_bwd_transport, device)

    @staticmethod
    def _transport_input(input_, quantizer, device):
        window = _sym_dispatch_buffers(device, quantizer)
        quantized, _ = quantize_for_ep(input_, quantizer, window)
        return quantized, window is not None

    @staticmethod
    def forward_weight(weight):
        """Rowwise MXFP8 operand of a weight."""
        return weight.rowwise

    def recv_quantizers(self):
        """Quantizers of the MXFP8 recv tokens and activation output."""
        return self.dispatch_transport, self.gemm_rowwise

    @staticmethod
    def combine_recv_topk_weights(recv_topk_weights):
        """The routing weights scale the second GEMM's output rows."""
        return recv_topk_weights

    @staticmethod
    def saved_tensors(
        recv_tokens, recv_topk_weights, gemm_out, act_out, fc1_weight, fc2_weight, backward
    ):
        """Tensors saved for the backward; the FC2 dgrad recomputes the SwiGLU output for the FC2
        wgrad, so it is not saved."""
        del act_out
        return (
            recv_tokens._rowwise_data,
            recv_tokens._rowwise_scale_inv,
            gemm_out,
            recv_topk_weights,
        ), (
            (
                fc1_weight.columnwise._columnwise_data,
                fc1_weight.columnwise._columnwise_scale_inv,
                fc2_weight.columnwise._columnwise_data,
                fc2_weight.columnwise._columnwise_scale_inv,
            )
            if backward
            else ()
        )

    @staticmethod
    def backward_inputs(saved, fc_ops):
        """Backward inputs from the saved tensors, which hold the columnwise weights."""
        del fc_ops
        (
            recv_data, recv_scale, gemm_out, recv_topk_weights, fc1_col, fc1_col_scale, fc2_col,
            fc2_col_scale,
        ) = saved  # fmt: skip
        return _BackwardInputs(
            _make_mxfp8_storage(recv_data, recv_scale),
            gemm_out,
            recv_topk_weights,
            None,
            _make_mxfp8_storage(columnwise=(fc1_col, fc1_col_scale), swizzled=True),
            _make_mxfp8_storage(columnwise=(fc2_col, fc2_col_scale), swizzled=True),
        )

    def backward_buffers(self, rows, hidden, ffn, device, fc1_wgrad, fc2_wgrad):
        """Buffers the backward calls write: the gradients of the FC2 input (expert output) and of
        the FC1 output, and the columnwise activation for the FC2 weight gradient. The columnwise
        parts are the operands of the weight gradients, so a frozen weight does not get them."""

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

    def fc1_wgrad_input(self, recv_tokens, rows, hidden, device):
        """Input of the FC1 weight gradient: the received rows, whose columnwise data the call
        writes from their rowwise copy. The rowwise half keeps compact scales although the storage
        is marked swizzled."""
        x_col = self.gemm_columnwise.make_empty((rows, hidden), dtype=torch.bfloat16, device=device)
        return _make_mxfp8_storage(
            recv_tokens._rowwise_data,
            recv_tokens._rowwise_scale_inv,
            columnwise=(x_col._columnwise_data, x_col._columnwise_scale_inv),
            swizzled=True,
        )

    @staticmethod
    def release(saved):
        """Free the saved tensors the backward is done with."""
        clear_tensor_data(saved.recv_tokens._rowwise_data, saved.recv_tokens._rowwise_scale_inv)


def _require_contiguous(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Forward inputs must already be contiguous; making them contiguous here would hide a copy."""
    if not tensor.is_contiguous():
        raise ValueError(f"FusedMoE requires a contiguous {name}, got strides {tensor.stride()}.")
    return tensor


def _bf16_grad_output(grad_output) -> torch.Tensor:
    """Contiguous BF16 gradient of the combine output; a quantized gradient is dequantized."""
    return maybe_dequantize(grad_output, torch.bfloat16).contiguous()


class _WgradOperands(dict):
    """Operands of a weight gradient the overlapped backward call computes itself, as the keyword
    arguments of that call. The shared grouped-MLP backward runs as usual and owns main_grad
    accumulation, frozen weights and the gradient order; its GEMM function records the operands
    here instead of launching a GEMM. Empty, and so passing nothing, for a frozen weight."""

    def gemm_fn_factory(self, num_groups: int, weight_shape) -> Callable:
        """Wgrad factory that records the operands of a weight of shape ``weight_shape``."""

        def factory(accumulate: bool) -> Callable:
            def gemm_fn(wgrad_input, grouped_dy, wgrad_output):
                del grouped_dy
                self.update(
                    wgrad_input=wgrad_input,
                    weight_grad=wgrad_output.rowwise_data.view(num_groups, *weight_shape),
                    accumulate_weight_grad=accumulate,
                )

            return gemm_fn

        return factory

    def require_recorded(self) -> None:
        """Raise unless the GEMM function ran: the call would otherwise skip the gradient."""
        if "weight_grad" not in self:
            raise RuntimeError("FusedMoE: the weight-gradient GEMM function was not called.")


class _MXFP8WeightOperands(NamedTuple):
    """MXFP8 operands of a weight [num_groups, out_features, in_features]: rowwise and, when
    prepared for the backward, columnwise."""

    rowwise: MXFP8TensorStorage
    columnwise: Optional[MXFP8TensorStorage] = None


def _mxfp8_quantizer(*, rowwise: bool, columnwise: bool, swizzled: bool) -> MXFP8Quantizer:
    """E4M3 quantizer of the MXFP8 EP transport and GEMM operands; it makes internal storages."""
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
    """MXFP8 storage of rowwise data and scales and, as a (data, scales) pair, columnwise ones."""
    col_data, col_scale = columnwise if columnwise is not None else (None, None)
    return MXFP8TensorStorage(
        rowwise, rowwise_scale_inv, col_data, col_scale, DType.kFloat8E4M3, None, swizzled,
        fake_dtype=torch.bfloat16,
    )  # fmt: skip


def _mxfp8_weight_operands(
    fc_op: GroupedLinear, num_groups: int, columnwise: bool, quantizer_cache: dict
) -> _MXFP8WeightOperands:
    """MXFP8 GEMM operands of the weight, with the columnwise ones when asked; data is flat and the
    bindings shape it as [num_groups, out_features, in_features]. BF16 weights are quantized with
    GEMM-swizzled scales; the scales of MXFP8 weight parameters are swizzled into a copy.
    ``quantizer_cache`` keeps the quantizer copy of BF16 weights per direction until the op's
    quantizer changes, as after a recipe change."""
    weight = fc_op.weight
    if weight.quantizer is not None:
        # Only add usages, never drop: later weight updates keep what this op needs.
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


def _bf16_weight_operand(fc_op: GroupedLinear, num_groups: int) -> torch.Tensor:
    """Expert-major BF16 weight of a packed GroupedLinear weight, cast when its data has another
    dtype, as after ``Module.to(torch.bfloat16)`` on FP32 weights."""
    return _bf16_packed_weight(fc_op, num_groups).to(torch.bfloat16)


def _routing_extras_internal(dispatch, fc1, activation, fc2) -> bool:
    """Whether tokens_per_expert and the routing weights flow from the dispatch to the MLP."""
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
    """Why a ``Sequential`` of ``MoeDispatch``, ``GroupedLinear``, ``ScaledSwiGLU``,
    ``GroupedLinear`` and ``MoeCombine`` built with these settings does not run as one
    ``FusedMoE``, or ``None`` when it does. It checks the device and the static settings; those
    that can change between calls are checked when the op runs.

    Parameters
    ----------
    config : EpConfig
        EP configuration shared by the dispatch and the combine.
    ffn_hidden_size : int
        Output features of the activation, input features of the second GroupedLinear.
    params_dtype : torch.dtype
        Dtype of the GroupedLinear weights.
    activation : str, default = "swiglu"
        Activation between the GroupedLinear ops.
    glu_interleave_size : int, optional
        ``glu_interleave_size`` of the ``ScaledSwiGLU``: 32 or ``None``. ``None`` stores the FC1
        gate rows then the up rows and needs an ``ffn_hidden_size`` multiple of 128.
    bias : bool, default = ``False``
        Whether the GroupedLinear ops have biases.
    single_grouped_weight : bool, default = ``False``
        ``single_grouped_weight`` of the GroupedLinear ops.
    recipe : Recipe, optional
        Quantization recipe the ops run under, ``None`` for BF16. Under ``MXFP8BlockScaling`` the
        EP transport of each direction is MXFP8: ``config``'s ``dispatch_fwd_quant_recipe`` and
        ``combine_bwd_quant_recipe`` must be MXFP8BlockScaling or unset, which defaults to MXFP8.
    primary_weights_in_fp8 : bool, default = ``False``
        Whether the GroupedLinear weights are quantized parameters (``quantized_model_init``).
        They must be MXFP8 and need the ``MXFP8BlockScaling`` recipe.
    """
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
        # An unset transport recipe defaults to MXFP8; another recipe is not supported yet.
        for name in ("dispatch_fwd_quant_recipe", "combine_bwd_quant_recipe"):
            transport_recipe = getattr(config, name)
            if transport_recipe is not None and not isinstance(transport_recipe, MXFP8BlockScaling):
                return (
                    f"MXFP8 FusedMoE needs {name} to be MXFP8BlockScaling or unset; an EP"
                    " transport other than MXFP8 with MXFP8 GEMMs is not supported yet"
                )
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
    if activation != "swiglu":
        return "needs the SwiGLU activation"
    if glu_interleave_size not in (_GLU_BLOCK, None):
        return f"needs glu_interleave_size {_GLU_BLOCK} or None"
    if glu_interleave_size is None and ffn_hidden_size % 128 != 0:
        return "glu_interleave_size None needs ffn_hidden_size to be a multiple of 128"
    if not single_grouped_weight:
        return "needs single_grouped_weight=True"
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
    """Why a window cannot use the overlapped ops, or ``None`` when it can."""
    config = dispatch.config
    dtypes = {w.dtype for fc in (fc1, fc2) for w in fc._get_weight_tensors()}
    reason = _moe_overlap_unsupported_reason(
        config,
        fc2.in_features,
        params_dtype=dtypes.pop() if len(dtypes) == 1 else None,
        activation="swiglu" if isinstance(activation, ScaledSwiGLU) else type(activation).__name__,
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
        not isinstance(getattr(fc.weight, "quantizer", None), (type(None), MXFP8Quantizer))
        for fc in (fc1, fc2)
    ):
        return "quantized weight parameters must be MXFP8"
    if combine.config != config:
        return "dispatch and combine must use the same EpConfig"
    if dispatch.buffer is not combine.buffer:
        return "dispatch and combine must share one EpBuffer"
    if not _routing_extras_internal(dispatch, fc1, activation, fc2):
        return "the dispatch extra outputs must feed the grouped MLP and not the caller"
    if any(is_distributed_weight(fc.weight) for fc in (fc1, fc2)):
        return "distributed (sharded) weights are not supported"
    try:
        validate_grouped_mlp_dims(fc1, activation, fc2, allow_gate_then_up=True)
    except (TypeError, ValueError) as err:
        return str(err)
    if fc1.in_features != config.hidden_dim or fc2.out_features != config.hidden_dim:
        return "the GroupedLinear sizes do not match the EP hidden_dim"
    return None


# The GLU activations of the grouped MLP; the unsupported ones are rejected with a reason.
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
    """Fuse dispatch, grouped MLP and combine. A window that cannot be fused raises when the
    overlap is enabled, also on a system that cannot run it, and keeps the unfused ops otherwise."""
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
            # Without the overlap enabled the unfused ops are the expected ones.
            if _moe_overlap_enabled():
                raise RuntimeError(f"FusedMoE is not supported: {reason}.")
        out.append(ops[idx])
        idx += 1
    return out


register_forward_backward_fusion(fuse_moe_overlap_ops, prepend=True)
