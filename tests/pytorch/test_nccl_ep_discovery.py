# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""CPU checks of the NCCL EP library discovery, the MoE overlap toggle and the FusedMoE support
rules."""

import pytest

import transformer_engine
from transformer_engine.common.recipe import (
    DelayedScaling,
    Float8CurrentScaling,
    Format,
    MXFP8BlockScaling,
)


def _hide_packaged_library(monkeypatch):
    def _missing_library(_):
        raise FileNotFoundError

    monkeypatch.setattr(
        transformer_engine.common,
        "_get_shared_object_file",
        _missing_library,
    )


def test_nccl_ep_library_found_from_home(monkeypatch, tmp_path):
    home = tmp_path / "nccl_ep"
    library_dir = home / "lib"
    library_dir.mkdir(parents=True)
    (library_dir / "libnccl_ep.so.0.1").touch()

    monkeypatch.setenv("NCCL_EP_HOME", str(home))
    _hide_packaged_library(monkeypatch)
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: None)

    assert transformer_engine._nccl_ep_library_installed()


def test_nccl_ep_library_found_in_package(monkeypatch, tmp_path):
    library = tmp_path / "libnccl_ep.so"
    library.touch()

    monkeypatch.delenv("NCCL_EP_HOME", raising=False)
    monkeypatch.setattr(
        transformer_engine.common,
        "_get_shared_object_file",
        lambda _: library,
    )
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: None)

    assert transformer_engine._nccl_ep_library_installed()


def test_nccl_ep_library_found_by_dynamic_loader(monkeypatch):
    monkeypatch.delenv("NCCL_EP_HOME", raising=False)
    _hide_packaged_library(monkeypatch)
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: "libnccl_ep.so.0")

    assert transformer_engine._nccl_ep_library_installed()


def test_nccl_ep_library_not_found(monkeypatch):
    monkeypatch.delenv("NCCL_EP_HOME", raising=False)
    _hide_packaged_library(monkeypatch)
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: None)

    assert not transformer_engine._nccl_ep_library_installed()


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
def test_moe_overlap_toggle(monkeypatch, value, expected):
    from transformer_engine.pytorch import ep

    monkeypatch.setattr(ep.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ep, "get_device_compute_capability", lambda: (10, 0))
    monkeypatch.setattr(ep, "cudnn_frontend_supports_moe_overlap", lambda: True)
    if value is None:
        monkeypatch.delenv("NVTE_MOE_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("NVTE_MOE_OVERLAP", value)
    assert ep._moe_overlap_available() is expected


@pytest.mark.parametrize(
    "arch,fe_ok,expected",
    [((9, 0), True, False), ((10, 0), False, False), ((10, 3), True, True), ((10, 7), True, True)],
)
def test_moe_overlap_arch_and_cudnn_frontend(monkeypatch, arch, fe_ok, expected):
    from transformer_engine.pytorch import ep

    monkeypatch.setattr(ep.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ep, "get_device_compute_capability", lambda: arch)
    monkeypatch.setattr(ep, "cudnn_frontend_supports_moe_overlap", lambda: fe_ok)
    monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")
    assert ep._moe_overlap_available() is expected


@pytest.mark.parametrize("enabled,raises", [(None, False), ("0", False), ("1", True)])
def test_fuse_moe_overlap_ops_unsupported_system(monkeypatch, enabled, raises):
    from transformer_engine.pytorch.ops.fused import moe_overlap

    monkeypatch.setattr(moe_overlap, "_WINDOW", (object,) * 5)
    monkeypatch.setattr(
        moe_overlap,
        "_window_unsupported_reason",
        lambda *args, **kwargs: "needs SM 10.0, 10.3 or 10.7",
    )
    if enabled is None:
        monkeypatch.delenv("NVTE_MOE_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("NVTE_MOE_OVERLAP", enabled)
    ops = [object() for _ in range(5)]
    if raises:
        with pytest.raises(RuntimeError, match="FusedMoE is not supported"):
            moe_overlap.fuse_moe_overlap_ops(ops)
    else:
        assert moe_overlap.fuse_moe_overlap_ops(ops) == ops


def _overlap_ep_config(**overrides):
    from transformer_engine.pytorch.ep import EpConfig

    fields = dict(
        top_k=2,
        hidden_dim=1024,
        num_local_experts=4,
        max_tokens_per_rank=256,
        recv_capacity_per_rank=1024,
        ep_group=None,
        alignment=256,
    )
    fields.update(overrides)
    return EpConfig(**fields)


# The MXFP8 EP transport that an MXFP8 FusedMoE needs.
_MXFP8_TRANSPORT = {
    "dispatch_fwd_quant_recipe": MXFP8BlockScaling(),
    "combine_bwd_quant_recipe": MXFP8BlockScaling(),
}


@pytest.mark.parametrize(
    "config_overrides,reason_overrides,expected",
    [
        ({}, {}, None),
        ({"zero_copy": True}, {}, "zero-copy"),
        ({"recv_capacity_per_rank": 1152}, {}, "recv_capacity_per_rank must be a multiple of 256"),
        ({"alignment": 128}, {}, "alignment"),
        ({}, {"bias": True}, "biases are not supported"),
        ({}, {"single_grouped_weight": False}, "single_grouped_weight=True"),
        ({}, {"activation": "ScaledGeGLU"}, "SwiGLU"),
        ({}, {"glu_interleave_size": 16}, "glu_interleave_size 32"),
        ({}, {"glu_interleave_size": None}, None),
        (
            {},
            {"glu_interleave_size": None, "ffn_hidden_size": 192},
            "ffn_hidden_size to be a multiple of 128",
        ),
        (_MXFP8_TRANSPORT, {"recipe": MXFP8BlockScaling()}, None),
        (
            _MXFP8_TRANSPORT,
            {"recipe": MXFP8BlockScaling(), "glu_interleave_size": None},
            None,
        ),
        # An unset transport recipe is BF16, which the MXFP8 GEMMs cannot take.
        ({}, {"recipe": MXFP8BlockScaling()}, "dispatch_fwd_quant_recipe"),
        (
            {"dispatch_fwd_quant_recipe": Float8CurrentScaling()},
            {"recipe": MXFP8BlockScaling()},
            "dispatch_fwd_quant_recipe",
        ),
        (
            {**_MXFP8_TRANSPORT, "combine_bwd_quant_recipe": Float8CurrentScaling()},
            {"recipe": MXFP8BlockScaling()},
            "combine_bwd_quant_recipe",
        ),
        ({}, {"recipe": DelayedScaling()}, "other than MXFP8BlockScaling"),
        ({}, {"recipe": MXFP8BlockScaling(fp8_format=Format.HYBRID)}, "E4M3"),
        (
            {**_MXFP8_TRANSPORT, "hidden_dim": 768},
            {"recipe": MXFP8BlockScaling()},
            "multiple of 512",
        ),
        (
            {"dispatch_fwd_quant_recipe": MXFP8BlockScaling()},
            {},
            "BF16 FusedMoE cannot use a quantized EP transport recipe",
        ),
    ],
)
def test_moe_overlap_unsupported_reason(monkeypatch, config_overrides, reason_overrides, expected):
    """A window FusedMoE cannot run names the unsupported setting; a supported one has no reason."""
    import torch
    from transformer_engine.pytorch.ops.fused import moe_overlap

    monkeypatch.setattr(moe_overlap.FusedMoE, "is_supported", classmethod(lambda cls: True))
    kwargs = dict(
        ffn_hidden_size=1024,
        params_dtype=torch.bfloat16,
        glu_interleave_size=32,
        single_grouped_weight=True,
    )
    kwargs.update(reason_overrides)
    reason = moe_overlap._moe_overlap_unsupported_reason(
        _overlap_ep_config(**config_overrides), **kwargs
    )
    if expected is None:
        assert reason is None
    else:
        assert reason is not None and expected in reason


@pytest.mark.parametrize(
    "config",
    [
        {"sm_config": ("EpSmConfig", {"dispatch_fwd_num_sms": -1})},
        {"sm_config": ("EpSmConfig", {"combine_bwd_num_sms": -4})},
        {"overlap_config": ("EpOverlapConfig", {"combine_chunk_hidden": -256})},
        {"overlap_config": ("EpOverlapConfig", {"combine_push_last_chunk_sms": -1})},
        {"overlap_config": ("EpOverlapConfig", {"combine_reduce_last_chunk_sms": -1})},
        {"overlap_config": ("EpOverlapConfig", {"dispatch_chunk_tokens": -256})},
    ],
)
def test_ep_bootstrap_rejects_negative_budgets(config):
    """Negative SM budgets and chunk sizes are rejected before the EP group is touched."""
    from transformer_engine.pytorch import ep

    kwargs = {name: getattr(ep, cls)(**fields) for name, (cls, fields) in config.items()}
    with pytest.raises(ValueError, match="negative"):
        ep.ep_bootstrap(
            None,
            num_experts=8,
            max_tokens_per_rank=64,
            hidden_dim=512,
            num_topk=2,
            **kwargs,
        )
