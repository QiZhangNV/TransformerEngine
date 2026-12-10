# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""EP receive quantizer: MXFP8 of the BF16 rows a dispatch delivers, ahead of its GEMM.

A dispatch that sends BF16 publishes one flag per slot of ``slot_rows`` received rows
(``flags[s] == s`` once the slot is complete, -1 before). This kernel quantizes each complete slot
with TE's MXFP8 rule, rowwise (E4M3 data, compact E8M0 scales, one per 32 columns of a row) and,
with ``columnwise``, also columnwise from the same BF16 values (E4M3 data, one scale per 32 rows of
a column, scales GEMM-swizzled per expert slab), and then publishes the slot to the GEMM behind it
(``ready[s] = s``), so the GEMM reads MXFP8 rows while the dispatch is still running. A slot's
columnwise data is written before the slot is published: once the GEMM has completed, which it does
after every slot is published, the columnwise copy is complete and visible to the kernels behind it.
Operands: ``x`` [rows, cols] BF16, ``codes`` [rows, cols] E4M3, ``scales`` [rows * cols / 32] E8M0,
with ``columnwise`` ``col_codes`` and ``col_scales`` of the same sizes, ``expert_row_ends``
[experts] int64 (every slab a multiple of ``slot_rows`` rows), ``flags`` [2 * slots] int32 (the
dispatch flags, then a completion count per slot; all -1 before the call), ``ready`` [slots] int32
(-1 before the call), stream, where slots = rows / slot_rows.

A launch is a persistent grid of ``num_ctas`` CTAs, each holding a whole SM (it asks for all of the
SM's shared memory), a programmatic dependent of the dispatch that lets the GEMM start at once. It
waits for the last expert row end (a dispatch may write it), then every warp claims units of
complete slots in any order: a claim adds 1 to the slot's flag, which stays at least 0 for other
readers of the dispatch flags. A unit is 32 rows, one block of rows for the columnwise scales.
Rowwise only, a warp streams its unit through shared memory with cp.async, a segment of a row per
stage, and quantizes one stage while the next loads. With ``columnwise``, the warp goes through
the unit a tile of 256 columns at a time: it stages the tile in shared memory, quantizes its rows
as they land while keeping the column amaxes, then quantizes the columns, handing each group of
rows it is done with to the next tile's loads. The warp that completes a slot's last unit
publishes it. CTA 0 waits for the kernel before it at exit, so the grid completes after it.
"""

import math
from dataclasses import dataclass
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64, Uint8, Uint32, cute
from cutlass.experimental.primitives import cvt_packfloat_f32

from ._loader import (
    SF_VEC_SIZE,
    compile_launch,
    device_smem_optin,
    fake_tensor,
    fp8_fake,
    import_gemm_modules,
    register_function,
)

# Max warps per CTA (1024 threads); each claims and quantizes units on its own.
NUM_WARPS = 32
# BF16 values a lane reads per access (16 bytes), and the lanes that share a scale block.
VEC = 8
BLOCK_LANES = SF_VEC_SIZE // VEC
# Columns of a row that one warp access covers, and its bytes.
CHUNK_COLUMNS = 32 * VEC
CHUNK_BYTES = 2 * CHUNK_COLUMNS
# Stages of a warp's cp.async pipeline for rowwise quantization.
STAGES = 2
# Rows of a claimed unit.
UNIT_ROWS = 32
# Columnwise: commit groups of a tile's rows (each warp stages a UNIT_ROWS x CHUNK_COLUMNS tile).
TILE_GROUPS = 4
# fp32(1 / 448), the reciprocal of the largest E4M3 value.
E4M3_MAX_RCP = 1.0 / 448.0
# No lane: a warp reduction's answer when no lane has a candidate.
NO_LANE = 32


@dataclass(frozen=True)
class Mxfp8RowQuantConfig:
    """Static configuration of one compiled receive quantizer."""

    rows: int  # receive capacity in rows
    cols: int  # columns, a multiple of CHUNK_COLUMNS
    num_experts: int  # local experts
    slot_rows: int  # rows per dispatch flag, a multiple of UNIT_ROWS
    num_ctas: int  # persistent CTAs, one per SM
    columnwise: bool = False  # also write the columnwise copy (slabs a multiple of 128 rows)


class _Mxfp8RowQuantKernel:
    """Rowwise MXFP8 of a ``cfg`` receive buffer as its slots complete."""

    def __init__(self, cfg: Mxfp8RowQuantConfig, smem_bytes: int):
        self.cfg = cfg
        self.smem_bytes = smem_bytes
        chunks = cfg.cols // CHUNK_COLUMNS
        self.units_per_slot = cfg.slot_rows // UNIT_ROWS
        if cfg.columnwise:
            # A warp stages one tile of its unit (UNIT_ROWS x CHUNK_COLUMNS = 16 KB) at a time.
            self.warp_bytes = UNIT_ROWS * CHUNK_BYTES
            self.num_warps = min(NUM_WARPS, smem_bytes // self.warp_bytes)
            assert self.num_warps >= 1, (cfg, smem_bytes)
            self.segment_chunks = 1
        else:
            # Rowwise: fit as many 512B chunks per stage as possible for NUM_WARPS warps
            # (fall back to fewer warps if smem_bytes is too small for 1 chunk across NUM_WARPS).
            min_warp_bytes = STAGES * CHUNK_BYTES
            self.num_warps = min(NUM_WARPS, smem_bytes // min_warp_bytes)
            assert self.num_warps >= 1, (cfg, smem_bytes)
            max_seg = smem_bytes // (self.num_warps * min_warp_bytes)
            self.segment_chunks = max(
                c for c in range(1, min(chunks, max_seg) + 1) if chunks % c == 0
            )
            self.warp_bytes = STAGES * self.segment_chunks * CHUNK_BYTES
        assert self.num_warps * self.warp_bytes <= smem_bytes, (cfg, smem_bytes)
        scheduler = import_gemm_modules("moe_streaming_input_block_tile_scheduler")[0]
        self.spin_until_at_least = scheduler._spin_until_at_least

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        codes: cute.Pointer,
        scales: cute.Pointer,
        col_codes: Optional[cute.Pointer],
        col_scales: Optional[cute.Pointer],
        expert_row_ends: cute.Pointer,
        flags: cute.Pointer,
        ready: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(x, codes, scales, col_codes, col_scales, expert_row_ends, flags, ready).launch(
            grid=[self.cfg.num_ctas, 1, 1],
            block=[32 * self.num_warps, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        codes: cute.Pointer,
        scales: cute.Pointer,
        col_codes: Optional[cute.Pointer],
        col_scales: Optional[cute.Pointer],
        expert_row_ends: cute.Pointer,
        flags: cute.Pointer,
        ready: cute.Pointer,
    ):
        """Claim and quantize units until every unit of the received slots is claimed."""
        cfg = self.cfg
        units_per_slot = self.units_per_slot
        cute.arch.griddepcontrol_launch_dependents()
        stages = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint8, cute.make_layout((self.num_warps * self.warp_bytes,)), byte_alignment=128
        )
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = tidx % 32
        worker = bidx * self.num_warps + tidx // 32
        if cutlass.const_expr(cfg.columnwise):
            # Columnwise scales are indexed per expert slab: acquire every expert row end across
            # the warp (dropping stale L1), matching the GEMM signal scheduler's layout wait.
            num_experts = cfg.num_experts
            for j in cutlass.range_constexpr((num_experts + 31) // 32):
                idx = cutlass.min(lane + j * 32, num_experts - 1)
                self.spin_until_at_least(expert_row_ends + idx, Int32(0), dtype=Int64)
            cute.arch.sync_warp()
        # The received rows, padded: the last expert row end (int64).
        total_rows = self.spin_until_at_least(
            expert_row_ends + (cfg.num_experts - 1), Int32(0), dtype=Int64
        )
        num_slots = total_rows // cfg.slot_rows
        done_counts = flags + cfg.rows // cfg.slot_rows
        # Each warp scans 32 slots at a time from its cursor, its start spread over the slots. A
        # scan of every slot that claims nothing and sees no unclaimed unit ends the warp.
        cursor = worker * num_slots // (cfg.num_ctas * self.num_warps)
        scanned = Int32(0)
        open_seen = Int32(0)
        running = num_slots > 0
        while running:
            slot = (cursor + lane) % num_slots
            in_scan = scanned + lane < num_slots
            flag = cute.arch.load(flags + slot, Int32, sem="relaxed", scope="gpu")
            claimed = flag - slot
            claimable = in_scan and flag >= 0 and claimed < units_per_slot
            unclaimed = in_scan and (flag < 0 or claimed < units_per_slot)
            open_seen = open_seen | cute.arch.warp_redux_sync(
                cutlass.select_(unclaimed, Int32(1), Int32(0)), "or"
            )
            pick = cute.arch.warp_redux_sync(
                cutlass.select_(claimable, lane, Int32(NO_LANE)), "min"
            )
            if pick < NO_LANE:
                unit_slot = cute.arch.shuffle_sync(slot, offset=pick)
                before = Int32(0)
                if lane == pick:
                    before = cute.arch.atomic_add(
                        flags + unit_slot, Int32(1), sem="acq_rel", scope="gpu"
                    )
                unit = cute.arch.shuffle_sync(before, offset=pick) - unit_slot
                if unit < units_per_slot:
                    # Every lane acquires the slot's rows (the flag is at least 0 from now on).
                    self.spin_until_at_least(flags + unit_slot, Int32(0))
                    if cutlass.const_expr(cfg.columnwise):
                        self.quantize_unit_tiles(
                            x,
                            codes,
                            scales,
                            col_codes,
                            col_scales,
                            expert_row_ends,
                            stages.iterator,
                            (tidx // 32) * self.warp_bytes,
                            unit_slot * cfg.slot_rows + unit * UNIT_ROWS,
                            lane,
                        )
                    else:
                        self.quantize_rows(
                            x,
                            codes,
                            scales,
                            stages.iterator,
                            (tidx // 32) * self.warp_bytes,
                            unit_slot * cfg.slot_rows + unit * UNIT_ROWS,
                            lane,
                        )
                    self.publish(done_counts, ready, unit_slot, lane)
                cursor = unit_slot
                scanned = Int32(0)
                open_seen = Int32(0)
            else:
                cursor = (cursor + 32) % num_slots
                scanned = scanned + 32
                if scanned >= num_slots:
                    running = open_seen != 0
                    scanned = Int32(0)
                    open_seen = Int32(0)
        if bidx == 0:
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def quantize_rows(
        self,
        x: cute.Pointer,
        codes: cute.Pointer,
        scales: cute.Pointer,
        stages: cute.Pointer,
        warp_stage_bytes: Int32,
        first_row: Int32,
        lane: Int32,
    ):
        """Quantize UNIT_ROWS rows from ``first_row``, a segment (``segment_chunks`` chunks of 256
        columns of a row) at a time: the warp stages segments in shared memory with cp.async,
        STAGES deep, each lane its own 16 bytes of each chunk, and quantizes one while the next
        loads. The 4 lanes of a 32-column block share its scale."""
        # pylint: disable=too-many-locals
        cols = self.cfg.cols
        seg = self.segment_chunks
        segments_per_row = cols // CHUNK_COLUMNS // seg
        num_segments = UNIT_ROWS * segments_per_row
        store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=8 * VEC)
        r_in = cute.make_rmem_tensor((VEC // 2,), Uint32)
        r_bf16 = cute.recast_tensor(r_in, BFloat16)
        r_values = cute.make_rmem_tensor((VEC,), Float32)
        r_out = cute.make_rmem_tensor((VEC // 4,), Uint32)
        out_e4m3 = cute.recast_tensor(r_out, Float8E4M3FN)
        multiplier_bits = cute.make_rmem_tensor((1,), Int32)
        multiplier = cute.recast_tensor(multiplier_bits, Float32)
        broadcast = cute.make_layout((VEC,), stride=(0,))
        out_words = cute.make_layout((VEC // 4,))
        scale_cols = cols // SF_VEC_SIZE

        for s in cutlass.range_constexpr(STAGES - 1):
            self.load_segment(x, stages, warp_stage_bytes, first_row, Int32(s), Int32(s), lane)
        for segment in cutlass.range(num_segments, unroll=1):
            ahead = segment + (STAGES - 1)
            if ahead < num_segments:
                self.load_segment(
                    x, stages, warp_stage_bytes, first_row, ahead, ahead % STAGES, lane
                )
            else:
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(STAGES - 1)
            stage = segment % STAGES
            row = Int64(first_row + segment // segments_per_row)
            first_column = (segment % segments_per_row) * (seg * CHUNK_COLUMNS) + lane * VEC
            row_offset = row * cols
            scale_row = scales + row * scale_cols
            for c in cutlass.range_constexpr(seg):
                cute.autovec_copy(self.stage_word(stages, warp_stage_bytes, stage, c, lane), r_in)
                r_values.store(r_bf16.load().to(Float32))
                # The block's amax ignores NaN; its other columns sit in the neighboring lanes.
                amax = Float32(0.0)
                for i in cutlass.range_constexpr(VEC):
                    amax = cute.arch.fmax(amax, abs(r_values[i]))
                for k in cutlass.range_constexpr(int(math.log2(BLOCK_LANES))):
                    amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << k))
                scaled_amax = amax * E4M3_MAX_RCP
                # E8M0 rounded up; its reciprocal 2^(127 - s), 2^-127 (a denormal) for s = 254.
                scale = (
                    cvt_packfloat_f32(
                        scaled_amax, scaled_amax, 0, "ue8m0x2", rnd="rp", sat="satfinite"
                    )
                    & 0xFF
                )
                multiplier_bits[0] = cutlass.max((Int32(254) - scale) << 23, Int32(0x00400000))
                out_e4m3.store(
                    (r_values.load() * cute.make_tensor(multiplier.iterator, broadcast).load()).to(
                        Float8E4M3FN
                    )
                )
                column = first_column + c * CHUNK_COLUMNS
                cute.copy(
                    store,
                    r_out,
                    cute.make_tensor(
                        cute.recast_ptr(
                            codes + cute.assume(row_offset + column, divby=VEC), dtype=Uint32
                        ),
                        out_words,
                    ),
                )
                if lane % BLOCK_LANES == 0:
                    word = cute.make_tensor(
                        scale_row + column // SF_VEC_SIZE, cute.make_layout((1,))
                    )
                    word[0] = Uint8(scale)

    @cute.jit
    def quantize_unit_tiles(
        self,
        x: cute.Pointer,
        codes: cute.Pointer,
        scales: cute.Pointer,
        col_codes: cute.Pointer,
        col_scales: cute.Pointer,
        expert_row_ends: cute.Pointer,
        stages: cute.Pointer,
        warp_offset: Int32,
        first_row: Int32,
        lane: Int32,
    ):
        """Quantize the UNIT_ROWS rows from ``first_row`` rowwise and columnwise, a tile of
        CHUNK_COLUMNS columns at a time. The warp stages a tile in shared memory (a lane its own 16
        bytes of each row) in TILE_GROUPS commit groups of rows; it quantizes each group's rows as
        the group lands, keeping the amax of each of the lane's 8 columns, then reads the tile again
        for the columnwise codes, and once done with a group of rows loads that group of the next
        tile in its place. The lane writes the 8 columnwise scales of its columns per tile. A
        group's rows are unrolled: independent rows hide each row's chain of dependent steps."""
        # pylint: disable=too-many-locals,too-many-statements
        cfg = self.cfg
        cols, num_experts = cfg.cols, cfg.num_experts
        tiles = cols // CHUNK_COLUMNS
        group_rows = UNIT_ROWS // TILE_GROUPS
        store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=8 * VEC)
        out_words = cute.make_layout((VEC // 4,))
        unit_base = Int64(first_row) * cols + lane * VEC
        scale_cols = cols // SF_VEC_SIZE

        # The unit's expert by a branchless lower bound over the int64 row ends, then its start row:
        # the columnwise scales are GEMM-swizzled per expert slab.
        ends = cute.make_tensor(expert_row_ends, cute.make_layout((num_experts,)))
        first_row64 = Int64(first_row)
        expert, n = Int32(0), num_experts
        for _ in cutlass.range_constexpr(int(math.ceil(math.log2(num_experts)))):
            half = n // 2
            expert = cutlass.select_(
                ends[expert + half - 1] <= first_row64, expert + half, expert
            )
            n -= half
        expert = cutlass.select_(ends[expert] <= first_row64, expert + 1, expert)
        start = cutlass.select_(
            expert > 0, Int32(ends[cutlass.max(expert - 1, Int32(0))]), Int32(0)
        )
        count = Int32(ends[cutlass.min(expert, Int32(num_experts - 1))]) - start
        local_rows = first_row - start
        # Byte of column c's scale: its Int32 word (the expert's start, the 128-column atom, the
        # 128-row group, the column in its 32 and which of the four 32-column groups) and the
        # 32-row block within the word; here the parts that do not depend on c.
        scale_base = (Int64(start) * (cols // 128) + (local_rows // 128) * 128) * 4 + (
            local_rows // UNIT_ROWS
        ) % 4

        r_in = cute.make_rmem_tensor((VEC // 2,), Uint32)
        r_bf16 = cute.recast_tensor(r_in, BFloat16)
        r_values = cute.make_rmem_tensor((VEC,), Float32)
        r_out = cute.make_rmem_tensor((VEC // 4,), Uint32)
        out_e4m3 = cute.recast_tensor(r_out, Float8E4M3FN)
        multiplier_bits = cute.make_rmem_tensor((1,), Int32)
        multiplier = cute.recast_tensor(multiplier_bits, Float32)
        broadcast = cute.make_layout((VEC,), stride=(0,))
        col_amax = cute.make_rmem_tensor((VEC,), Float32)
        col_scale = cute.make_rmem_tensor((VEC,), Int32)
        col_multiplier_bits = cute.make_rmem_tensor((VEC,), Int32)
        col_multiplier = cute.recast_tensor(col_multiplier_bits, Float32)

        for g in cutlass.range_constexpr(TILE_GROUPS):
            self.load_tile_group(x, stages, warp_offset, unit_base, Int32(0), g, lane)
        for tile in cutlass.range(tiles, unroll=1):
            tile_base = unit_base + tile * CHUNK_COLUMNS
            column = tile * CHUNK_COLUMNS + lane * VEC
            col_amax.fill(0.0)
            # Rowwise, a group of rows at a time as it lands; the column amaxes ignore NaN too.
            for g in cutlass.range_constexpr(TILE_GROUPS):
                cute.arch.cp_async_wait_group(TILE_GROUPS - 1 - g)
                for r in cutlass.range_constexpr(group_rows):
                    row = g * group_rows + r
                    cute.autovec_copy(self.tile_word(stages, warp_offset, row, lane), r_in)
                    r_values.store(r_bf16.load().to(Float32))
                    amax = Float32(0.0)
                    for i in cutlass.range_constexpr(VEC):
                        amax = cute.arch.fmax(amax, abs(r_values[i]))
                        col_amax[i] = cute.arch.fmax(col_amax[i], abs(r_values[i]))
                    for k in cutlass.range_constexpr(int(math.log2(BLOCK_LANES))):
                        amax = cute.arch.fmax(
                            amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << k)
                        )
                    scaled_amax = amax * E4M3_MAX_RCP
                    scale = (
                        cvt_packfloat_f32(
                            scaled_amax, scaled_amax, 0, "ue8m0x2", rnd="rp", sat="satfinite"
                        )
                        & 0xFF
                    )
                    multiplier_bits[0] = cutlass.max(
                        (Int32(254) - scale) << 23, Int32(0x00400000)
                    )
                    out_e4m3.store(
                        (
                            r_values.load()
                            * cute.make_tensor(multiplier.iterator, broadcast).load()
                        ).to(Float8E4M3FN)
                    )
                    cute.copy(
                        store,
                        r_out,
                        cute.make_tensor(
                            cute.recast_ptr(
                                codes + cute.assume(tile_base + row * cols, divby=VEC),
                                dtype=Uint32,
                            ),
                            out_words,
                        ),
                    )
                    if lane % BLOCK_LANES == 0:
                        word = cute.make_tensor(
                            scales
                            + (Int64(first_row + row) * scale_cols + column // SF_VEC_SIZE),
                            cute.make_layout((1,)),
                        )
                        word[0] = Uint8(scale)

            # Columnwise: the E8M0 of each of the lane's 8 columns (rounded up, two at a time, the
            # first column in the high byte) and their reciprocals 2^(127 - s), 2^-127 for s = 254.
            for j in cutlass.range_constexpr(VEC // 2):
                pair = cvt_packfloat_f32(
                    col_amax[2 * j] * E4M3_MAX_RCP,
                    col_amax[2 * j + 1] * E4M3_MAX_RCP,
                    0,
                    "ue8m0x2",
                    rnd="rp",
                    sat="satfinite",
                )
                col_scale[2 * j] = (pair >> 8) & 0xFF
                col_scale[2 * j + 1] = pair & 0xFF
            for j in cutlass.range_constexpr(VEC):
                col_multiplier_bits[j] = cutlass.max(
                    (Int32(254) - col_scale[j]) << 23, Int32(0x00400000)
                )
            for g in cutlass.range_constexpr(TILE_GROUPS):
                for r in cutlass.range_constexpr(group_rows):
                    row = g * group_rows + r
                    cute.autovec_copy(self.tile_word(stages, warp_offset, row, lane), r_in)
                    out_e4m3.store(
                        (r_bf16.load().to(Float32) * col_multiplier.load()).to(Float8E4M3FN)
                    )
                    cute.copy(
                        store,
                        r_out,
                        cute.make_tensor(
                            cute.recast_ptr(
                                col_codes + cute.assume(tile_base + row * cols, divby=VEC),
                                dtype=Uint32,
                            ),
                            out_words,
                        ),
                    )
                # The group's rows of the next tile in place of these; past the last tile, an
                # empty group keeps the count of outstanding groups.
                if tile + 1 < tiles:
                    self.load_tile_group(x, stages, warp_offset, unit_base, tile + 1, g, lane)
                else:
                    cute.arch.cp_async_commit_group()
            for j in cutlass.range_constexpr(VEC):
                c = column + j
                byte = (Int64(c // 128) * count + (c % 32) * 4 + (c // 32) % 4) * 4 + scale_base
                cute.make_tensor(col_scales + byte, cute.make_layout((1,)))[0] = Uint8(col_scale[j])
        cute.arch.cp_async_wait_group(0)

    @cute.jit
    def load_tile_group(
        self,
        x: cute.Pointer,
        stages: cute.Pointer,
        warp_offset: Int32,
        unit_base: Int64,
        tile: Int32,
        group: int,
        lane: Int32,
    ):
        """Start the cp.async of group ``group`` (a Python int) of the rows of tile ``tile`` of the
        unit, as one commit group."""
        cols = self.cfg.cols
        group_rows = UNIT_ROWS // TILE_GROUPS
        g2s = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
            Uint32,
            num_bits_per_copy=16 * VEC,
        )
        tile_base = unit_base + tile * CHUNK_COLUMNS
        for r in cutlass.range_constexpr(group_rows):
            row = group * group_rows + r
            src = cute.make_tensor(
                cute.recast_ptr(x + cute.assume(tile_base + row * cols, divby=VEC), dtype=Uint32),
                cute.make_layout((VEC // 2,)),
            )
            cute.copy(g2s, src, self.tile_word(stages, warp_offset, row, lane))
        cute.arch.cp_async_commit_group()

    def tile_word(self, stages, warp_offset, row, lane):
        """The lane's 16 bytes of tile row ``row`` in the warp's shared memory, as 4 Uint32."""
        offset = warp_offset + row * CHUNK_BYTES + lane * 16
        return cute.make_tensor(
            cute.recast_ptr(stages + cute.assume(offset, divby=16), dtype=Uint32),
            cute.make_layout((VEC // 2,)),
        )

    def stage_word(self, stages, warp_stage_bytes, stage, chunk, lane):
        """The lane's 16 bytes of chunk ``chunk`` (a Python int) in stage ``stage`` of the warp's
        shared memory, as 4 Uint32."""
        stage_bytes = self.segment_chunks * CHUNK_BYTES
        offset = warp_stage_bytes + stage * stage_bytes + chunk * CHUNK_BYTES + lane * 16
        return cute.make_tensor(
            cute.recast_ptr(stages + cute.assume(offset, divby=16), dtype=Uint32),
            cute.make_layout((VEC // 2,)),
        )

    @cute.jit
    def load_segment(
        self,
        x: cute.Pointer,
        stages: cute.Pointer,
        warp_stage_bytes: Int32,
        first_row: Int32,
        segment: Int32,
        stage: Int32,
        lane: Int32,
    ):
        """Start the cp.async of segment ``segment`` of the unit into stage ``stage``, as one
        commit group."""
        cols = self.cfg.cols
        seg = self.segment_chunks
        segments_per_row = cols // CHUNK_COLUMNS // seg
        g2s = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
            Uint32,
            num_bits_per_copy=16 * VEC,
        )
        row = Int64(first_row + segment // segments_per_row)
        first = row * cols + (segment % segments_per_row) * (seg * CHUNK_COLUMNS) + lane * VEC
        for c in cutlass.range_constexpr(seg):
            src = cute.make_tensor(
                cute.recast_ptr(
                    x + cute.assume(first + c * CHUNK_COLUMNS, divby=VEC), dtype=Uint32
                ),
                cute.make_layout((VEC // 2,)),
            )
            cute.copy(g2s, src, self.stage_word(stages, warp_stage_bytes, stage, c, lane))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def publish(self, done_counts: cute.Pointer, ready: cute.Pointer, slot: Int32, lane: Int32):
        """Count the warp's unit of ``slot`` done, once its stores are visible on the GPU; the
        last of the slot's units publishes it to the GEMM."""
        cute.arch.fence_acq_rel_gpu()
        cute.arch.sync_warp()
        if lane == 0:
            # The counts start at -1: the last unit's add sees units - 2.
            before = cute.arch.atomic_add(done_counts + slot, Int32(1), sem="acq_rel", scope="gpu")
            if before == self.units_per_slot - 2:
                cute.arch.store(ready + slot, slot, sem="release", scope="gpu")


def _compile(cfg: Mxfp8RowQuantConfig):
    """Compile the launch wrapper of ``cfg`` with TVM-FFI."""
    assert cfg.cols % CHUNK_COLUMNS == 0, cfg.cols
    assert cfg.slot_rows % UNIT_ROWS == 0 and cfg.slot_rows // UNIT_ROWS >= 2, cfg.slot_rows
    assert cfg.rows % cfg.slot_rows == 0 and cfg.num_ctas > 0, (cfg.rows, cfg.num_ctas)
    # The columnwise scales are swizzled in 128-row groups of each expert slab.
    assert not cfg.columnwise or cfg.slot_rows % 128 == 0, cfg.slot_rows
    quantize = _Mxfp8RowQuantKernel(cfg, device_smem_optin())

    @cute.jit
    def launch(x, codes, scales, expert_row_ends, flags, ready, stream):
        quantize(
            x.iterator,
            cute.recast_ptr(codes.iterator, dtype=Uint8),
            cute.recast_ptr(scales.iterator, dtype=Uint8),
            None,
            None,
            expert_row_ends.iterator,
            flags.iterator,
            ready.iterator,
            stream,
        )

    @cute.jit
    def launch_columnwise(
        x, codes, scales, col_codes, col_scales, expert_row_ends, flags, ready, stream
    ):
        quantize(
            x.iterator,
            cute.recast_ptr(codes.iterator, dtype=Uint8),
            cute.recast_ptr(scales.iterator, dtype=Uint8),
            cute.recast_ptr(col_codes.iterator, dtype=Uint8),
            cute.recast_ptr(col_scales.iterator, dtype=Uint8),
            expert_row_ends.iterator,
            flags.iterator,
            ready.iterator,
            stream,
        )

    rows, cols = cfg.rows, cfg.cols
    slots = rows // cfg.slot_rows
    data = (
        fp8_fake((rows, cols), (1, 0)),
        fake_tensor(cutlass.Float8E8M0FNU, (rows * cols // SF_VEC_SIZE,), (0,), 16),
    )
    return compile_launch(
        launch_columnwise if cfg.columnwise else launch,
        fake_tensor(BFloat16, (rows, cols), (1, 0), 16),
        *data,
        *(data if cfg.columnwise else ()),
        fake_tensor(Int64, (cfg.num_experts,), (0,), 16),
        fake_tensor(Int32, (2 * slots,), (0,), 4),
        fake_tensor(Int32, (slots,), (0,), 4),
    )


def get_ep_quantize_function(
    fn_name, rows, cols, num_experts, slot_rows, num_ctas, columnwise=False
) -> bool:
    """Compile and register the receive quantizer of this configuration as ``fn_name``; return
    whether it is. ``columnwise``: the function takes ``col_codes`` and ``col_scales`` after
    ``scales``."""
    cfg = Mxfp8RowQuantConfig(rows, cols, num_experts, slot_rows, num_ctas, bool(columnwise))
    return register_function(fn_name, lambda: _compile(cfg), "EP MXFP8 receive quantizer")
