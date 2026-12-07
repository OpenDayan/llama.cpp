/*
 * Copyright (c) 2026 Institute of Computing Technology, Chinese Academy of Sciences
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */
#pragma once

#include "ggml-dayan-activation.h"
#include <dayan_intrinsics.h>
#include <dayan_sys.h>
#include <stdint.h>

namespace ggml_dayan_flash_attention_detail {

template <long BlockRows, bool Compact = false> struct Pipeline {

static_assert(!Compact || BlockRows == 64, "Compact attention uses 64-row query tiles");

static constexpr long kSlices = 2;
static constexpr long kSlots = 2;
static constexpr long kVecLanes = 64;
static constexpr uint32_t kFlagCausal = 1;
static constexpr long kBr = BlockRows;
static constexpr long kBc = 128;
static constexpr long kMaxHeadDim = 256;
static constexpr long kVecBytes = 256;
static constexpr long kLocalResources = kSlices + 5 * kSlices * kSlots + 4;
static constexpr long kSharedResources = 4;
static constexpr long kMatQK = 1;
static constexpr long kAtomicBytes = sizeof(DayanClusterState);
static constexpr long kUramBytes = BlockRows == 128 ? 1536 * 1024 : 768 * 1024;
static constexpr long kQBytes = kBr * kMaxHeadDim * sizeof(uint16_t);
static constexpr long kOBytes = kBr * kMaxHeadDim * sizeof(float);
static constexpr long kPVBytes = kOBytes;
static constexpr long kScoreStride = kBc * sizeof(float) + (Compact ? 64 : 0);
static constexpr long kScoreBytes = kBr * kScoreStride;
static constexpr long kStateVectorBytes = kBr * 32;
static constexpr long kMaskBytes = (kBr / 8) * (kBc / 8) * 32;
static constexpr long kCtxQ = 0;
static constexpr long kCtxO = kQBytes;
// Compact reuses a single PV buffer and a single mask per Q slice.
static constexpr long kCtxPV = kCtxO + kOBytes;
static constexpr long kCtxTiles = kCtxPV + (Compact ? kPVBytes : 0);
static constexpr long kTileScore = 0;
static constexpr long kTilePV = kTileScore + kScoreBytes;
static constexpr long kTileM = kTilePV + (Compact ? 0 : kPVBytes);
static constexpr long kTileL = kTileM + kStateVectorBytes;
static constexpr long kTileAlpha = kTileL + kStateVectorBytes;
static constexpr long kTileMask = kTileAlpha + kStateVectorBytes;
static constexpr long kTileBytes = kTileMask + (Compact ? 0 : kMaskBytes);
static constexpr long kContextBytes = kCtxTiles + kSlots * kTileBytes;
static constexpr long kKBytes = kBc * kMaxHeadDim * sizeof(uint16_t);
static constexpr long kVtBytes = kKBytes;
static constexpr long kUramK0 = kSlices * kContextBytes;
static constexpr long kUramVt0 = kUramK0 + 2 * kKBytes;
static constexpr long kUramZero = kUramVt0 + 2 * kVtBytes;
static constexpr long kUramMaskRows = kUramZero + kVecBytes;
static constexpr long kUramMaskCols = kUramMaskRows + kVecBytes;
static constexpr long kUramMaskDelta = kUramMaskCols + kVecBytes;
static constexpr long kUramMask = kUramMaskDelta + kVecBytes;
static_assert(kUramMask + (Compact ? kSlices * kMaskBytes : 0) <= kUramBytes, "Attention URAM exceeds allocation");
static_assert(kLocalResources <= 32, "Attention exceeds the Local Resource window");

static inline long min_long(long a, long b) { return a < b ? a : b; }
static inline long extent(long n, long size) { return n <= 0 ? 0 : min_long(n, size); }
static inline void check(int status) {
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

static inline dayan_resource_t q_resource(long slice) { return DAYAN_LOCAL_RESOURCE(slice); }
static inline dayan_resource_t score_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + slice * kSlots + slot); }
static inline dayan_resource_t p_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + kSlices * kSlots + slice * kSlots + slot); }
static inline dayan_resource_t pv_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + 2 * kSlices * kSlots + slice * (Compact ? 1 : kSlots) + (Compact ? 0 : slot)); }
static inline dayan_resource_t state_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + 3 * kSlices * kSlots + slice * kSlots + slot); }
static inline dayan_resource_t o_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + 4 * kSlices * kSlots + slice * kSlots + slot); }
static inline dayan_resource_t kv_resource(bool v, long slot) { return DAYAN_LOCAL_RESOURCE(kLocalResources - 4 + 2 * v + slot); }
static inline long tile_offset(long slice, long slot) {
    return slice * kContextBytes + kCtxTiles + slot * kTileBytes;
}
static inline long pv_offset(long slice, long slot) {
    return Compact ? slice * kContextBytes + kCtxPV : tile_offset(slice, slot) + kTilePV;
}
static inline long mask_offset(long slice, long slot) {
    return Compact ? kUramMask + slice * kMaskBytes : tile_offset(slice, slot) + kTileMask;
}
static inline long output_stride(long head_dim) { return head_dim * sizeof(float); }
static inline long output_swizzle(long head_dim) {
    if constexpr (Compact) {
        return MAT_BATCH_SWIZZLE(5, 2, head_dim == 256 ? 5 : head_dim == 128 ? 4 : 3);
    }
    return 0;
}

template <long Group> static inline void configure_lsu_rows(long row_bytes, long input_stride, long output_stride) {
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCK>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM0>(row_bytes / 64 - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM1>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM2>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INBLOCKSTRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM0STRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM1STRIDE>(input_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM2STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTBLOCKSTRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM0STRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM1STRIDE>(output_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM2STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKTRANSPOSE>(6);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKPADDING>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTREADSIZE>(63);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_PADDINGVALUE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMWRITESWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMREADSWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTWRITESIZE>(63);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESIZE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESTRIDE>(64);
}

template <long Group> static inline void set_lsu_rows(long rows) {
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM1>(rows - 1);
}

template <long Group> static inline void configure_v_transpose(long head_dim, uint64_t row_stride) {
    constexpr long side = 32;

    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCK>(side - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM0>(head_dim / side - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM1>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM2>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INBLOCKSTRIDE>(row_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM0STRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM1STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM2STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTBLOCKSTRIDE>(kBc * sizeof(uint16_t));
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM0STRIDE>(kBc * side * sizeof(uint16_t));
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM1STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM2STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKTRANSPOSE>(1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKPADDING>(side - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTREADSIZE>(63);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_PADDINGVALUE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMWRITESWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMREADSWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTWRITESIZE>(63);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESIZE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESTRIDE>(64);
}

template <long Group>
static inline void load_v_transposed(uint64_t v_dram, long vt_base, long rows, uint64_t row_stride) {
    constexpr long side   = 32;
    const long     panels = (rows + side - 1) / side;

    for (long panel = 0; panel < panels; ++panel) {
        const long panel_rows = min_long(side, rows - panel * side);
        __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCK>(panel_rows - 1);
        __tx_lsu_dma_d2u<Group>(vt_base + panel * side * sizeof(uint16_t),
                                v_dram + static_cast<uint64_t>(panel * side) * row_stride);
    }
}

template <typename Format, long Group>
static inline void configure_mat(long m, long n, long k, long a_stride, long b_stride, long c_stride) {
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_M>(m - 1);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_N>(n - 1);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_K>(k - 1);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_ASTRIDE>(a_stride);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_BSTRIDE>(b_stride);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_CSTRIDE>(c_stride);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_ASWIZZLEMBS>(0);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_BSWIZZLEMBS>(0);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_CSWIZZLEMBS>(0);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_PERSISTENTMODE>(0);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_DATATYPE>(Format::kMatDataType);
}


static inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t * result) {
    constexpr uint64_t max_u64 = ~uint64_t{ 0 };
    if (a != 0 && b > max_u64 / a) {
        return false;
    }
    *result = a * b;
    return true;
}

static inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t * result) {
    if (b > (~uint64_t{ 0 }) - a) {
        return false;
    }
    *result = a + b;
    return true;
}

static inline bool checked_strided_tensor_span(uint32_t   batches,
                                               uint32_t   heads,
                                               uint32_t   rows,
                                               uint64_t   row_bytes,
                                               uint64_t   batch_stride,
                                               uint64_t   head_stride,
                                               uint64_t   row_stride,
                                               uint64_t * result) {
    uint64_t batch_offset;
    uint64_t head_offset;
    uint64_t row_offset;
    uint64_t span;
    return checked_mul_u64(batches - 1U, batch_stride, &batch_offset) &&
           checked_mul_u64(heads - 1U, head_stride, &head_offset) &&
           checked_mul_u64(rows - 1U, row_stride, &row_offset) && checked_add_u64(batch_offset, head_offset, &span) &&
           checked_add_u64(span, row_offset, &span) && checked_add_u64(span, row_bytes, result);
}

static inline bool checked_tensor_bytes(uint32_t   d0,
                                        uint32_t   d1,
                                        uint32_t   d2,
                                        uint32_t   d3,
                                        uint64_t   element_bytes,
                                        uint64_t * result) {
    uint64_t value;
    return checked_mul_u64(d0, d1, &value) && checked_mul_u64(value, d2, &value) &&
           checked_mul_u64(value, d3, &value) && checked_mul_u64(value, element_bytes, result);
}

static inline bool valid_address_range(uint64_t base, uint64_t bytes) {
    return bytes <= (~uint64_t{ 0 }) - base;
}

static inline bool ranges_overlap(uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes) {
    return a < b + b_bytes && b < a + a_bytes;
}



struct State {
    const DayanFlashAttentionConfig * cfg;
    uint64_t q, k, v, out, uram, peer_uram[4];
    uint64_t blocks;
    uint32_t task, tasks, cores, lane, scale;
    long groups;
    bool split_kv;
    bool grouped_q;

    uint64_t work(uint64_t block) const { return task + block / groups * tasks; }
    uint32_t batch(uint64_t block) const { return (uint32_t) (work(block) / (grouped_q ? cfg->kv_heads : cfg->q_heads)); }
    uint32_t head(uint64_t block) const {
        return grouped_q ? (work(block) % cfg->kv_heads) * (cfg->q_heads / cfg->kv_heads) + block % groups * kBr : work(block) % cfg->q_heads;
    }
    long row(uint64_t block, long slice, long core) const {
        if (grouped_q) {
            return 0;
        }
        return ((block % groups * kSlices + slice) * cores + core) * kBr;
    }
    long rows(uint64_t block, long slice) const {
        if (grouped_q) {
            return slice ? 0 : extent(cfg->q_heads / cfg->kv_heads - block % groups * kBr, kBr);
        }
        return extent((long) cfg->q_len - row(block, slice, lane), kBr);
    }
    long key_begin(long core) const {
        const long visible = (cfg->flags & kFlagCausal) ? cfg->causal_offset + 1L : cfg->kv_len;
        return split_kv ? visible * core / 4 : 0;
    }
    long key_count(long core) const {
        return split_kv ? key_begin(core + 1) - key_begin(core) :
               grouped_q && (cfg->flags & kFlagCausal) ? cfg->causal_offset + 1L : cfg->kv_len;
    }
    long cols(long ki) const { return extent(key_count(lane) - ki * kBc, kBc); }
    long keys(uint64_t block, long slice, long core) const {
        if (grouped_q) {
            return slice ? 0 : (key_count(core) + kBc - 1) / kBc;
        }
        const long first = row(block, slice, core);
        const long count = extent((long) cfg->q_len - first, kBr);
        if (!count) {
            return 0;
        }
        const long end = (cfg->flags & 1) ? cfg->causal_offset + first + count : cfg->kv_len;
        return (end + kBc - 1) / kBc;
    }
    long shared_keys(uint64_t block) const {
        if (grouped_q) {
            return keys(block, 0, lane);
        }
        long count = 0;
        for (long slice = 0; slice < kSlices; ++slice) {
            for (long core = 0; core < cores; ++core) {
                const long n = keys(block, slice, core);
                count = n > count ? n : count;
            }
        }
        return count;
    }
    uint64_t q_address(uint64_t block, long slice) const {
        return q + batch(block) * cfg->q_batch_stride + head(block) * cfg->q_head_stride +
               row(block, slice, lane) * cfg->q_row_stride;
    }
    uint64_t kv_address(uint64_t block, long ki, bool value) const {
        const long kh = head(block) / (cfg->q_heads / cfg->kv_heads);
        const long first = key_begin(lane) + ki * kBc;
        return value ? v + batch(block) * cfg->v_batch_stride + kh * cfg->v_head_stride + first * cfg->v_row_stride :
                       k + batch(block) * cfg->k_batch_stride + kh * cfg->k_head_stride + first * cfg->k_row_stride;
    }
    uint64_t output_address(uint64_t block, long slice) const {
        return out + ((uint64_t) batch(block) * cfg->q_len * cfg->q_heads +
                      row(block, slice, lane) * cfg->q_heads + head(block)) * cfg->head_dim * sizeof(float);
    }
};

static inline long qk_swizzle(long head_dim) {
    if constexpr (Compact) {
        return head_dim == 128 ? MAT_BATCH_SWIZZLE(5, 2, 4) :
               head_dim == 256 ? MAT_BATCH_SWIZZLE(5, 3, 4) : 0;
    }
    return head_dim == 128 ? MAT_BATCH_SWIZZLE(5, 1, 5) :
           head_dim == 256 ? MAT_BATCH_SWIZZLE(5, 2, 5) : 0;
}
static constexpr long kVSwizzle = Compact ? MAT_BATCH_SWIZZLE(5, 2, 4) : MAT_BATCH_SWIZZLE(5, 1, 5);

static void load_q(void * argument) {
    const State & s = *(State *) argument;
    const long uram = (long) dayan_uram_base();
    configure_lsu_rows<0>(s.cfg->head_dim * 2, s.grouped_q ? s.cfg->q_head_stride : s.cfg->q_row_stride, s.cfg->head_dim * 2);
    __tx_lsu_tcsr_write<LSU_URAMWRITESWIZZLEMBS>(qk_swizzle(s.cfg->head_dim));
    for (uint64_t block = 0; block < s.blocks; ++block) {
        for (long slice = 0; slice < kSlices; ++slice) {
            const long rows = s.rows(block, slice);
            if (!rows) {
                continue;
            }
            check(dayan_resource_wait_free(q_resource(slice)));
            set_lsu_rows<0>(rows);
            __tx_lsu_dma_d2u<0>(uram + slice * kContextBytes + kCtxQ, s.q_address(block, slice));
            check(dayan_resource_produce_lsu(q_resource(slice), 1, 0));
        }
    }
    dayan_wait_lsu();
}

template <int Cores, bool Value> static void load_kv(void * argument) {
    const State & s = *(State *) argument;
    const long uram = (long) dayan_uram_base();
    uint64_t phases = 0;
    uint64_t generation = 0;
    if constexpr (Value) {
        configure_v_transpose<0>(s.cfg->head_dim, s.cfg->v_row_stride);
        __tx_lsu_tcsr_write<LSU_URAMWRITESWIZZLEMBS>(kVSwizzle);
    } else {
        configure_lsu_rows<0>(s.cfg->head_dim * 2, s.cfg->k_row_stride, s.cfg->head_dim * 2);
        __tx_lsu_tcsr_write<LSU_URAMWRITESWIZZLEMBS>(qk_swizzle(s.cfg->head_dim));
    }
    for (uint64_t block = 0; block < s.blocks; ++block) {
        const long keys = s.shared_keys(block);
        const long slice_keys[kSlices] = { s.keys(block, 0, s.lane), s.keys(block, 1, s.lane) };
        const uint64_t kv_base = s.kv_address(block, 0, Value);
        const uint64_t row_stride = Value ? s.cfg->v_row_stride : s.cfg->k_row_stride;
        for (long ki = 0; ki < keys; ++ki, ++generation) {
            const long slot = generation & 1;
            const long users = (ki < slice_keys[0]) + (ki < slice_keys[1]);
            const long cols = s.cols(ki);
            const long offset = Value ? kUramVt0 + slot * kVtBytes : kUramK0 + slot * kKBytes;
            const auto local = kv_resource(Value, slot);
            const auto ready = DAYAN_SHARED_RESOURCE(2 * Value + slot);
            const uint64_t shared_mask = DAYAN_RESOURCE_MASK(ready);
            int role = DAYAN_RESOURCE_ROLE_PRODUCER;
            if constexpr (Cores == 4) {
                role = dayan_resource_wait(users ? DAYAN_RESOURCE_MASK(local) | shared_mask : 0, shared_mask, phases, 0);
            } else if (users) {
                check(dayan_resource_wait_free(local));
            }
            check(role);
            if (!users) {
                if constexpr (Cores == 4) {
                    check(dayan_resource_consume_lsu(shared_mask));
                }
            } else if (role == DAYAN_RESOURCE_ROLE_PRODUCER) {
                if constexpr (Cores == 4) {
                    const int index = 2 * Value + slot;
                    dayan_cluster_invalidate(s.cfg->cluster_workspace, index);
                    dayan_cluster_state(s.cfg->cluster_workspace).core[index].owner = s.lane;
                    dayan_cluster_flush(s.cfg->cluster_workspace, index);
                }
                if constexpr (Value) {
                    const long end = (cols + 31) / 32 * 64;
                    if (end < kBc * 2) {
                        configure_lsu_rows<1>(kBc * 2 - end, 0, kBc * 2);
                        set_lsu_rows<1>(s.cfg->head_dim);
                        __tx_lsu_tcsr_write<LSU_GROUPSZ + LSU_URAMWRITESWIZZLEMBS>(kVSwizzle);
                        __tx_lsu_dma_u2u<1>(uram + offset + end, uram + kUramZero);
                    }
                    load_v_transposed<0>(kv_base + ki * kBc * row_stride, uram + offset, cols, row_stride);
                } else {
                    set_lsu_rows<0>(cols);
                    __tx_lsu_dma_d2u<0>(uram + offset, kv_base + ki * kBc * row_stride);
                }
                check(dayan_resource_produce_lsu(local, users, 0));
                if constexpr (Cores == 4) {
                    check(dayan_resource_produce_lsu(ready, Cores - 1, 0));
                }
            } else if (role == DAYAN_RESOURCE_ROLE_CONSUMER) {
                const int index = 2 * Value + slot;
                dayan_cluster_invalidate(s.cfg->cluster_workspace, index);
                const long owner = dayan_cluster_state(s.cfg->cluster_workspace).core[index].owner;
                const long bytes = Value ? s.cfg->head_dim * kBc * 2 : cols * s.cfg->head_dim * 2;
                configure_lsu_rows<1>(bytes, bytes, bytes);
                __tx_lsu_dma_d2u<1>(uram + offset, s.peer_uram[owner] + offset);
                check(dayan_resource_produce_lsu(local, users, shared_mask));
            } else {
                DAYAN_PARAMS_ERROR();
            }
            phases ^= shared_mask;
        }
    }
    dayan_wait_lsu();
}

template <typename Format> static void calculate_qk(const State & s) {
    uint64_t phases = 0;
    uint64_t generation = 0;
    // Children allocate TCSR groups from zero; the root uses the remaining MAT group.
    configure_mat<Format, kMatQK>(kBr, kBc, s.cfg->head_dim, s.cfg->head_dim * 2, s.cfg->head_dim * 2, kScoreStride);
    __tx_mat_tcsr_write<kMatQK * MAT_GROUPSZ + MAT_ASWIZZLEMBS>(qk_swizzle(s.cfg->head_dim));
    __tx_mat_tcsr_write<kMatQK * MAT_GROUPSZ + MAT_BSWIZZLEMBS>(qk_swizzle(s.cfg->head_dim));
    for (uint64_t block = 0; block < s.blocks; ++block) {
        const long keys = s.shared_keys(block);
        const long slice_keys[kSlices] = { s.keys(block, 0, s.lane), s.keys(block, 1, s.lane) };
        const long rows[kSlices] = { s.rows(block, 0), s.rows(block, 1) };
        const long visible[kSlices] = {
            (s.cfg->flags & kFlagCausal) ? s.cfg->causal_offset + s.row(block, 0, s.lane) + rows[0] : s.cfg->kv_len,
            (s.cfg->flags & kFlagCausal) ? s.cfg->causal_offset + s.row(block, 1, s.lane) + rows[1] : s.cfg->kv_len,
        };
        for (long ki = 0; ki < keys; ++ki, ++generation) {
            const auto k = kv_resource(false, generation & 1);
            const long slot = ki & 1;
            const long users = (ki < slice_keys[0]) + (ki < slice_keys[1]);
            for (long slice = 0, used = 0; slice < kSlices; ++slice) {
                if (ki >= slice_keys[slice]) {
                    continue;
                }
                const auto q = q_resource(slice);
                const uint64_t inputs = DAYAN_RESOURCE_MASK(q) | DAYAN_RESOURCE_MASK(k);
                // Both tokens protect the in-place score/P tile through the PV read.
                const uint64_t outputs = DAYAN_RESOURCE_MASK(score_resource(slice, slot)) | DAYAN_RESOURCE_MASK(p_resource(slice, slot));
                check(dayan_resource_wait(outputs, inputs, phases, 0));
                const long cols = Compact ? extent(visible[slice] - ki * kBc, kBc) : s.cols(ki);
                const long base = s.uram + slice * kContextBytes;
                const long first = visible[slice] - rows[slice] - ki * kBc;
                const long step = Compact && (s.cfg->flags & kFlagCausal) && first >= 0 && first < kBc - 1 ? 16 : kBr;
                for (long row = 0; row < rows[slice]; row += step) {
                    const long count = min_long(step, rows[slice] - row);
                    __tx_mat_tcsr_write<kMatQK * MAT_GROUPSZ + MAT_M>(count - 1);
                    __tx_mat_tcsr_write<kMatQK * MAT_GROUPSZ + MAT_N>((step == kBr ? cols : extent(first + row + count, kBc)) - 1);
                    __tx_mat_mm<kMatQK>(s.uram + tile_offset(slice, slot) + kTileScore + row * kScoreStride,
                                       base + kCtxQ + row * s.cfg->head_dim * 2, s.uram + kUramK0 + (generation & 1) * kKBytes);
                }
                const bool last = ki + 1 == slice_keys[slice];
                // Q and K are reusable after their last MAT read, before softmax or PV.
                check(dayan_resource_produce_mat(score_resource(slice, slot), 1, DAYAN_RESOURCE_MASK(k) | (last ? DAYAN_RESOURCE_MASK(q) : 0)));
                if (last) {
                    phases ^= DAYAN_RESOURCE_MASK(q);
                }
                if (++used == users) {
                    phases ^= DAYAN_RESOURCE_MASK(k);
                }
            }
        }
    }
    dayan_wait_mat();
}

static inline void initialize_vec() {
    using namespace ggml_dayan_vec_detail;
    configure_vec_grid(1);
    configure_vec_iterator<kVecV0Base>(0, 0, 8 * kScoreStride, 0, kScoreStride);
    configure_vec_iterator<kVecV1Base>(0, 0, kVecBytes, 0);
    configure_vec_iterator<kVecV2Base>(0, 0, kVecBytes, 0);
    configure_vec_iterator<kVecV3Base>(0, 0, (kBc / 8) * 32, 0);
    // Iterator fields are unsigned; subtract row and column positions in VEC.
    configure_vec_iterator<VEC_S0_BASE>(0, 0, 8, 0);
    configure_vec_iterator<VEC_S1_BASE>(0, 0, 0, 8);
    __tx_vec_tcsr_write<VEC_S1_BASE>(kBr);
}

template <bool Mask, bool First> static inline void online_softmax(long base, long previous, long rows, uint32_t scale, bool normalize, long mask, long cols, bool fp16_p) {
    using namespace ggml_dayan_vec_detail;
    const long parts = Compact && Mask ? (cols + 7) / 8 : kBc / 8;
    const long instructions = (Mask ? 13 : 9) * parts + 23 + normalize * (fp16_p ? 3 : 1);
    __tx_vec_tcsr_write<kVecDim2>((rows + 7) / 8 - 1);
    begin_vec_block(instructions);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(scale);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0xff7fffffU);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0);
    for (long part = 0; part < parts; ++part) {
        __tx_vec_lsu_u2v<0, 0>(base + kTileScore + part * 32);
        __tx_vec_vv_fp32_mul<0, 0, 18, 0>();
        if constexpr (Mask) {
            __tx_vec_lsu_u2s<0, 3>(mask + part * 32);
            __tx_vec_vv_mux2<0, 17, 0, 0>();
        }
        if (part) {
            __tx_vec_vv_fp32_max<0, Mask ? 3 : 2, 0, 0>();
        }
    }
    for (long amount = 4; amount; amount /= 2) {
        __tx_vec_shuffle_xor<1, 0>(amount);
        __tx_vec_vv_fp32_max<0, 0, 16, 0>();
    }
    if constexpr (First) {
        __tx_vec_lsu_g2v_broadcast32<1, 0>(0xff7fffffU);
    } else {
        __tx_vec_lsu_u2v<1, 1>(previous + kTileM);
    }
    __tx_vec_vv_fp32_max<1, 0, 16, 0>();
    // Q1 ages: new M=0, old M=1, zero=5, floor=6, scale=7.
    for (long part = 0; part < parts; ++part) {
        __tx_vec_lsu_u2v<0, 0>(base + kTileScore + part * 32);
        __tx_vec_vv_fp32_mul<0, 0, 23, 0>();
        __tx_vec_vv_fp32_sub<0, 0, 16, 0>();
        // ERU Exp2 exceeds the softmax error budget.
        __tx_vec_v_fp32_sfu<0, 0, 1>();
        if constexpr (Mask) {
            __tx_vec_lsu_u2s<0, 3>(mask + part * 32);
            __tx_vec_vv_mux2<0, 21, 0, 0>();
        }
        __tx_vec_lsu_v2u<0, 0>(base + kTileScore + part * 32);
        if (part) {
            __tx_vec_vv_fp32_add<0, Mask ? 5 : 4, 0, 0>();
        }
    }
    for (long amount = 4; amount; amount /= 2) {
        __tx_vec_shuffle_xor<1, 0>(amount);
        __tx_vec_vv_fp32_add<0, 0, 16, 0>();
    }
    __tx_vec_vv_fp32_sub<0, 20, 19, 0>();
    __tx_vec_v_fp32_sfu<0, 0, 1>();
    __tx_vec_lsu_v2u<0, 2>(base + kTileAlpha);
    if constexpr (First) {
        __tx_vec_lsu_g2v_broadcast32<1, 0>(0);
    } else {
        __tx_vec_lsu_u2v<1, 1>(previous + kTileL);
    }
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    __tx_vec_vv_fp32_add<0, 3, 0, 0>();
    if (normalize) {
        __tx_vec_v_fp32_eru<0, 0, 1>();
        if (fp16_p) {
            __tx_vec_lsu_g2v_broadcast32<1, 0>(float_as_u32(0x1p-14f));
            __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        }
    }
    __tx_vec_lsu_v2u<0, 1>(base + kTileL);
    if (normalize && fp16_p) {
        __tx_vec_lsu_v2u<21, 1>(base + kTileM);
    } else {
        __tx_vec_lsu_v2u<20, 1>(base + kTileM);
    }
    __asm__ volatile("" ::: "memory");
    __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
}

static bool prepare_mask(long uram, long slice, long ki, long rows, long cols, long first, bool causal, long * geometry) {
    using namespace ggml_dayan_vec_detail;
    const bool col_tail = Compact ? cols % 8 != 0 : cols < kBc;
    if (rows % 8 == 0 && !col_tail && (!Compact || cols == kBc) && (!causal || first >= kBc - 1)) {
        return false;
    }
    if constexpr (Compact) {
        if (geometry[0] == rows && geometry[1] == cols && geometry[2] == first) {
            return true;
        }
        // Previous state orders mask reuse; a new Q block must drain first.
        if (ki == 0) {
            dayan_wait_vec();
        }
    }
    const bool tail = rows % 8 || col_tail;
    const long row_base = extent(first + kBr, kBr + kBc);
    const long instructions = (causal ? 6 : 1) + (rows % 8 ? 7 : 0) + (col_tail ? 7 : 0) + (tail ? 4 : 0) + 1;
    configure_vec_grid((rows + 7) / 8, Compact ? (cols + 7) / 8 : kBc / 8);
    __tx_vec_tcsr_write<kVecV2Base + 3>(0);
    __tx_vec_tcsr_write<kVecV3Base + 4>(32);
    __tx_vec_tcsr_write<VEC_S0_BASE>(row_base);
    begin_vec_block(instructions);
    if (causal) {
        // Compare lane_col - lane_row with first + 8 * group - 8 * part.
        __tx_vec_s_iter_gets<0, 0, 0, 0>();
        __tx_vec_s_iter_gets<1, 0, 0, 1>();
        __tx_vec_s_int32_sub<0, 0, 1>();
        __tx_vec_lsu_s2v_broadcast32<0, 2, 0>();
        __tx_vec_lsu_u2v<1, 2>(uram + kUramMaskDelta);
        __tx_vec_vv_int32_cmp<16, 0, 0, 0b110>();
    } else {
        __tx_vec_lsu_g2s<0>(-1);
    }
    if (tail) {
        __tx_vec_lsu_g2v_broadcast32<0, 2>(0);
        __tx_vec_lsu_g2v_mask_broadcast32<0, 0, 0>(1);
    }
    if (rows % 8) {
        __tx_vec_s_iter_gets<1, 0, 0, 0>();
        __tx_vec_lsu_g2s<2>(rows + row_base);
        __tx_vec_s_int32_sub<1, 2, 1>();
        __tx_vec_lsu_s2v_broadcast32<1, 2, 1>();
        __tx_vec_lsu_u2v<1, 2>(uram + kUramMaskRows);
        __tx_vec_vv_int32_cmp<16, 17, 1, 0b011>();
        __tx_vec_lsu_g2v_mask_broadcast32<0, 0, 1>(0);
    }
    if (col_tail) {
        __tx_vec_s_iter_gets<1, 0, 0, 1>();
        __tx_vec_lsu_g2s<2>(cols + kBr);
        __tx_vec_s_int32_sub<1, 2, 1>();
        __tx_vec_lsu_s2v_broadcast32<1, 2, 1>();
        __tx_vec_lsu_u2v<1, 2>(uram + kUramMaskCols);
        __tx_vec_vv_int32_cmp<16, 17, 1, 0b011>();
        __tx_vec_lsu_g2v_mask_broadcast32<0, 0, 1>(0);
    }
    if (tail) {
        __tx_vec_lsu_g2v_broadcast32<1, 2>(0);
        __tx_vec_vv_int32_cmp<0, 16, 0, 0b001>();
    }
    __tx_vec_lsu_s2u<0, 3>(uram + mask_offset(slice, ki & 1));
    __asm__ volatile("" ::: "memory");
    __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
    // Both softmax passes read the packed masks from URAM.
    dayan_wait_vec();
    __tx_vec_tcsr_write<kVecDim3>(0);
    __tx_vec_tcsr_write<kVecV2Base + 3>(kVecBytes);
    __tx_vec_tcsr_write<kVecV3Base + 4>(0);
    if constexpr (Compact) {
        geometry[0] = rows;
        geometry[1] = cols;
        geometry[2] = first;
    }
    return true;
}

static inline void pack_probabilities(long base, long rows, long cols) {
    using namespace ggml_dayan_vec_detail;
    dayan_wait_vec();
    configure_vec_grid(rows);
    configure_vec_iterator<kVecV0Base>(0, 0, kScoreStride, 0);
    configure_vec_iterator<kVecV1Base>(0, 0, kScoreStride, 0);
    constexpr long instructions = 7;
    for (long part = 0; part < (cols + kVecLanes - 1) / kVecLanes; ++part) {
        begin_vec_block(instructions);
        __tx_vec_lsu_g2v_broadcast32<1, 0>(float_as_u32(0x1p14f));
        __tx_vec_lsu_u2v<0, 0>(base + kTileScore + part * kVecBytes);
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        // Round toward zero to match TF32 truncation for normal scaled values.
        __tx_vec_cvt_fp16_fp32<0, 0, 1>();
        __tx_vec_shuffle_compress<0, 0>(0);
        __tx_vec_lsu_g2s<0>(0xffffffffU);
        __tx_vec_lsu_v2u_mask<0, 1, 0>(base + kTileScore + part * kVecBytes / 2);
        start_vec_block(instructions);
        // Drain before the next packed chunk overlaps the current input.
        dayan_wait_vec();
    }
    initialize_vec();
}

static void softmax(void * argument) {
    const State & s = *(State *) argument;
    const long uram = (long) dayan_uram_base();
    uint64_t phases = 0;
    uint64_t state_phases = 0;
    long mask_geometry[kSlices][3] = {};
    const bool causal = !s.grouped_q && (s.cfg->flags & kFlagCausal);
    const bool fp16_p = Compact && (s.cfg->flags & kDayanFlashAttentionFp16P);
    initialize_vec();
    for (uint64_t block = 0; block < s.blocks; ++block) {
        const long keys = s.shared_keys(block);
        const long slice_keys[kSlices] = { s.keys(block, 0, s.lane), s.keys(block, 1, s.lane) };
        const long slice_rows[kSlices] = { s.rows(block, 0), s.rows(block, 1) };
        const long slice_first[kSlices] = {
            s.row(block, 0, s.lane) + s.cfg->causal_offset,
            s.row(block, 1, s.lane) + s.cfg->causal_offset,
        };
        for (long ki = 0; ki < keys; ++ki) {
            const long available = s.cols(ki);
            for (long slice = 0; slice < kSlices; ++slice) {
                if (ki >= slice_keys[slice]) {
                    continue;
                }
                const long slot = ki & 1;
                const uint64_t score = DAYAN_RESOURCE_MASK(score_resource(slice, slot));
                const uint64_t state = DAYAN_RESOURCE_MASK(state_resource(slice, slot));
                const uint64_t previous_state = ki == 0 ? 0 : DAYAN_RESOURCE_MASK(state_resource(slice, slot ^ 1));
                // Publication phases also advance for the final state, which has no softmax reader.
                check(dayan_resource_wait(state, score | previous_state, phases | (previous_state & ~state_phases), 0));
                const long rows = slice_rows[slice];
                const long first = slice_first[slice] - ki * kBc;
                const long cols = Compact ? min_long(available, causal ? extent(first + rows, kBc) : kBc) : available;
                const bool masked = prepare_mask(uram, slice, ki, rows, cols, first, causal, mask_geometry[slice]);
                const long base = uram + tile_offset(slice, slot);
                const long previous = uram + tile_offset(slice, slot ^ 1);
                const bool last = ki + 1 == slice_keys[slice];
                const long mask = uram + mask_offset(slice, slot);
                if (ki == 0) {
                    if (masked) online_softmax<true, true>(base, previous, rows, s.scale, Compact && last, mask, cols, fp16_p);
                    else online_softmax<false, true>(base, previous, rows, s.scale, Compact && last, mask, cols, fp16_p);
                } else {
                    if (masked) online_softmax<true, false>(base, previous, rows, s.scale, Compact && last, mask, cols, fp16_p);
                    else online_softmax<false, false>(base, previous, rows, s.scale, Compact && last, mask, cols, fp16_p);
                }
                if (fp16_p) {
                    pack_probabilities(base, rows, cols);
                }
                check(dayan_resource_produce_vec(p_resource(slice, slot), 1, score));
                check(dayan_resource_produce_vec(state_resource(slice, slot), last ? 1 : 2, previous_state));
                phases ^= score;
                state_phases ^= state;
            }
        }
    }
    dayan_wait_vec();
}

template <typename Format> static void calculate_pv(void * argument) {
    const State & s = *(State *) argument;
    uint64_t phases = 0;
    uint64_t generation = 0;
    configure_mat<Format, 0>(kBr, s.cfg->head_dim, kBc, kScoreStride, kBc * 2, output_stride(s.cfg->head_dim));
    constexpr long value_type = Format::kMatDataType == BaseNPUInstBuilder::DT_BF16 ?
        BaseNPUInstBuilder::DT_MATIN_BF16 : BaseNPUInstBuilder::DT_MATIN_FP16;
    const long probability_type = Compact && (s.cfg->flags & kDayanFlashAttentionFp16P)
        ? BaseNPUInstBuilder::DT_MATIN_FP16 : BaseNPUInstBuilder::DT_MATIN_TF32;
    __tx_mat_tcsr_write<MAT_DATATYPE>(MAT_DATATYPE_PAIR(probability_type, value_type));
    __tx_mat_tcsr_write<MAT_BSWIZZLEMBS>(kVSwizzle);
    if constexpr (Compact) {
        __tx_mat_tcsr_write<MAT_CSWIZZLEMBS>(output_swizzle(s.cfg->head_dim));
    }
    for (uint64_t block = 0; block < s.blocks; ++block) {
        const long keys = s.shared_keys(block);
        const long slice_keys[kSlices] = { s.keys(block, 0, s.lane), s.keys(block, 1, s.lane) };
        const long rows[kSlices] = { s.rows(block, 0), s.rows(block, 1) };
        const long visible[kSlices] = {
            (s.cfg->flags & kFlagCausal) ? s.cfg->causal_offset + s.row(block, 0, s.lane) + rows[0] : s.cfg->kv_len,
            (s.cfg->flags & kFlagCausal) ? s.cfg->causal_offset + s.row(block, 1, s.lane) + rows[1] : s.cfg->kv_len,
        };
        for (long ki = 0; ki < keys; ++ki, ++generation) {
            const auto v = kv_resource(true, generation & 1);
            const long slot = ki & 1;
            const long users = (ki < slice_keys[0]) + (ki < slice_keys[1]);
            for (long slice = 0, used = 0; slice < kSlices; ++slice) {
                if (ki >= slice_keys[slice]) {
                    continue;
                }
                const uint64_t p = DAYAN_RESOURCE_MASK(p_resource(slice, slot));
                const uint64_t inputs = p | DAYAN_RESOURCE_MASK(v);
                check(dayan_resource_wait(DAYAN_RESOURCE_MASK(pv_resource(slice, slot)), inputs, phases, 0));
                const long base = s.uram + tile_offset(slice, slot);
                const long first = visible[slice] - rows[slice] - ki * kBc;
                const long step = Compact && (s.cfg->flags & kFlagCausal) && first >= 0 && first < kBc - 1 ? 16 : kBr;
                for (long row = 0; row < rows[slice]; row += step) {
                    const long count = min_long(step, rows[slice] - row);
                    __tx_mat_tcsr_write<MAT_M>(count - 1);
                    if constexpr (Compact) {
                        __tx_mat_tcsr_write<MAT_K>(extent(first + row + count, kBc) - 1);
                    }
                    __tx_mat_mm<0>(s.uram + pv_offset(slice, slot) + row * output_stride(s.cfg->head_dim),
                                  base + kTileScore + row * kScoreStride, s.uram + kUramVt0 + (generation & 1) * kVtBytes);
                }
                check(dayan_resource_produce_mat(pv_resource(slice, slot), 1, inputs));
                phases ^= p;
                if (++used == users) {
                    phases ^= DAYAN_RESOURCE_MASK(v);
                }
            }
        }
    }
    dayan_wait_mat();
}

template <bool First, bool Last> static inline void update_output(long base, long out, long pv, bool wide) {
    using namespace ggml_dayan_vec_detail;
    if constexpr (Compact) {
        if (wide) {
            constexpr long instructions = (First ? 0 : 1) + (Last ? 1 : 0) + 4 * ((First ? 2 : 5) + (Last ? 1 : 0));
            begin_vec_block(instructions);
            if constexpr (!First) {
                __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileAlpha);
            }
            if constexpr (Last) {
                __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileL);
            }
            for (long part = 0; part < 4; ++part) {
                __tx_vec_lsu_u2v<0, 0>(pv + part * kVecBytes);
                if constexpr (!First) {
                    __tx_vec_lsu_u2v<0, 0>(out + part * kVecBytes);
                    __tx_vec_vv_fp32_mul<0, 0, Last ? 17 : 16, 0>();
                    __tx_vec_vv_fp32_add<0, 2, 0, 0>();
                }
                if constexpr (Last) {
                    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
                }
                __tx_vec_lsu_v2u<0, 0>(out + part * kVecBytes);
            }
            __asm__ volatile("" ::: "memory");
            __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
            return;
        }
    }
    constexpr long instructions = (First ? 2 : 6) + (Last ? (Compact ? 2 : 3) : 0);
    begin_vec_block(instructions);
    __tx_vec_lsu_u2v<0, 0>(pv);
    if constexpr (!First) {
        __tx_vec_lsu_u2v<1, 0>(out);
        __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileAlpha);
        __tx_vec_vv_fp32_mul<1, 17, 16, 0>();
        __tx_vec_vv_fp32_add<0, 0, 16, 0>();
    }
    if constexpr (Last) {
        __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileL);
        if constexpr (!Compact) {
            __tx_vec_v_fp32_eru<1, 16, 1>();
        }
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    }
    __tx_vec_lsu_v2u<0, 0>(out);
    __asm__ volatile("" ::: "memory");
    __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
}

static void merge_decode(const State & s, long uram, long base, long rows) {
    using namespace ggml_dayan_vec_detail;
    // The unused second Q slice holds peer state and merge weights.
    const long peer = uram + tile_offset(1, 0);
    const long alpha = peer + kTileAlpha;
    const long beta = peer + kTileMask;
    const long state_bytes = (rows + 7) / 8 * kVecBytes;
    check(dayan_cluster_sync());
    if (s.lane == 0) {
        for (long core = 1; core < 4; ++core) {
            const long slot = (s.keys(0, 0, core) - 1) & 1;
            const uint64_t source = s.peer_uram[core];
            configure_lsu_rows<0>(state_bytes, state_bytes, state_bytes);
            __tx_lsu_dma_d2u<0>(peer + kTileM, source + tile_offset(0, slot) + kTileM);
            __tx_lsu_dma_d2u<0>(peer + kTileL, source + tile_offset(0, slot) + kTileL);
            configure_lsu_rows<0>(rows * s.cfg->head_dim * 4, 0, 0);
            __tx_lsu_dma_d2u<0>(uram + kContextBytes + kCtxO, source + kCtxO);
            dayan_wait_lsu();

            configure_vec_grid((rows + 7) / 8);
            configure_vec_iterator<kVecV0Base>(0, 0, kVecBytes, 0);
            begin_vec_block(16);
            __tx_vec_lsu_u2v<0, 0>(base + kTileM);
            __tx_vec_lsu_u2v<1, 0>(peer + kTileM);
            __tx_vec_vv_fp32_max<0, 0, 16, 0>();
            __tx_vec_lsu_v2u<0, 0>(base + kTileM);
            __tx_vec_vv_fp32_sub<0, 1, 0, 0>();
            __tx_vec_v_fp32_sfu<0, 0, 1>();
            __tx_vec_lsu_v2u<0, 0>(alpha);
            __tx_vec_vv_fp32_sub<1, 16, 2, 0>();
            __tx_vec_v_fp32_sfu<1, 16, 1>();
            __tx_vec_lsu_v2u<16, 0>(beta);
            __tx_vec_lsu_u2v<0, 0>(base + kTileL);
            __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
            __tx_vec_lsu_u2v<1, 0>(peer + kTileL);
            __tx_vec_vv_fp32_mul<1, 16, 17, 0>();
            __tx_vec_vv_fp32_add<0, 0, 16, 0>();
            __tx_vec_lsu_v2u<0, 0>(base + kTileL);
            start_vec_block(16);
            dayan_wait_vec();

            configure_vec_grid(rows, s.cfg->head_dim / 64);
            configure_vec_iterator<kVecV0Base>(0, 0, s.cfg->head_dim * 4, kVecBytes);
            configure_vec_iterator<kVecV2Base>(0, 0, 32, 0);
            begin_vec_block(8);
            __tx_vec_lsu_u2v<0, 0>(uram + kCtxO);
            __tx_vec_lsu_u2v_broadcast32<1, 2>(alpha);
            __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
            __tx_vec_lsu_u2v<1, 0>(uram + kContextBytes + kCtxO);
            __tx_vec_lsu_u2v_broadcast32<1, 2>(beta);
            __tx_vec_vv_fp32_mul<1, 16, 17, 0>();
            __tx_vec_vv_fp32_add<0, 0, 16, 0>();
            __tx_vec_lsu_v2u<0, 0>(uram + kCtxO);
            start_vec_block(8);
            dayan_wait_vec();
        }
        begin_vec_block(5);
        __tx_vec_lsu_u2v<0, 0>(uram + kCtxO);
        __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileL);
        __tx_vec_v_fp32_eru<1, 16, 1>();
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        __tx_vec_lsu_v2u<0, 0>(uram + kCtxO);
        start_vec_block(5);
        dayan_wait_vec();
    }
    // Peer O and softmax state stay live until all remote reads finish.
    check(dayan_cluster_sync());
}

static void output(void * argument) {
    using namespace ggml_dayan_vec_detail;
    const State & s = *(State *) argument;
    const long uram = (long) dayan_uram_base();
    const bool wide = Compact && s.cfg->head_dim == 256;
    uint64_t phases = 0;
    uint64_t o_phases = 0;
    for (uint64_t block = 0; block < s.blocks; ++block) {
        if (block == 0 || s.split_kv) {
            configure_vec_grid(1, wide ? 1 : s.cfg->head_dim / 64);
            configure_vec_iterator<kVecV0Base>(0, 0, output_stride(s.cfg->head_dim), kVecBytes);
            configure_vec_iterator<kVecV2Base>(0, 0, 32, 0);
            configure_lsu_rows<0>(s.cfg->head_dim * 4, output_stride(s.cfg->head_dim),
                                  (s.grouped_q ? 1 : s.cfg->q_heads) * s.cfg->head_dim * 4);
            if constexpr (Compact) {
                __tx_lsu_tcsr_write<LSU_URAMREADSWIZZLEMBS>(output_swizzle(s.cfg->head_dim));
            }
        }
        const long shared_keys = s.shared_keys(block);
        const long slice_keys[kSlices] = { s.keys(block, 0, s.lane), s.keys(block, 1, s.lane) };
        const long slice_rows[kSlices] = { s.rows(block, 0), s.rows(block, 1) };
        for (long ki = 0; ki < shared_keys; ++ki) {
            for (long slice = 0; slice < kSlices; ++slice) {
                const long keys = slice_keys[slice];
                if (ki >= keys) {
                    continue;
                }
                const long slot = ki & 1;
                const auto o = o_resource(slice, slot);
                const uint64_t current_o = DAYAN_RESOURCE_MASK(o);
                const uint64_t previous_o = ki == 0 ? 0 : DAYAN_RESOURCE_MASK(o_resource(slice, slot ^ 1));
                const uint64_t inputs = DAYAN_RESOURCE_MASK(pv_resource(slice, slot)) | DAYAN_RESOURCE_MASK(state_resource(slice, slot));
                // Two version tokens serialize updates to the single O allocation.
                check(dayan_resource_wait(current_o, inputs | previous_o, phases | (previous_o & ~o_phases), 0));
                if constexpr (Compact) {
                    if (block > 0 && ki == 0 && slice == 0) {
                        // Finish prior stores before reusing either O buffer.
                        dayan_wait_lsu();
                    }
                }
                const long rows = slice_rows[slice];
                const long base = uram + tile_offset(slice, slot);
                const long out = uram + slice * kContextBytes + kCtxO;
                const long pv = uram + pv_offset(slice, slot);
                const bool last = ki + 1 == keys;
                const bool normalize = last && !s.split_kv;
                __tx_vec_tcsr_write<kVecDim2>(rows - 1);
                if (ki == 0) {
                    if (normalize) update_output<true, true>(base, out, pv, wide);
                    else update_output<true, false>(base, out, pv, wide);
                } else {
                    if (normalize) update_output<false, true>(base, out, pv, wide);
                    else update_output<false, false>(base, out, pv, wide);
                }
                const uint64_t merge_state = last && s.split_kv ? DAYAN_RESOURCE_MASK(state_resource(slice, slot)) : 0;
                check(dayan_resource_produce_vec(o, 1, (inputs & ~merge_state) | previous_o));
                phases ^= inputs;
                o_phases ^= current_o;
                if (last) {
                    check(dayan_resource_wait_ready(o, (o_phases & current_o) ? 0 : 1));
                    if (s.split_kv) {
                        merge_decode(s, uram, base, rows);
                        configure_lsu_rows<0>(s.cfg->head_dim * 4, s.cfg->head_dim * 4, s.cfg->head_dim * 4);
                    }
                    if (!s.split_kv || s.lane == 0) {
                        set_lsu_rows<0>(rows);
                        __tx_lsu_dma_u2d<0>(s.output_address(block, slice), out);
                    }
                    check(dayan_resource_consume_lsu(current_o | merge_state));
                    if constexpr (!Compact) {
                        dayan_wait_lsu();
                    }
                }
            }
        }
    }
    dayan_wait_vec();
    dayan_wait_lsu();
}

enum FlashAttentionError {
    FA_INVALID_ARGUMENT = -1,
    FA_UNSUPPORTED_HEAD_DIM = -2,
    FA_UNSUPPORTED_HEAD_MAPPING = -3,
    FA_SIZE_OVERFLOW = -4,
    FA_UNALIGNED_V = -5,
    FA_OUTPUT_ALIAS = -6,
};

template <typename Format, int Cores, bool SplitKV = false>
static int run(const DayanFlashAttentionConfig * cfg, const uint16_t * q, const uint16_t * k, const uint16_t * v, float * out) {
    static_assert(Cores == 1 || Cores == 4, "Attention supports one or four cores");
    if (!cfg) {
        return FA_INVALID_ARGUMENT;
    }
    const uint32_t batch = cfg->batch;
    const uint32_t q_heads = cfg->q_heads;
    const uint32_t kv_heads = cfg->kv_heads;
    const uint32_t q_len = cfg->q_len;
    const uint32_t kv_len = cfg->kv_len;
    const uint32_t head_dim = cfg->head_dim;
    const uint32_t scale_bits = cfg->scale_bits;
    const uint32_t causal_offset = cfg->causal_offset;
    const uint32_t flags = cfg->flags;
    const uint64_t q_row_stride = cfg->q_row_stride;
    const uint64_t q_head_stride = cfg->q_head_stride;
    const uint64_t q_batch_stride = cfg->q_batch_stride;
    const uint64_t k_row_stride = cfg->k_row_stride;
    const uint64_t k_head_stride = cfg->k_head_stride;
    const uint64_t k_batch_stride = cfg->k_batch_stride;
    const uint64_t v_row_stride = cfg->v_row_stride;
    const uint64_t v_head_stride = cfg->v_head_stride;
    const uint64_t v_batch_stride = cfg->v_batch_stride;
    const uint32_t task            = dayan_task_id(DAYAN_TASK_X);
    const uint32_t tasks           = dayan_task_dim(DAYAN_TASK_X);
    const uint32_t scale_magnitude = scale_bits & 0x7fffffffU;
    if (!q || !k || !v || !out || batch == 0 || q_heads == 0 || kv_heads == 0 || q_len == 0 || kv_len == 0 ||
        (flags & ~(kFlagCausal | (Compact ? kDayanFlashAttentionFp16P : 0U))) != 0 || ((flags & kFlagCausal) == 0 && causal_offset != 0) ||
        ((flags & kFlagCausal) != 0 && static_cast<uint64_t>(causal_offset) + q_len > kv_len) ||
        (scale_bits & 0x7f800000U) == 0x7f800000U || ((scale_bits & 0x80000000U) != 0 && scale_magnitude != 0) ||
        // The one-core instantiation also runs under the four-core task mode: the fused executor
        // keeps that mode for its barriers while attention runs data-parallel per task.
        (dayan_task_mode() != Cores && !(Cores == 1 && dayan_task_mode() == 4U)) ||
        (Cores == 4 && tasks != 4) || tasks == 0U || task >= tasks ||
        (Cores == 1 && dayan_task_dim(DAYAN_TASK_Y) != 1U) || !dayan_task_dim(DAYAN_TASK_Y) || dayan_task_dim(DAYAN_TASK_Z) != 1U) {
        return FA_INVALID_ARGUMENT;
    }
    if (head_dim == 0 || head_dim > kMaxHeadDim || (head_dim % kVecLanes) != 0) {
        return FA_UNSUPPORTED_HEAD_DIM;
    }
    const uint64_t row_bytes = static_cast<uint64_t>(head_dim) * sizeof(uint16_t);
    if (q_row_stride < row_bytes || k_row_stride < row_bytes || v_row_stride < row_bytes ||
        ((q_row_stride | q_head_stride | q_batch_stride | k_row_stride | k_head_stride | k_batch_stride | v_row_stride |
          v_head_stride | v_batch_stride) &
         63U) != 0U) {
        return FA_INVALID_ARGUMENT;
    }
    if ((q_heads % kv_heads) != 0) {
        return FA_UNSUPPORTED_HEAD_MAPPING;
    }
    if constexpr (SplitKV) {
        static_assert(Cores == 4, "Split-KV uses four cores");
        if (q_len != 1 || ((flags & kFlagCausal) ? causal_offset + 1L : kv_len) < 4) {
            return FA_INVALID_ARGUMENT;
        }
    }

    const float scale_log2e = u32_as_float(scale_bits) * 1.4426950408889634f;
    if ((float_as_u32(scale_log2e) & 0x7f800000U) == 0x7f800000U) {
        return FA_INVALID_ARGUMENT;
    }
    if ((reinterpret_cast<uint64_t>(v) & 63U) != 0) {
        return FA_UNALIGNED_V;
    }

    const uint64_t q_base_addr   = reinterpret_cast<uint64_t>(q);
    const uint64_t k_base_addr   = reinterpret_cast<uint64_t>(k);
    const uint64_t v_base_addr   = reinterpret_cast<uint64_t>(v);
    const uint64_t out_base_addr = reinterpret_cast<uint64_t>(out);
    uint64_t       q_span;
    uint64_t       k_span;
    uint64_t       v_span;
    uint64_t       out_bytes;
    uint64_t       traversal_generations;
    const uint64_t q_tiles  = (static_cast<uint64_t>(q_len) + kBr - 1) / kBr;
    const uint64_t q_groups = (q_tiles + (kSlices * Cores) - 1) / (kSlices * Cores);
    const uint64_t kv_tiles = (static_cast<uint64_t>(kv_len) + kBc - 1) / kBc;
    if (!checked_strided_tensor_span(batch, q_heads, q_len, row_bytes, q_batch_stride, q_head_stride, q_row_stride,
                                     &q_span) ||
        !checked_strided_tensor_span(batch, kv_heads, kv_len, row_bytes, k_batch_stride, k_head_stride, k_row_stride,
                                     &k_span) ||
        !checked_strided_tensor_span(batch, kv_heads, kv_len, row_bytes, v_batch_stride, v_head_stride, v_row_stride,
                                     &v_span) ||
        !checked_tensor_bytes(batch, q_heads, q_len, head_dim, sizeof(float), &out_bytes) ||
        !checked_mul_u64(batch, q_heads, &traversal_generations) ||
        !checked_mul_u64(traversal_generations, q_groups, &traversal_generations) ||
        !checked_mul_u64(traversal_generations, kv_tiles, &traversal_generations) ||
        !valid_address_range(q_base_addr, q_span) || !valid_address_range(k_base_addr, k_span) ||
        !valid_address_range(v_base_addr, v_span) || !valid_address_range(out_base_addr, out_bytes)) {
        return FA_SIZE_OVERFLOW;
    }
    if (ranges_overlap(out_base_addr, out_bytes, q_base_addr, q_span) ||
        ranges_overlap(out_base_addr, out_bytes, k_base_addr, k_span) ||
        ranges_overlap(out_base_addr, out_bytes, v_base_addr, v_span)) {
        return FA_OUTPUT_ALIAS;
    }
    const long uram = (long) dayan_uram_base();
    DAYAN_PARAMS_IF(!uram || dayan_uram_size() < kUramBytes) {
        return FA_INVALID_ARGUMENT;
    }

    State s = {};
    s.cfg = cfg;
    s.split_kv = SplitKV;
    s.grouped_q = SplitKV || (Cores == 1 && q_len == 1);
    s.q = q_base_addr;
    s.k = k_base_addr;
    s.v = v_base_addr;
    s.out = out_base_addr;
    s.uram = (uint64_t) uram & (2 * 1024 * 1024 - 1);
    if (s.uram + kUramBytes > 2 * 1024 * 1024) {
        return FA_INVALID_ARGUMENT;
    }
    s.cores = Cores;
    s.lane = Cores == 4 ? task : 0;
    s.task = Cores == 4 ? dayan_task_id(DAYAN_TASK_Y) : task;
    s.tasks = Cores == 4 ? dayan_task_dim(DAYAN_TASK_Y) : tasks;
    s.scale = float_as_u32(scale_log2e);
    s.groups = s.grouped_q ? (q_heads / kv_heads + kBr - 1) / kBr : q_groups;
    const uint64_t work = (uint64_t) batch * (s.grouped_q ? kv_heads : q_heads);
    s.blocks = (work > s.task ? (work - s.task + s.tasks - 1) / s.tasks : 0) * s.groups;
    for (long i = 0; i < kVecLanes; ++i) {
        ((uint32_t *) (uram + kUramZero))[i] = 0;
        ((int32_t *) (uram + kUramMaskRows))[i] = i / 8;
        ((int32_t *) (uram + kUramMaskCols))[i] = i % 8;
        ((int32_t *) (uram + kUramMaskDelta))[i] = i % 8 - i / 8;
    }
    if constexpr (Cores == 4) {
        if (!cfg->cluster_workspace && !shared) {
            return FA_INVALID_ARGUMENT;
        }
        auto & cluster = dayan_cluster_state(cfg->cluster_workspace);
        cluster.core[s.lane].uram = uram;
        dayan_cluster_flush(cfg->cluster_workspace, s.lane);
        check(dayan_cluster_sync());
        for (int peer = 0; peer < 4; ++peer) {
            if (peer != (int) s.lane) { dayan_cluster_invalidate(cfg->cluster_workspace, peer); }
            s.peer_uram[peer] = cluster.core[peer].uram;
        }
        check(dayan_cluster_sync());
    }
    dayan_thread_resources_t resources = {};
    resources.local_resource_count = kLocalResources;
    resources.shared_resource_count = Cores == 4 && !SplitKV ? kSharedResources : 0;
    resources.lsu_tcsr_count = 1;
    check(dayan_create_thread("attn-load-q", load_q, &s, &resources));
    resources.lsu_tcsr_count = 2;
    check(dayan_create_thread("attn-load-k", load_kv<SplitKV ? 1 : Cores, false>, &s, &resources));
    check(dayan_create_thread("attn-load-v", load_kv<SplitKV ? 1 : Cores, true>, &s, &resources));
    resources.lsu_tcsr_count = 0;
    resources.vec_tcsr_count = 1;
    check(dayan_create_thread("attn-softmax", softmax, &s, &resources));
    resources.vec_tcsr_count = 0;
    resources.mat_tcsr_count = 1;
    check(dayan_create_thread("attn-pv", calculate_pv<Format>, &s, &resources));
    resources.mat_tcsr_count = 0;
    resources.vec_tcsr_count = 1;
    resources.lsu_tcsr_count = 1;
    if constexpr (Cores == 4 && SplitKV) { resources.shared_resource_count = kDayanClusterResources; }
    check(dayan_create_thread("attn-output", output, &s, &resources));
    calculate_qk<Format>(s);
    check(dayan_thread_join_all());
    if constexpr (Cores == 4) {
        check(dayan_cluster_sync());
    }
    return 0;
}


};

template <typename Format, int Cores, bool SplitKV = false>
static int run_decode(const DayanFlashAttentionConfig * cfg, const uint16_t * q, const uint16_t * k,
                      const uint16_t * v, float * out) {
    return Pipeline<32>::template run<Format, Cores, SplitKV>(cfg, q, k, v, out);
}

template <typename Format, int Cores, bool SplitKV = false>
static int run(const DayanFlashAttentionConfig * cfg, const uint16_t * q, const uint16_t * k, const uint16_t * v, float * out) {
    if (cfg->q_len == 1) {
        return run_decode<Format, Cores, SplitKV>(cfg, q, k, v, out);
    }
    return dayan_uram_size() < 1536U * 1024U ? Pipeline<32>::template run<Format, Cores, SplitKV>(cfg, q, k, v, out) :
                                             Pipeline<128>::template run<Format, Cores, SplitKV>(cfg, q, k, v, out);
}

} // namespace ggml_dayan_flash_attention_detail

#if defined(GGML_DAYAN_NATIVE_1C_ATTENTION)

namespace ggml_dayan_padding {
constexpr uint8_t word(const uint32_t * valid, uint32_t part) {
    return part < max_kv / 8 ? static_cast<uint8_t>(valid[part / 4] >> ((part % 4) * 8)) : uint8_t{0};
}

constexpr uint64_t lanes(uint8_t columns, uint32_t rows) {
    return rows == 0 ? 0 : static_cast<uint64_t>(columns) * (uint64_t{0x0101010101010101ULL} >>
        (rows >= 8 ? 0 : (7 - rows) * 8 + 8));
}

} // namespace ggml_dayan_padding

namespace ggml_dayan_flash_attention_policy {
static constexpr bool kFirstState = true;
static constexpr bool kFinalInverseL = true;
static constexpr bool kDirectFirstPV = true;
static constexpr bool kEarlyKV = true;
static constexpr bool kAsyncStore = true;
static constexpr bool kMatConfigReuse = true;
static constexpr bool kUseOLease = kDirectFirstPV || kAsyncStore;
static constexpr unsigned kDataLocalResources = 26;
static constexpr unsigned kLocalResources = kDataLocalResources + (kUseOLease ? 2 : 0);
} // namespace ggml_dayan_flash_attention_policy
namespace ggml_dayan_flash_attention_policy {
static constexpr bool kQwenBr64 = true;
static constexpr bool kD256Cache = true;
static constexpr bool kPrefixCache = true;
static constexpr bool kPartialKVCache = true;
static constexpr bool kMaskCache = true;
static constexpr bool kDecodeHeadPacking = true;
static constexpr bool kDecodeHeadSharding = true;
static constexpr bool kSliceMatWorkers = true;
static constexpr bool kMergeStateDMA = true;
static constexpr bool kPVTailK = true;
static constexpr bool kVPanelConfigReuse = true;
static constexpr unsigned kMatContexts = kSliceMatWorkers ? 4 : 2;
static constexpr unsigned kChildren = kSliceMatWorkers ? 8 : 6;
static constexpr unsigned kRootMatGroup = kMatContexts - 1;
} // namespace ggml_dayan_flash_attention_policy

namespace ggml_dayan_flash_attention_optimized_detail {

enum FlashAttentionError {
    FA_INVALID_ARGUMENT = -1,
    FA_UNSUPPORTED_HEAD_DIM = -2,
    FA_UNSUPPORTED_HEAD_MAPPING = -3,
    FA_SIZE_OVERFLOW = -4,
    FA_UNALIGNED_V = -5,
    FA_OUTPUT_ALIAS = -6,
};

// Each specialization owns its offsets; the public ABI and input D limit stay unchanged.
template <long StorageD, long Br = 128> struct Implementation {

static constexpr long kSlices = 2;
static constexpr long kSlots = 2;
static constexpr long kVecLanes = 64;
static constexpr uint32_t kFlagCausal = 1;
static constexpr long kBr = Br;
static_assert(kBr == 64 || kBr == 128, "Unsupported query tile height");
static constexpr long kBc = 128;
static constexpr long kMaxHeadDim = 256;
static constexpr long kVecBytes = 256;
static constexpr long kDataLocalResources = kSlices + 5 * kSlices * kSlots + 4;
static constexpr long kLocalResources = ggml_dayan_flash_attention_policy::kLocalResources;
static_assert(kDataLocalResources == ggml_dayan_flash_attention_policy::kDataLocalResources, "Policy resource mismatch");
static constexpr long kSharedResources = 4;
static constexpr long kMatQK = ggml_dayan_flash_attention_policy::kRootMatGroup;
static constexpr long kAtomicBytes = sizeof(DayanClusterState);
static constexpr long kUramBytes = 768 * 1024;
static constexpr long kQBytes = kBr * StorageD * sizeof(uint16_t);
static constexpr long kOBytes = kBr * StorageD * sizeof(float);
static constexpr long kPVBytes = kOBytes;
static constexpr long kScoreBytes = kBr * kBc * sizeof(float);
static constexpr long kStateVectorBytes = kBr * 32;
static constexpr long kMaskBytes = (kBr / 8) * (kBc / 8) * 32;
static constexpr long kCtxQ = 0;
static constexpr long kCtxO = kQBytes;
static constexpr long kCtxTiles = kCtxO + kOBytes;
static constexpr long kTileScore = 0;
static constexpr long kTilePV = kTileScore + kScoreBytes;
static constexpr long kTileM = kTilePV + kPVBytes;
static constexpr long kTileL = kTileM + kStateVectorBytes;
static constexpr long kTileAlpha = kTileL + kStateVectorBytes;
static constexpr long kTileMask = kTileAlpha + kStateVectorBytes;
static constexpr long kTileBytes = kTileMask + kMaskBytes;
static constexpr long kContextBytes = kCtxTiles + kSlots * kTileBytes;
static constexpr long kKBytes = kBc * StorageD * sizeof(uint16_t);
static constexpr long kVtBytes = kKBytes;
static constexpr long kUramK0 = kSlices * kContextBytes;
static constexpr long kUramVt0 = kUramK0 + 2 * kKBytes;
static constexpr long kUramZero = kUramVt0 + 2 * kVtBytes;
static constexpr long kUramMaskRows = kUramZero + kVecBytes;
static constexpr long kUramMaskCols = kUramMaskRows + kVecBytes;
static constexpr long kUramMaskDelta = kUramMaskCols + kVecBytes;
static constexpr long kLayoutBytes = kUramMaskDelta + kVecBytes;
// Q35-01 releases intermediate storage; Q35-02 uses it for four D256 KV pairs.
// Br128 D256 retains its original no-cache layout. Compute slots remain unchanged.
static constexpr long kCacheTiles = StorageD == 128 ? 3 : 4;
static constexpr bool kD256Cache = StorageD == 256 && Br == 64 &&
    ggml_dayan_flash_attention_policy::kD256Cache;
static constexpr long kCacheBytes = StorageD <= 128 || kD256Cache ? 2 * kCacheTiles * kKBytes : 0;
static constexpr long kUramCacheK = kLayoutBytes;
static constexpr long kUramCacheV = kUramCacheK + kCacheBytes / 2;
static_assert(StorageD == 64 || StorageD == 128 || StorageD == 192 || StorageD == 256, "Invalid storage D");
static_assert(kLayoutBytes + kCacheBytes <= kUramBytes, "Optimized attention URAM exceeds allocation");
static_assert(kLayoutBytes % 64 == 0 && kKBytes % 64 == 0, "KV cache copies require 64-byte alignment");
static_assert(kCacheTiles <= 32, "KV cache validity exceeds its bit mask");
static_assert(kLocalResources <= 32, "Attention exceeds the Local Resource window");

static inline long min_long(long a, long b) { return a < b ? a : b; }
static inline long extent(long n, long size) { return n <= 0 ? 0 : min_long(n, size); }
static inline void check(int status) {
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

static inline dayan_resource_t q_resource(long slice) { return DAYAN_LOCAL_RESOURCE(slice); }
static inline dayan_resource_t score_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + slice * kSlots + slot); }
static inline dayan_resource_t p_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + kSlices * kSlots + slice * kSlots + slot); }
static inline dayan_resource_t pv_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + 2 * kSlices * kSlots + slice * kSlots + slot); }
static inline dayan_resource_t state_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + 3 * kSlices * kSlots + slice * kSlots + slot); }
static inline dayan_resource_t o_resource(long slice, long slot) { return DAYAN_LOCAL_RESOURCE(kSlices + 4 * kSlices * kSlots + slice * kSlots + slot); }
static inline dayan_resource_t kv_resource(bool v, long slot) { return DAYAN_LOCAL_RESOURCE(kDataLocalResources - 4 + 2 * v + slot); }
static inline dayan_resource_t o_lease_resource(long slice) { return DAYAN_LOCAL_RESOURCE(kDataLocalResources + slice); }
static inline long tile_offset(long slice, long slot) {
    return slice * kContextBytes + kCtxTiles + slot * kTileBytes;
}

template <long Group> static inline void configure_lsu_rows(long row_bytes, long input_stride, long output_stride) {
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCK>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM0>(row_bytes / 64 - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM1>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM2>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INBLOCKSTRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM0STRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM1STRIDE>(input_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM2STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTBLOCKSTRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM0STRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM1STRIDE>(output_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM2STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKTRANSPOSE>(6);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKPADDING>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTREADSIZE>(63);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_PADDINGVALUE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMWRITESWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMREADSWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTWRITESIZE>(63);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESIZE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESTRIDE>(64);
}

template <long Group> static inline void set_lsu_rows(long rows) {
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM1>(rows - 1);
}

template <long Group> static inline void configure_v_transpose(long head_dim, uint64_t row_stride) {
    constexpr long side = 32;

    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCK>(side - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM0>(head_dim / side - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM1>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM2>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INBLOCKSTRIDE>(row_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM0STRIDE>(64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM1STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM2STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTBLOCKSTRIDE>(kBc * sizeof(uint16_t));
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM0STRIDE>(kBc * side * sizeof(uint16_t));
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM1STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM2STRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKTRANSPOSE>(1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKPADDING>(side - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTREADSIZE>(63);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_PADDINGVALUE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMWRITESWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMREADSWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTWRITESIZE>(63);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESIZE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESTRIDE>(64);
}

template <long Group>
static inline void load_v_transposed(uint64_t v_dram, long vt_base, long rows, uint64_t row_stride, long & configured_rows) {
    constexpr long side   = 32;
    const long     panels = (rows + side - 1) / side;

    for (long panel = 0; panel < panels; ++panel) {
        const long panel_rows = min_long(side, rows - panel * side);
        // Q35-11: this worker owns group 0 for the entire invocation. Raw copies
        // use group 1, so only a full/tail/full panel transition changes BLOCK.
        if (!ggml_dayan_flash_attention_policy::kVPanelConfigReuse || panel_rows != configured_rows) {
            __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCK>(panel_rows - 1);
            configured_rows = panel_rows;
        }
        __tx_lsu_dma_d2u<Group>(vt_base + panel * side * sizeof(uint16_t),
                                v_dram + static_cast<uint64_t>(panel * side) * row_stride);
    }
}

template <typename Format, long Group>
static inline void configure_mat(long m, long n, long k, long a_stride, long b_stride, long c_stride) {
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_M>(m - 1);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_N>(n - 1);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_K>(k - 1);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_ASTRIDE>(a_stride);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_BSTRIDE>(b_stride);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_CSTRIDE>(c_stride);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_ASWIZZLEMBS>(0);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_BSWIZZLEMBS>(0);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_CSWIZZLEMBS>(0);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_PERSISTENTMODE>(0);
    __tx_mat_tcsr_write<Group * MAT_GROUPSZ + MAT_DATATYPE>(Format::kMatDataType);
}


static inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t * result) {
    constexpr uint64_t max_u64 = ~uint64_t{ 0 };
    if (a != 0 && b > max_u64 / a) {
        return false;
    }
    *result = a * b;
    return true;
}

static inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t * result) {
    if (b > (~uint64_t{ 0 }) - a) {
        return false;
    }
    *result = a + b;
    return true;
}

static inline bool checked_strided_tensor_span(uint32_t   batches,
                                               uint32_t   heads,
                                               uint32_t   rows,
                                               uint64_t   row_bytes,
                                               uint64_t   batch_stride,
                                               uint64_t   head_stride,
                                               uint64_t   row_stride,
                                               uint64_t * result) {
    uint64_t batch_offset;
    uint64_t head_offset;
    uint64_t row_offset;
    uint64_t span;
    return checked_mul_u64(batches - 1U, batch_stride, &batch_offset) &&
           checked_mul_u64(heads - 1U, head_stride, &head_offset) &&
           checked_mul_u64(rows - 1U, row_stride, &row_offset) && checked_add_u64(batch_offset, head_offset, &span) &&
           checked_add_u64(span, row_offset, &span) && checked_add_u64(span, row_bytes, result);
}

static inline bool checked_tensor_bytes(uint32_t   d0,
                                        uint32_t   d1,
                                        uint32_t   d2,
                                        uint32_t   d3,
                                        uint64_t   element_bytes,
                                        uint64_t * result) {
    uint64_t value;
    return checked_mul_u64(d0, d1, &value) && checked_mul_u64(value, d2, &value) &&
           checked_mul_u64(value, d3, &value) && checked_mul_u64(value, element_bytes, result);
}

static inline bool valid_address_range(uint64_t base, uint64_t bytes) {
    return bytes <= (~uint64_t{ 0 }) - base;
}

static inline bool ranges_overlap(uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes) {
    return a < b + b_bytes && b < a + a_bytes;
}



struct State {
    const DayanFlashAttentionConfig * cfg;
    const uint32_t * padding_valid;
    uint64_t q, k, v, out, uram, peer_uram[4];
    uint64_t blocks;
    uint32_t task, tasks, cores, lane, scale;
    long groups;
    bool split_kv, grouped_heads, packed_heads, cache_enabled;
    // HEADS decode can divide one KV group among tasks. Each task still owns
    // independent Q heads and complete KV input; there is no output merge.
    long head_chunks, head_chunk_width;

    uint64_t heads_per_work() const {
        return grouped_heads && !packed_heads ? head_chunk_width : 1;
    }

    uint64_t work(uint64_t block) const {
        return task + block / (groups * heads_per_work()) * tasks;
    }
    uint64_t head_group_work(uint64_t block) const {
        return grouped_heads ? work(block) / head_chunks : work(block);
    }
    long head_chunk_begin(uint64_t block) const {
        const uint64_t ratio = cfg->q_heads / cfg->kv_heads;
        return grouped_heads ? ratio * (work(block) % head_chunks) / head_chunks : 0;
    }
    long head_chunk_size(uint64_t block) const {
        const uint64_t ratio = cfg->q_heads / cfg->kv_heads;
        const uint64_t chunk = work(block) % head_chunks;
        return ratio * (chunk + 1) / head_chunks - ratio * chunk / head_chunks;
    }
    long head_local(uint64_t block) const {
        return packed_heads ? block % groups * kBr : block / groups % head_chunk_width;
    }
    uint32_t batch(uint64_t block) const {
        return (uint32_t) (head_group_work(block) / ((split_kv || grouped_heads) ? cfg->kv_heads : cfg->q_heads));
    }
    uint32_t head(uint64_t block) const {
        if (grouped_heads) {
            const long ratio = cfg->q_heads / cfg->kv_heads;
            return (head_group_work(block) % cfg->kv_heads) * ratio + head_chunk_begin(block) + head_local(block);
        }
        return split_kv ? (work(block) % cfg->kv_heads) * (cfg->q_heads / cfg->kv_heads) + block % groups * kBr : work(block) % cfg->q_heads;
    }
    long row(uint64_t block, long slice, long core) const {
        if (split_kv || packed_heads) {
            return 0;
        }
        const long first_tile = block % groups * kSlices * cores;
        // Pair light and heavy causal rows only inside a complete group of full tiles.
        // Tail groups retain the original one-to-one mapping.
        if ((cfg->flags & kFlagCausal) && slice == 1 &&
            first_tile + kSlices * cores <= cfg->q_len / kBr) {
            return (first_tile + kSlices * cores - 1 - core) * kBr;
        }
        return (first_tile + slice * cores + core) * kBr;
    }
    long rows(uint64_t block, long slice) const {
        if (split_kv) {
            return slice ? 0 : extent(cfg->q_heads / cfg->kv_heads - block % groups * kBr, kBr);
        }
        if (packed_heads) {
            return slice ? 0 : extent(head_chunk_size(block) - head_local(block), kBr);
        }
        // A non-packed sharded group still traverses its heads one by one.
        // Unequal chunks may leave one padded iteration, which has no readers.
        if (grouped_heads && head_local(block) >= head_chunk_size(block)) {
            return 0;
        }
        return extent((long) cfg->q_len - row(block, slice, lane), kBr);
    }
    long key_begin(long core) const {
        const long visible = (cfg->flags & kFlagCausal) ? cfg->causal_offset + 1L : cfg->kv_len;
        return split_kv ? visible * core / 4 : 0;
    }
    long key_count(long core) const {
        if (split_kv) {
            return key_begin(core + 1) - key_begin(core);
        }
        // All packed rows are Q heads at the same time position. Restrict the
        // visible prefix here, rather than applying a diagonal per head row.
        if (packed_heads && (cfg->flags & kFlagCausal)) {
            return min_long(cfg->kv_len, (long) cfg->causal_offset + 1);
        }
        return cfg->kv_len;
    }
    long cols(long ki) const { return extent(key_count(lane) - ki * kBc, kBc); }
    long keys(uint64_t block, long slice, long core) const {
        if (split_kv) {
            return slice ? 0 : (key_count(core) + kBc - 1) / kBc;
        }
        if (packed_heads) {
            return slice || !rows(block, slice) ? 0 : (key_count(core) + kBc - 1) / kBc;
        }
        if (grouped_heads && head_local(block) >= head_chunk_size(block)) {
            return 0;
        }
        const long first = row(block, slice, core);
        const long count = extent((long) cfg->q_len - first, kBr);
        if (!count) {
            return 0;
        }
        const long end = (cfg->flags & 1) ? cfg->causal_offset + first + count : cfg->kv_len;
        return (end + kBc - 1) / kBc;
    }
    long shared_keys(uint64_t block) const {
        if (split_kv) {
            return keys(block, 0, lane);
        }
        long count = 0;
        for (long slice = 0; slice < kSlices; ++slice) {
            for (long core = 0; core < cores; ++core) {
                const long n = keys(block, slice, core);
                count = n > count ? n : count;
            }
        }
        return count;
    }
    long users(uint64_t block, long ki) const {
        long count = 0;
        for (long slice = 0; slice < kSlices; ++slice) {
            count += ki < keys(block, slice, lane);
        }
        return count;
    }
    uint64_t q_address(uint64_t block, long slice) const {
        // Packed decode uses row()==0; the DMA steps between independent heads.
        return q + batch(block) * cfg->q_batch_stride + head(block) * cfg->q_head_stride +
               row(block, slice, lane) * cfg->q_row_stride;
    }
    uint64_t kv_address(uint64_t block, long ki, bool value) const {
        const long kh = head(block) / (cfg->q_heads / cfg->kv_heads);
        const long first = key_begin(lane) + ki * kBc;
        return value ? v + batch(block) * cfg->v_batch_stride + kh * cfg->v_head_stride + first * cfg->v_row_stride :
                       k + batch(block) * cfg->k_batch_stride + kh * cfg->k_head_stride + first * cfg->k_row_stride;
    }
    uint64_t output_address(uint64_t block, long slice) const {
        // At time zero the first packed head is the base of consecutive D-wide
        // output rows. Normal prefill keeps its original time/head interleave.
        return out + ((uint64_t) batch(block) * cfg->q_len * cfg->q_heads +
                      row(block, slice, lane) * cfg->q_heads + head(block)) * cfg->head_dim * sizeof(float);
    }
};

static inline long qk_swizzle(long head_dim) {
    return head_dim == 128 ? MAT_BATCH_SWIZZLE(5, 1, 5) :
           head_dim == 256 ? MAT_BATCH_SWIZZLE(5, 2, 5) : 0;
}
static constexpr long kVSwizzle = MAT_BATCH_SWIZZLE(5, 1, 5);

static inline void copy_kv_raw(long destination, long source, long bytes) {
    // Group 1 copies the physical tile verbatim, including the existing swizzled layout.
    // Group 0 remains configured for the original DRAM producer path.
    configure_lsu_rows<1>(bytes, bytes, bytes);
    set_lsu_rows<1>(1);
    __tx_lsu_dma_u2u<1>(destination, source);
}

static void load_q(void * argument) {
    const State & s = *(State *) argument;
    const long uram = (long) dayan_uram_base();
    configure_lsu_rows<0>(s.cfg->head_dim * 2,
                          s.split_kv || s.packed_heads ? s.cfg->q_head_stride : s.cfg->q_row_stride,
                          s.cfg->head_dim * 2);
    __tx_lsu_tcsr_write<LSU_URAMWRITESWIZZLEMBS>(qk_swizzle(s.cfg->head_dim));
    for (uint64_t block = 0; block < s.blocks; ++block) {
        for (long slice = 0; slice < kSlices; ++slice) {
            const long rows = s.rows(block, slice);
            if (!rows) {
                continue;
            }
            check(dayan_resource_wait_free(q_resource(slice)));
            set_lsu_rows<0>(rows);
            __tx_lsu_dma_d2u<0>(uram + slice * kContextBytes + kCtxQ, s.q_address(block, slice));
            check(dayan_resource_produce_lsu(q_resource(slice), 1, 0));
        }
    }
    dayan_wait_lsu();
}

template <int Cores, bool Value> static void load_kv(void * argument) {
    const State & s = *(State *) argument;
    const long uram = (long) dayan_uram_base();
    uint64_t phases = 0;
    uint64_t local_phases = 0;
    uint64_t generation = 0;
    uint32_t cached_batch = 0;
    uint32_t cached_head = 0;
    uint64_t cached_base = 0;
    uint64_t cached_stride = 0;
    uint32_t cached_tiles = 0;
    bool cache_tag_valid = false;
    long configured_v_rows = 32; // configure_v_transpose initializes BLOCK=31.
    if constexpr (Value) {
        configure_v_transpose<0>(s.cfg->head_dim, s.cfg->v_row_stride);
        __tx_lsu_tcsr_write<LSU_URAMWRITESWIZZLEMBS>(kVSwizzle);
    } else {
        configure_lsu_rows<0>(s.cfg->head_dim * 2, s.cfg->k_row_stride, s.cfg->head_dim * 2);
        __tx_lsu_tcsr_write<LSU_URAMWRITESWIZZLEMBS>(qk_swizzle(s.cfg->head_dim));
    }
    for (uint64_t block = 0; block < s.blocks; ++block) {
        const long keys = s.shared_keys(block);
        const uint64_t kv_base = s.kv_address(block, 0, Value);
        const uint64_t row_stride = Value ? s.cfg->v_row_stride : s.cfg->k_row_stride;
        if (s.cache_enabled) {
            const uint32_t batch = s.batch(block);
            const uint32_t head = s.head(block) / (s.cfg->q_heads / s.cfg->kv_heads);
            if (!cache_tag_valid || batch != cached_batch || head != cached_head ||
                kv_base != cached_base || row_stride != cached_stride) {
                // Cache validity is invocation-local. Drain old cache reads before reuse;
                // MAT only reads the protected original slots, never the cache itself.
                dayan_wait_lsu();
                cached_tiles = 0;
                cached_batch = batch;
                cached_head = head;
                cached_base = kv_base;
                cached_stride = row_stride;
                cache_tag_valid = true;
            }
        }
        for (long ki = 0; ki < keys; ++ki, ++generation) {
            const long slot = generation & 1;
            const long users = s.users(block, ki);
            const long cols = s.cols(ki);
            const long offset = Value ? kUramVt0 + slot * kVtBytes : kUramK0 + slot * kKBytes;
            // Q35-03 bounds every cache address and validity shift. Longer
            // contexts stream beyond this prefix using the original slot credits.
            const bool cacheable = s.cache_enabled && ki < kCacheTiles &&
                (ggml_dayan_flash_attention_policy::kPartialKVCache || cols == kBc);
            const long cache_offset = cacheable ? (Value ? kUramCacheV : kUramCacheK) + ki * kKBytes : 0;
            const bool cache_hit = cacheable && (cached_tiles & (1U << ki));
            // Q35-04: K has only cols initialized rows; V has a padded transpose.
            const long copy_bytes = Value ? kKBytes : cols * StorageD * sizeof(uint16_t);
            const auto local = kv_resource(Value, slot);
            const auto ready = DAYAN_SHARED_RESOURCE(2 * Value + slot);
            const uint64_t shared_mask = DAYAN_RESOURCE_MASK(ready);
            bool early_published = false;
            int role = DAYAN_RESOURCE_ROLE_PRODUCER;
            if constexpr (Cores == 4) {
                role = dayan_resource_wait(users ? DAYAN_RESOURCE_MASK(local) | shared_mask : 0, shared_mask, phases, 0);
            } else if (users) {
                check(dayan_resource_wait_free(local));
            }
            check(role);
            if (!users) {
                if constexpr (Cores == 4) {
                    check(dayan_resource_consume_lsu(shared_mask));
                }
            } else if (role == DAYAN_RESOURCE_ROLE_PRODUCER) {
                if constexpr (Cores == 4) {
                    const int index = 2 * Value + slot;
                    dayan_cluster_invalidate(s.cfg->cluster_workspace, index);
                    dayan_cluster_state(s.cfg->cluster_workspace).core[index].owner = s.lane;
                    dayan_cluster_flush(s.cfg->cluster_workspace, index);
                }
                if (cache_hit) {
                    copy_kv_raw(uram + offset, uram + cache_offset, copy_bytes);
                } else {
                    if constexpr (Value) {
                        const long end = (cols + 31) / 32 * 64;
                        if (end < kBc * 2) {
                            configure_lsu_rows<1>(kBc * 2 - end, 0, kBc * 2);
                            set_lsu_rows<1>(s.cfg->head_dim);
                            __tx_lsu_tcsr_write<LSU_GROUPSZ + LSU_URAMWRITESWIZZLEMBS>(kVSwizzle);
                            __tx_lsu_dma_u2u<1>(uram + offset + end, uram + kUramZero);
                        }
                        load_v_transposed<0>(kv_base + ki * kBc * row_stride, uram + offset, cols, row_stride, configured_v_rows);
                    } else {
                        set_lsu_rows<0>(cols);
                        __tx_lsu_dma_d2u<0>(uram + offset, kv_base + ki * kBc * row_stride);
                    }
                    if (cacheable) {
                        dayan_wait_lsu();
                        if (ggml_dayan_flash_attention_policy::kEarlyKV) {
                            // The extra credit protects the cache copy's source
                            // while MAT users read the already completed tile.
                            check(dayan_resource_produce_lsu(local, users + 1, 0));
                            // This protected READY acknowledgement confirms
                            // publication and bounds this thread's event burst.
                            check(dayan_resource_wait_ready(local, (local_phases & DAYAN_RESOURCE_MASK(local)) ? 1 : 0));
                            if constexpr (Cores == 4) {
                                check(dayan_resource_produce_lsu(ready, Cores - 1, 0));
                            }
                            early_published = true;
                        }
                        copy_kv_raw(uram + cache_offset, uram + offset, copy_bytes);
                        if (early_published) {
                            check(dayan_resource_consume_lsu(DAYAN_RESOURCE_MASK(local)));
                        }
                        dayan_wait_lsu();
                        // A valid bit still means a completed physical copy.
                        cached_tiles |= 1U << ki;
                    }
                }
                if (!early_published) {
                    check(dayan_resource_produce_lsu(local, users, 0));
                    if constexpr (Cores == 4) {
                        check(dayan_resource_produce_lsu(ready, Cores - 1, 0));
                    }
                }
            } else if (role == DAYAN_RESOURCE_ROLE_CONSUMER) {
                if (cache_hit) {
                    copy_kv_raw(uram + offset, uram + cache_offset, copy_bytes);
                } else {
                    const int index = 2 * Value + slot;
                    dayan_cluster_invalidate(s.cfg->cluster_workspace, index);
                    const long owner = dayan_cluster_state(s.cfg->cluster_workspace).core[index].owner;
                    const long bytes = Value ? s.cfg->head_dim * kBc * 2 : cols * s.cfg->head_dim * 2;
                    configure_lsu_rows<1>(bytes, bytes, bytes);
                    __tx_lsu_dma_d2u<1>(uram + offset, s.peer_uram[owner] + offset);
                    if (cacheable) {
                        dayan_wait_lsu();
                        if (ggml_dayan_flash_attention_policy::kEarlyKV) {
                            // Return the remote-read credit at peer completion;
                            // keep a separate local cache-copy reader.
                            check(dayan_resource_produce_lsu(local, users + 1, shared_mask));
                            check(dayan_resource_wait_ready(local, (local_phases & DAYAN_RESOURCE_MASK(local)) ? 1 : 0));
                            early_published = true;
                        }
                        copy_kv_raw(uram + cache_offset, uram + offset, copy_bytes);
                        if (early_published) {
                            check(dayan_resource_consume_lsu(DAYAN_RESOURCE_MASK(local)));
                        }
                        dayan_wait_lsu();
                        cached_tiles |= 1U << ki;
                    }
                }
                if (!early_published) {
                    check(dayan_resource_produce_lsu(local, users, shared_mask));
                }
            } else {
                DAYAN_PARAMS_ERROR();
            }
            if (users) {
                // A skipped local generation must not advance its phase.
                local_phases ^= DAYAN_RESOURCE_MASK(local);
            }
            phases ^= shared_mask;
        }
    }
    dayan_wait_lsu();
}

template <typename Format, long Slice = -1, long MatGroup = kMatQK>
static void calculate_qk(const State & s) {
    static_assert(Slice >= -1 && Slice < kSlices, "Invalid QK slice");
    uint64_t phases = 0;
    uint64_t generation = 0;
    // A child addresses its allocated context as group zero. The root selects
    // the first MAT group left free by all concurrently resident MAT children.
    configure_mat<Format, MatGroup>(kBr, kBc, s.cfg->head_dim, s.cfg->head_dim * 2, s.cfg->head_dim * 2, kBc * 4);
    __tx_mat_tcsr_write<MatGroup * MAT_GROUPSZ + MAT_ASWIZZLEMBS>(qk_swizzle(s.cfg->head_dim));
    __tx_mat_tcsr_write<MatGroup * MAT_GROUPSZ + MAT_BSWIZZLEMBS>(qk_swizzle(s.cfg->head_dim));
    // These values belong only to this invocation and its exclusive MAT group.
    long configured_rows = kBr;
    long configured_cols = kBc;
    for (uint64_t block = 0; block < s.blocks; ++block) {
        const long keys = s.shared_keys(block);
        for (long ki = 0; ki < keys; ++ki, ++generation) {
            const auto k = kv_resource(false, generation & 1);
            const long slot = ki & 1;
            const long users = s.users(block, ki);
            for (long slice = 0; slice < kSlices; ++slice) {
                if constexpr (Slice >= 0) {
                    if (slice != Slice) {
                        continue;
                    }
                }
                const long slice_keys = s.keys(block, slice, s.lane);
                if (ki >= slice_keys) {
                    continue;
                }
                const auto q = q_resource(slice);
                const uint64_t inputs = DAYAN_RESOURCE_MASK(q) | DAYAN_RESOURCE_MASK(k);
                // Both tokens protect the in-place score/P tile through the PV read.
                const uint64_t outputs = DAYAN_RESOURCE_MASK(score_resource(slice, slot)) | DAYAN_RESOURCE_MASK(p_resource(slice, slot));
                check(dayan_resource_wait(outputs, inputs, phases, 0));
                const long rows = s.rows(block, slice);
                const long cols = s.cols(ki);
                if (!ggml_dayan_flash_attention_policy::kMatConfigReuse || rows != configured_rows) {
                    __tx_mat_tcsr_write<MatGroup * MAT_GROUPSZ + MAT_M>(rows - 1);
                    configured_rows = rows;
                }
                if (!ggml_dayan_flash_attention_policy::kMatConfigReuse || cols != configured_cols) {
                    __tx_mat_tcsr_write<MatGroup * MAT_GROUPSZ + MAT_N>(cols - 1);
                    configured_cols = cols;
                }
                const long base = s.uram + slice * kContextBytes;
                __tx_mat_mm<MatGroup>(s.uram + tile_offset(slice, slot) + kTileScore, base + kCtxQ, s.uram + kUramK0 + (generation & 1) * kKBytes);
                const bool last = ki + 1 == slice_keys;
                // Q and K are reusable after their last MAT read, before softmax or PV.
                check(dayan_resource_produce_mat(score_resource(slice, slot), 1, DAYAN_RESOURCE_MASK(k) | (last ? DAYAN_RESOURCE_MASK(q) : 0)));
                if (last) {
                    phases ^= DAYAN_RESOURCE_MASK(q);
                }
            }
            // Follow the physical K lifecycle even when this worker's slice
            // skips a causal/tail generation consumed by the other slice.
            if (users) {
                phases ^= DAYAN_RESOURCE_MASK(k);
            }
        }
    }
    dayan_wait_mat();
}

template <typename Format, long Slice>
static void calculate_qk_worker(void * argument) {
    calculate_qk<Format, Slice, 0>(*(State *) argument);
}

static inline void initialize_vec() {
    using namespace ggml_dayan_vec_detail;
    configure_vec_grid(1);
    configure_vec_iterator<kVecV0Base>(0, 0, 8 * kBc * 4, 0, kBc * 4);
    configure_vec_iterator<kVecV1Base>(0, 0, kVecBytes, 0);
    configure_vec_iterator<kVecV2Base>(0, 0, kVecBytes, 0);
    configure_vec_iterator<kVecV3Base>(0, 0, 16 * 32, 0);
    // Iterator fields are unsigned; subtract row and column positions in VEC.
    configure_vec_iterator<VEC_S0_BASE>(0, 0, 8, 0);
    configure_vec_iterator<VEC_S1_BASE>(0, 0, 0, 8);
    __tx_vec_tcsr_write<VEC_S1_BASE>(kBr);
}

static inline bool use_final_inverse_l(const State & s, long rows, bool last) {
    return ggml_dayan_flash_attention_policy::kFinalInverseL && last && !s.split_kv && rows > 0 && (rows % 8 == 0);
}

template <bool Mask, bool First, bool Last, bool InverseL = false>
static inline void online_softmax(long base, long previous, long rows, uint32_t scale) {
    using namespace ggml_dayan_vec_detail;
    static_assert(!InverseL || Last, "Only final state can store inverse L");
    constexpr bool elide_first = First && ggml_dayan_flash_attention_policy::kFirstState;
    constexpr long instructions = (Mask ? 231 : 167) - (Last ? 0 : 6) - (elide_first ? 6 : 0) + (InverseL ? 1 : 0);
    __tx_vec_tcsr_write<kVecDim2>((rows + 7) / 8 - 1);
    begin_vec_block(instructions);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(scale);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0xff7fffffU);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0);
    for (long part = 0; part < 16; ++part) {
        __tx_vec_lsu_u2v<0, 0>(base + kTileScore + part * 32);
        __tx_vec_vv_fp32_mul<0, 0, 18, 0>();
        if constexpr (Mask) {
            __tx_vec_lsu_u2s<0, 3>(base + kTileMask + part * 32);
            __tx_vec_vv_mux2<0, 17, 0, 0>();
        }
        if (part) {
            __tx_vec_vv_fp32_max<0, Mask ? 3 : 2, 0, 0>();
        }
    }
    for (long amount = 4; amount; amount /= 2) {
        __tx_vec_shuffle_xor<1, 0>(amount);
        __tx_vec_vv_fp32_max<0, 0, 16, 0>();
    }
    if constexpr (First) {
        __tx_vec_lsu_g2v_broadcast32<1, 0>(0xff7fffffU);
    } else {
        __tx_vec_lsu_u2v<1, 1>(previous + kTileM);
    }
    __tx_vec_vv_fp32_max<1, 0, 16, 0>();
    // Q1: M=0, old M=1, zero=5, floor=6, scale=7.
    for (long part = 0; part < 16; ++part) {
        __tx_vec_lsu_u2v<0, 0>(base + kTileScore + part * 32);
        __tx_vec_vv_fp32_mul<0, 0, 23, 0>();
        __tx_vec_vv_fp32_sub<0, 0, 16, 0>();
        __tx_vec_v_fp32_sfu<0, 0, 1>();
        if constexpr (Mask) {
            __tx_vec_lsu_u2s<0, 3>(base + kTileMask + part * 32);
            __tx_vec_vv_mux2<0, 21, 0, 0>();
        }
        __tx_vec_lsu_v2u<0, 0>(base + kTileScore + part * 32);
        if (part) {
            __tx_vec_vv_fp32_add<0, Mask ? 5 : 4, 0, 0>();
        }
    }
    // First output never reads alpha, and its old L is the initial zero.
    if constexpr (!elide_first) {
        __tx_vec_vv_fp32_sub<0, 17, 16, 0>();
        __tx_vec_v_fp32_sfu<0, 0, 1>();
        __tx_vec_lsu_v2u<0, 2>(base + kTileAlpha);
        if constexpr (First) {
            __tx_vec_lsu_g2v_broadcast32<1, 0>(0);
        } else {
            __tx_vec_lsu_u2v<1, 1>(previous + kTileL);
        }
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        __tx_vec_vv_fp32_add<0, 3, 0, 0>();
    }
    if constexpr (Last) {
        for (long amount = 4; amount; amount /= 2) {
            __tx_vec_shuffle_xor<1, 0>(amount);
            __tx_vec_vv_fp32_add<0, 0, 16, 0>();
        }
    }
    // Only final non-split full-row groups use this slot as inverse L.
    // Intermediate states and split-KV merge keep the canonical L semantics.
    if constexpr (InverseL) {
        __tx_vec_v_fp32_eru<0, 0, 1>();
    }
    __tx_vec_lsu_v2u<0, 1>(base + kTileL);
    constexpr long m_index = 16 + (elide_first ? 0 : 1) + (Last ? 3 : 0);
    __tx_vec_lsu_v2u<m_index, 1>(base + kTileM);
    __asm__ volatile("" ::: "memory");
    __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
}

template <bool Mask, bool First>
static inline void submit_online_softmax(long base, long previous, long rows, uint32_t scale, bool last, bool inverse_l) {
    if (last) {
        if (inverse_l) {
            online_softmax<Mask, First, true, true>(base, previous, rows, scale);
        } else {
            online_softmax<Mask, First, true, false>(base, previous, rows, scale);
        }
    } else {
        online_softmax<Mask, First, false, false>(base, previous, rows, scale);
    }
}

struct MaskTag {
    bool valid, causal, packed;
    long rows, cols, first;
};

static bool prepare_mask(const State & s, long uram, uint64_t block, long slice, long ki, MaskTag & tag) {
    using namespace ggml_dayan_vec_detail;
    const long rows = s.rows(block, slice);
    const long cols = s.cols(ki);
    if (s.cfg->flags & ggml_dayan_padding::flag) {
        const long row_groups = (rows + 7) / 8;
        const auto * valid = s.padding_valid;
        const uint32_t start = (uint32_t) ki * (kBc / 8);
        const long tile_mask = uram + tile_offset(slice, ki & 1) + kTileMask; const long destination = tile_mask;
        // Keep physical K/V lengths unchanged; predicates clear masked scores and probabilities.
        // Use a separate one-row-group launch only for the last partial group.
        const auto emit = [&](long groups, long active_rows, long address) __attribute__((always_inline)) {
            configure_vec_grid(groups);
            constexpr long instructions = (kBc / 8) * 2;
            begin_vec_block(instructions);
            for (long part = 0; part < kBc / 8; ++part) {
                const auto bits = ggml_dayan_padding::lanes(ggml_dayan_padding::word(valid, start + part),
                                                            (uint32_t) active_rows);
                __tx_vec_lsu_g2s<0>((long) bits);
                __tx_vec_lsu_s2u<0, 3>(address + part * 32);
            }
            __asm__ volatile("" ::: "memory");
            __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
            dayan_wait_vec();
        };
        const long full = rows / 8;
        if (full) { emit(full, 8, destination); }
        if (rows % 8) { emit(1, rows % 8, destination + (row_groups - 1) * (kBc / 8) * 32); }
        configure_vec_grid(row_groups);
        return true;
    }
    const bool causal = !s.split_kv && !s.packed_heads && (s.cfg->flags & kFlagCausal);
    const long first = s.row(block, slice, s.lane) + s.cfg->causal_offset - ki * kBc;
    if (rows % 8 == 0 && cols == kBc && (!causal || first >= kBc - 1)) {
        return false;
    }
    if (ggml_dayan_flash_attention_policy::kMaskCache && tag.valid &&
        tag.rows == rows && tag.cols == cols && tag.causal == causal &&
        tag.packed == s.packed_heads && tag.first == first) {
        return true;
    }
    const bool tail = rows % 8 || cols < kBc;
    const long row_base = extent(first + kBr, kBr + kBc);
    const long instructions = (causal ? 6 : 1) + (rows % 8 ? 7 : 0) + (cols < kBc ? 7 : 0) + (tail ? 4 : 0) + 1;
    configure_vec_grid((rows + 7) / 8, kBc / 8);
    __tx_vec_tcsr_write<kVecV2Base + 3>(0);
    __tx_vec_tcsr_write<kVecV3Base + 4>(32);
    __tx_vec_tcsr_write<VEC_S0_BASE>(row_base);
    begin_vec_block(instructions);
    if (causal) {
        // Compare lane_col - lane_row with first + 8 * group - 8 * part.
        __tx_vec_s_iter_gets<0, 0, 0, 0>();
        __tx_vec_s_iter_gets<1, 0, 0, 1>();
        __tx_vec_s_int32_sub<0, 0, 1>();
        __tx_vec_lsu_s2v_broadcast32<0, 2, 0>();
        __tx_vec_lsu_u2v<1, 2>(uram + kUramMaskDelta);
        __tx_vec_vv_int32_cmp<16, 0, 0, 0b110>();
    } else {
        __tx_vec_lsu_g2s<0>(-1);
    }
    if (tail) {
        __tx_vec_lsu_g2v_broadcast32<0, 2>(0);
        __tx_vec_lsu_g2v_mask_broadcast32<0, 0, 0>(1);
    }
    if (rows % 8) {
        __tx_vec_s_iter_gets<1, 0, 0, 0>();
        __tx_vec_lsu_g2s<2>(rows + row_base);
        __tx_vec_s_int32_sub<1, 2, 1>();
        __tx_vec_lsu_s2v_broadcast32<1, 2, 1>();
        __tx_vec_lsu_u2v<1, 2>(uram + kUramMaskRows);
        __tx_vec_vv_int32_cmp<16, 17, 1, 0b011>();
        __tx_vec_lsu_g2v_mask_broadcast32<0, 0, 1>(0);
    }
    if (cols < kBc) {
        __tx_vec_s_iter_gets<1, 0, 0, 1>();
        __tx_vec_lsu_g2s<2>(cols + kBr);
        __tx_vec_s_int32_sub<1, 2, 1>();
        __tx_vec_lsu_s2v_broadcast32<1, 2, 1>();
        __tx_vec_lsu_u2v<1, 2>(uram + kUramMaskCols);
        __tx_vec_vv_int32_cmp<16, 17, 1, 0b011>();
        __tx_vec_lsu_g2v_mask_broadcast32<0, 0, 1>(0);
    }
    if (tail) {
        __tx_vec_lsu_g2v_broadcast32<1, 2>(0);
        __tx_vec_vv_int32_cmp<0, 16, 0, 0b001>();
    }
    __tx_vec_lsu_s2u<0, 3>(uram + tile_offset(slice, ki & 1) + kTileMask);
    __asm__ volatile("" ::: "memory");
    __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
    // Both softmax passes read the packed masks from URAM.
    dayan_wait_vec();
    __tx_vec_tcsr_write<kVecDim3>(0);
    __tx_vec_tcsr_write<kVecV2Base + 3>(kVecBytes);
    __tx_vec_tcsr_write<kVecV3Base + 4>(0);
    if (ggml_dayan_flash_attention_policy::kMaskCache) {
        tag.valid = true;
        tag.causal = causal;
        tag.packed = s.packed_heads;
        tag.rows = rows;
        tag.cols = cols;
        tag.first = first;
    }
    return true;
}

static void softmax(void * argument) {
    const State & s = *(State *) argument;
    const long uram = (long) dayan_uram_base();
    uint64_t phases = 0;
    uint64_t state_phases = 0;
    MaskTag mask_tags[kSlices][kSlots] = {};
    initialize_vec();
    for (uint64_t block = 0; block < s.blocks; ++block) {
        for (long ki = 0; ki < s.shared_keys(block); ++ki) {
            for (long slice = 0; slice < kSlices; ++slice) {
                if (ki >= s.keys(block, slice, s.lane)) {
                    continue;
                }
                const long slot = ki & 1;
                const uint64_t score = DAYAN_RESOURCE_MASK(score_resource(slice, slot));
                const uint64_t state = DAYAN_RESOURCE_MASK(state_resource(slice, slot));
                const uint64_t previous_state = ki == 0 ? 0 : DAYAN_RESOURCE_MASK(state_resource(slice, slot ^ 1));
                // Publication phases also advance for the final state, which has no softmax reader.
                check(dayan_resource_wait(state, score | previous_state, phases | (previous_state & ~state_phases), 0));
                const bool masked = prepare_mask(s, uram, block, slice, ki, mask_tags[slice][slot]);
                const long base = uram + tile_offset(slice, slot);
                const long previous = uram + tile_offset(slice, slot ^ 1);
                const long rows = s.rows(block, slice);
                const bool last = ki + 1 == s.keys(block, slice, s.lane);
                const bool inverse_l = use_final_inverse_l(s, rows, last);
                if (ki == 0) {
                    if (masked) submit_online_softmax<true, true>(base, previous, rows, s.scale, last, inverse_l);
                    else submit_online_softmax<false, true>(base, previous, rows, s.scale, last, inverse_l);
                } else {
                    if (masked) submit_online_softmax<true, false>(base, previous, rows, s.scale, last, inverse_l);
                    else submit_online_softmax<false, false>(base, previous, rows, s.scale, last, inverse_l);
                }
                check(dayan_resource_produce_vec(p_resource(slice, slot), 1, score));
                check(dayan_resource_produce_vec(state_resource(slice, slot), last ? 1 : 2, previous_state));
                phases ^= score;
                state_phases ^= state;
            }
        }
    }
    dayan_wait_vec();
}

template <typename Format, long Slice = -1> static void calculate_pv(void * argument) {
    static_assert(Slice >= -1 && Slice < kSlices, "Invalid PV slice");
    const State & s = *(State *) argument;
    uint64_t phases = 0;
    uint64_t generation = 0;
    configure_mat<Format, 0>(kBr, s.cfg->head_dim, kBc, kBc * 4, kBc * 2, s.cfg->head_dim * 4);
    constexpr long value_type = Format::kMatDataType == BaseNPUInstBuilder::DT_BF16 ?
        BaseNPUInstBuilder::DT_MATIN_BF16 : BaseNPUInstBuilder::DT_MATIN_FP16;
    __tx_mat_tcsr_write<MAT_DATATYPE>(MAT_DATATYPE_PAIR(BaseNPUInstBuilder::DT_MATIN_TF32, value_type));
    __tx_mat_tcsr_write<MAT_BSWIZZLEMBS>(kVSwizzle);
    long configured_rows = kBr;
    long configured_k = kBc;
    for (uint64_t block = 0; block < s.blocks; ++block) {
        const long keys = s.shared_keys(block);
        for (long ki = 0; ki < keys; ++ki, ++generation) {
            const auto v = kv_resource(true, generation & 1);
            const long slot = ki & 1;
            const long users = s.users(block, ki);
            for (long slice = 0; slice < kSlices; ++slice) {
                if constexpr (Slice >= 0) {
                    if (slice != Slice) {
                        continue;
                    }
                }
                const long slice_keys = s.keys(block, slice, s.lane);
                if (ki >= slice_keys) {
                    continue;
                }
                const bool direct_first = ggml_dayan_flash_attention_policy::kDirectFirstPV &&
                    !s.split_kv && ki == 0 && slice_keys > 1;
                const auto pv = pv_resource(slice, slot);
                const uint64_t pv_mask = DAYAN_RESOURCE_MASK(pv);
                const uint64_t lease = direct_first ? DAYAN_RESOURCE_MASK(o_lease_resource(slice)) : 0;
                const uint64_t p = DAYAN_RESOURCE_MASK(p_resource(slice, slot));
                const uint64_t inputs = p | DAYAN_RESOURCE_MASK(v);
                check(dayan_resource_wait(pv_mask | lease, inputs, phases, 0));
                const long rows = s.rows(block, slice);
                if (!ggml_dayan_flash_attention_policy::kMatConfigReuse || rows != configured_rows) {
                    __tx_mat_tcsr_write<MAT_M>(rows - 1);
                    configured_rows = rows;
                }
                // The physical P/V strides stay at a full Bc tile. P's tail
                // mask and V's 32-row transpose padding make omitted terms zero.
                const long inner = ggml_dayan_flash_attention_policy::kPVTailK ?
                    (s.cols(ki) + 31) / 32 * 32 : kBc;
                if (!ggml_dayan_flash_attention_policy::kMatConfigReuse || inner != configured_k) {
                    __tx_mat_tcsr_write<MAT_K>(inner - 1);
                    configured_k = inner;
                }
                const long base = s.uram + tile_offset(slice, slot);
                const long destination = direct_first ? s.uram + slice * kContextBytes + kCtxO : base + kTilePV;
                __tx_mat_mm<0>(destination, base + kTileScore, s.uram + kUramVt0 + (generation & 1) * kVtBytes);
                // For direct_first, PV remains a completion ticket; output
                // must skip reading the unused intermediate PV allocation.
                check(dayan_resource_produce_mat(pv, 1, inputs));
                if (direct_first) {
                    check(dayan_resource_produce_mat(o_lease_resource(slice), 1, 0));
                }
                phases ^= p;
            }
            // The two PV workers share this V generation, but own independent
            // P/PV tickets. A skipped slice must still track V's next phase.
            if (users) {
                phases ^= DAYAN_RESOURCE_MASK(v);
            }
        }
    }
    dayan_wait_mat();
}

template <bool First, bool Last, bool InverseL = false>
static inline void update_output(long base, long out) {
    using namespace ggml_dayan_vec_detail;
    static_assert(!InverseL || Last, "Only normalized output can use inverse L");
    constexpr long instructions = (First ? 2 : 6) + (Last ? (InverseL ? 2 : 3) : 0);
    begin_vec_block(instructions);
    __tx_vec_lsu_u2v<0, 0>(base + kTilePV);
    if constexpr (!First) {
        __tx_vec_lsu_u2v<1, 0>(out);
        __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileAlpha);
        __tx_vec_vv_fp32_mul<1, 17, 16, 0>();
        __tx_vec_vv_fp32_add<0, 0, 16, 0>();
    }
    if constexpr (Last) {
        __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileL);
        if constexpr (!InverseL) {
            __tx_vec_v_fp32_eru<1, 16, 1>();
        }
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    }
    __tx_vec_lsu_v2u<0, 0>(out);
    __asm__ volatile("" ::: "memory");
    __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
}

static void merge_decode(const State & s, long uram, long base, long rows) {
    using namespace ggml_dayan_vec_detail;
    // The unused second Q slice holds peer state and merge weights.
    const long peer = uram + tile_offset(1, 0);
    const long alpha = peer + kTileAlpha;
    const long beta = peer + kTileMask;
    const long state_bytes = (rows + 7) / 8 * kVecBytes;
    check(dayan_cluster_sync());
    if (s.lane == 0) {
        for (long core = 1; core < 4; ++core) {
            const long slot = (s.keys(0, 0, core) - 1) & 1;
            const uint64_t source = s.peer_uram[core];
            if constexpr (ggml_dayan_flash_attention_policy::kMergeStateDMA) {
                // M and L have a fixed physical gap even for a short packed Q.
                configure_lsu_rows<0>(state_bytes, kStateVectorBytes, kStateVectorBytes);
                set_lsu_rows<0>(2);
                __tx_lsu_dma_d2u<0>(peer + kTileM, source + tile_offset(0, slot) + kTileM);
            } else {
                configure_lsu_rows<0>(state_bytes, state_bytes, state_bytes);
                __tx_lsu_dma_d2u<0>(peer + kTileM, source + tile_offset(0, slot) + kTileM);
                __tx_lsu_dma_d2u<0>(peer + kTileL, source + tile_offset(0, slot) + kTileL);
            }
            configure_lsu_rows<0>(rows * s.cfg->head_dim * 4, 0, 0);
            __tx_lsu_dma_d2u<0>(uram + kContextBytes + kCtxO, source + kCtxO);
            dayan_wait_lsu();

            configure_vec_grid((rows + 7) / 8);
            configure_vec_iterator<kVecV0Base>(0, 0, kVecBytes, 0);
            begin_vec_block(16);
            __tx_vec_lsu_u2v<0, 0>(base + kTileM);
            __tx_vec_lsu_u2v<1, 0>(peer + kTileM);
            __tx_vec_vv_fp32_max<0, 0, 16, 0>();
            __tx_vec_lsu_v2u<0, 0>(base + kTileM);
            __tx_vec_vv_fp32_sub<0, 1, 0, 0>();
            __tx_vec_v_fp32_eru<0, 0, 0>();
            __tx_vec_lsu_v2u<0, 0>(alpha);
            __tx_vec_vv_fp32_sub<1, 16, 2, 0>();
            __tx_vec_v_fp32_eru<1, 16, 0>();
            __tx_vec_lsu_v2u<16, 0>(beta);
            __tx_vec_lsu_u2v<0, 0>(base + kTileL);
            __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
            __tx_vec_lsu_u2v<1, 0>(peer + kTileL);
            __tx_vec_vv_fp32_mul<1, 16, 17, 0>();
            __tx_vec_vv_fp32_add<0, 0, 16, 0>();
            __tx_vec_lsu_v2u<0, 0>(base + kTileL);
            start_vec_block(16);
            dayan_wait_vec();

            configure_vec_grid(rows, s.cfg->head_dim / 64);
            configure_vec_iterator<kVecV0Base>(0, 0, s.cfg->head_dim * 4, kVecBytes);
            configure_vec_iterator<kVecV2Base>(0, 0, 32, 0);
            begin_vec_block(8);
            __tx_vec_lsu_u2v<0, 0>(uram + kCtxO);
            __tx_vec_lsu_u2v_broadcast32<1, 2>(alpha);
            __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
            __tx_vec_lsu_u2v<1, 0>(uram + kContextBytes + kCtxO);
            __tx_vec_lsu_u2v_broadcast32<1, 2>(beta);
            __tx_vec_vv_fp32_mul<1, 16, 17, 0>();
            __tx_vec_vv_fp32_add<0, 0, 16, 0>();
            __tx_vec_lsu_v2u<0, 0>(uram + kCtxO);
            start_vec_block(8);
            dayan_wait_vec();
        }
        begin_vec_block(5);
        __tx_vec_lsu_u2v<0, 0>(uram + kCtxO);
        __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileL);
        __tx_vec_v_fp32_eru<1, 16, 1>();
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        __tx_vec_lsu_v2u<0, 0>(uram + kCtxO);
        start_vec_block(5);
        dayan_wait_vec();
    }
    // Peer O and softmax state stay live until all remote reads finish.
    check(dayan_cluster_sync());
}

static void output(void * argument) {
    using namespace ggml_dayan_vec_detail;
    const State & s = *(State *) argument;
    const long uram = (long) dayan_uram_base();
    uint64_t phases = 0;
    uint64_t o_phases = 0;
    uint64_t lease_phases = 0;
    for (uint64_t block = 0; block < s.blocks; ++block) {
        if (block == 0 || s.split_kv) {
            configure_vec_grid(1, s.cfg->head_dim / 64);
            configure_vec_iterator<kVecV0Base>(0, 0, s.cfg->head_dim * 4, kVecBytes);
            configure_vec_iterator<kVecV2Base>(0, 0, 32, 0);
            configure_lsu_rows<0>(s.cfg->head_dim * 4, s.cfg->head_dim * 4,
                                  (s.split_kv || s.packed_heads ? 1 : s.cfg->q_heads) * s.cfg->head_dim * 4);
        }
        for (long ki = 0; ki < s.shared_keys(block); ++ki) {
            for (long slice = 0; slice < kSlices; ++slice) {
                const long keys = s.keys(block, slice, s.lane);
                if (ki >= keys) {
                    continue;
                }
                const long slot = ki & 1;
                const auto o = o_resource(slice, slot);
                const uint64_t current_o = DAYAN_RESOURCE_MASK(o);
                const uint64_t previous_o = ki == 0 ? 0 : DAYAN_RESOURCE_MASK(o_resource(slice, slot ^ 1));
                const uint64_t inputs = DAYAN_RESOURCE_MASK(pv_resource(slice, slot)) | DAYAN_RESOURCE_MASK(state_resource(slice, slot));
                const uint64_t lease = ggml_dayan_flash_attention_policy::kUseOLease && !s.split_kv ?
                    DAYAN_RESOURCE_MASK(o_lease_resource(slice)) : 0;
                const bool direct_first = ggml_dayan_flash_attention_policy::kDirectFirstPV &&
                    !s.split_kv && ki == 0 && keys > 1;
                // When direct First is disabled, even a multi-key block obtains
                // the physical-O lease here, before releasing PV slot 0.
                const bool reserve_lease = ggml_dayan_flash_attention_policy::kUseOLease &&
                    !s.split_kv && ki == 0 && !direct_first;
                const uint64_t free_outputs = current_o | (reserve_lease ? lease : 0);
                const uint64_t ready_lease = direct_first ? lease : 0;
                check(dayan_resource_wait(free_outputs, inputs | previous_o | ready_lease,
                    phases | (previous_o & ~o_phases) | (ready_lease & lease_phases), 0));
                const long rows = s.rows(block, slice);
                const long base = uram + tile_offset(slice, slot);
                const long out = uram + slice * kContextBytes + kCtxO;
                const bool last = ki + 1 == keys;
                const bool normalize = last && !s.split_kv;
                const bool inverse_l = use_final_inverse_l(s, rows, last);
                if (!direct_first) {
                    __tx_vec_tcsr_write<kVecDim2>(rows - 1);
                    if (ki == 0) {
                        if (normalize && inverse_l) update_output<true, true, true>(base, out);
                        else if (normalize) update_output<true, true, false>(base, out);
                        else update_output<true, false, false>(base, out);
                    } else {
                        if (normalize && inverse_l) update_output<false, true, true>(base, out);
                        else if (normalize) update_output<false, true, false>(base, out);
                        else update_output<false, false, false>(base, out);
                    }
                }
                if (reserve_lease) {
                    check(dayan_resource_produce_vec(o_lease_resource(slice), 1, 0));
                }
                const uint64_t merge_state = last && s.split_kv ? DAYAN_RESOURCE_MASK(state_resource(slice, slot)) : 0;
                // direct_first has no VEC math block. Publish/consume still
                // establish the version token after its MAT inputs are READY.
                check(dayan_resource_produce_vec(o, 1, (inputs & ~merge_state) | previous_o));
                phases ^= inputs;
                o_phases ^= current_o;
                if (last) {
                    if (s.split_kv) {
                        check(dayan_resource_wait_ready(o, (o_phases & current_o) ? 0 : 1));
                        merge_decode(s, uram, base, rows);
                        configure_lsu_rows<0>(s.cfg->head_dim * 4, s.cfg->head_dim * 4, s.cfg->head_dim * 4);
                        if (s.lane == 0) {
                            set_lsu_rows<0>(rows);
                            __tx_lsu_dma_u2d<0>(s.output_address(block, slice), out);
                        }
                        check(dayan_resource_consume_lsu(current_o | merge_state));
                        dayan_wait_lsu();
                    } else {
                        if constexpr (ggml_dayan_flash_attention_policy::kUseOLease) {
                            const uint64_t ready_phases = (current_o & ~o_phases) | (lease & lease_phases);
                            check(dayan_resource_wait(0, current_o | lease, ready_phases, 0));
                        } else {
                            check(dayan_resource_wait_ready(o, (o_phases & current_o) ? 0 : 1));
                        }
                        set_lsu_rows<0>(rows);
                        __tx_lsu_dma_u2d<0>(s.output_address(block, slice), out);
                        // Release the physical buffer only after the DMA read.
                        check(dayan_resource_consume_lsu(current_o | lease));
                        if constexpr (ggml_dayan_flash_attention_policy::kUseOLease) {
                            lease_phases ^= lease;
                        }
                        if constexpr (!ggml_dayan_flash_attention_policy::kAsyncStore) {
                            dayan_wait_lsu();
                        }
                    }
                }
            }
        }
    }
    dayan_wait_vec();
    dayan_wait_lsu();
}

template <typename Format, int Cores, bool SplitKV = false, bool GroupedHeads = false>
static int run(const DayanFlashAttentionConfig * cfg, const uint16_t * q, const uint16_t * k, const uint16_t * v, float * out, const uint32_t * padding_valid) {
    static_assert(Cores == 1 || Cores == 4, "Attention supports one or four cores");
    static_assert(!GroupedHeads || (Cores == 1 && !SplitKV), "Head groups run independently per task");
    if (!cfg) {
        return FA_INVALID_ARGUMENT;
    }
    const uint32_t batch = cfg->batch;
    const uint32_t q_heads = cfg->q_heads;
    const uint32_t kv_heads = cfg->kv_heads;
    const uint32_t q_len = cfg->q_len;
    const uint32_t kv_len = cfg->kv_len;
    const uint32_t head_dim = cfg->head_dim;
    const uint32_t scale_bits = cfg->scale_bits;
    const uint32_t causal_offset = cfg->causal_offset;
    const uint32_t flags = cfg->flags;
    const uint64_t q_row_stride = cfg->q_row_stride;
    const uint64_t q_head_stride = cfg->q_head_stride;
    const uint64_t q_batch_stride = cfg->q_batch_stride;
    const uint64_t k_row_stride = cfg->k_row_stride;
    const uint64_t k_head_stride = cfg->k_head_stride;
    const uint64_t k_batch_stride = cfg->k_batch_stride;
    const uint64_t v_row_stride = cfg->v_row_stride;
    const uint64_t v_head_stride = cfg->v_head_stride;
    const uint64_t v_batch_stride = cfg->v_batch_stride;
    const uint32_t task            = dayan_task_id(DAYAN_TASK_X);
    const uint32_t tasks           = dayan_task_dim(DAYAN_TASK_X);
    const uint32_t scale_magnitude = scale_bits & 0x7fffffffU;
    if (!q || !k || !v || !out || batch == 0 || q_heads == 0 || kv_heads == 0 || q_len == 0 || kv_len == 0 ||
        (flags & ~(kFlagCausal | ggml_dayan_padding::flag)) != 0 || ((flags & ggml_dayan_padding::flag) && (flags != ggml_dayan_padding::flag || !padding_valid || batch != 1 || q_len <= 1 || q_len > ggml_dayan_padding::max_kv || kv_len > ggml_dayan_padding::max_kv || dayan_task_mode() != 1 || SplitKV || GroupedHeads )) || ((flags & kFlagCausal) == 0 && causal_offset != 0) ||
        ((flags & kFlagCausal) != 0 && static_cast<uint64_t>(causal_offset) + q_len > kv_len) ||
        (scale_bits & 0x7f800000U) == 0x7f800000U || ((scale_bits & 0x80000000U) != 0 && scale_magnitude != 0) ||
        // The one-core instantiation also runs under the four-core task mode: the fused executor
        // keeps that mode for its barriers while attention runs data-parallel per task.
        (dayan_task_mode() != Cores && !(Cores == 1 && dayan_task_mode() == 4U)) ||
        (Cores == 4 && tasks != 4) || tasks == 0U || task >= tasks ||
        (Cores == 1 && dayan_task_dim(DAYAN_TASK_Y) != 1U) || !dayan_task_dim(DAYAN_TASK_Y) || dayan_task_dim(DAYAN_TASK_Z) != 1U) {
        return FA_INVALID_ARGUMENT;
    }
    if (head_dim == 0 || head_dim > kMaxHeadDim || (head_dim % kVecLanes) != 0 || head_dim != StorageD) {
        return FA_UNSUPPORTED_HEAD_DIM;
    }
    const uint64_t row_bytes = static_cast<uint64_t>(head_dim) * sizeof(uint16_t);
    if (q_row_stride < row_bytes || k_row_stride < row_bytes || v_row_stride < row_bytes ||
        ((q_row_stride | q_head_stride | q_batch_stride | k_row_stride | k_head_stride | k_batch_stride | v_row_stride |
          v_head_stride | v_batch_stride) &
         63U) != 0U) {
        return FA_INVALID_ARGUMENT;
    }
    if ((q_heads % kv_heads) != 0) {
        return FA_UNSUPPORTED_HEAD_MAPPING;
    }
    if constexpr (SplitKV) {
        static_assert(Cores == 4, "Split-KV uses four cores");
        if (q_len != 1 || ((flags & kFlagCausal) ? causal_offset + 1L : kv_len) < 4) {
            return FA_INVALID_ARGUMENT;
        }
    }

    const float scale_log2e = u32_as_float(scale_bits) * 1.4426950408889634f;
    if ((float_as_u32(scale_log2e) & 0x7f800000U) == 0x7f800000U) {
        return FA_INVALID_ARGUMENT;
    }
    if ((reinterpret_cast<uint64_t>(v) & 63U) != 0) {
        return FA_UNALIGNED_V;
    }

    const uint64_t q_base_addr   = reinterpret_cast<uint64_t>(q);
    const uint64_t k_base_addr   = reinterpret_cast<uint64_t>(k);
    const uint64_t v_base_addr   = reinterpret_cast<uint64_t>(v);
    const uint64_t out_base_addr = reinterpret_cast<uint64_t>(out);
    uint64_t       q_span;
    uint64_t       k_span;
    uint64_t       v_span;
    uint64_t       out_bytes;
    uint64_t       traversal_generations;
    const uint64_t q_tiles  = (static_cast<uint64_t>(q_len) + kBr - 1) / kBr;
    const uint64_t q_groups = (q_tiles + (kSlices * Cores) - 1) / (kSlices * Cores);
    const uint64_t kv_tiles = (static_cast<uint64_t>(kv_len) + kBc - 1) / kBc;
    if (!checked_strided_tensor_span(batch, q_heads, q_len, row_bytes, q_batch_stride, q_head_stride, q_row_stride,
                                     &q_span) ||
        !checked_strided_tensor_span(batch, kv_heads, kv_len, row_bytes, k_batch_stride, k_head_stride, k_row_stride,
                                     &k_span) ||
        !checked_strided_tensor_span(batch, kv_heads, kv_len, row_bytes, v_batch_stride, v_head_stride, v_row_stride,
                                     &v_span) ||
        !checked_tensor_bytes(batch, q_heads, q_len, head_dim, sizeof(float), &out_bytes) ||
        !checked_mul_u64(batch, q_heads, &traversal_generations) ||
        !checked_mul_u64(traversal_generations, q_groups, &traversal_generations) ||
        !checked_mul_u64(traversal_generations, kv_tiles, &traversal_generations) ||
        !valid_address_range(q_base_addr, q_span) || !valid_address_range(k_base_addr, k_span) ||
        !valid_address_range(v_base_addr, v_span) || !valid_address_range(out_base_addr, out_bytes)) {
        return FA_SIZE_OVERFLOW;
    }
    if (ranges_overlap(out_base_addr, out_bytes, q_base_addr, q_span) ||
        ranges_overlap(out_base_addr, out_bytes, k_base_addr, k_span) ||
        ranges_overlap(out_base_addr, out_bytes, v_base_addr, v_span)) {
        return FA_OUTPUT_ALIAS;
    }
    const long uram = (long) dayan_uram_base();
    DAYAN_PARAMS_IF(!uram || dayan_uram_size() < kUramBytes) {
        return FA_INVALID_ARGUMENT;
    }

    State s = {};
    s.cfg = cfg;
    s.padding_valid = padding_valid;
    s.split_kv = SplitKV;
    s.grouped_heads = GroupedHeads;
    s.packed_heads = ggml_dayan_flash_attention_policy::kDecodeHeadPacking && GroupedHeads && q_len == 1;
    // Q35-02/03/04: invocation-local GQA residency, with independent capacity
    // and partial-tile gates. Disabling both restores the stage2 all-fit rule.
    s.cache_enabled = !SplitKV && kCacheBytes != 0 && q_heads > kv_heads &&
        (ggml_dayan_flash_attention_policy::kPrefixCache || kv_len <= kCacheTiles * kBc) &&
        (ggml_dayan_flash_attention_policy::kPartialKVCache || kv_len % kBc == 0);
    s.q = q_base_addr;
    s.k = k_base_addr;
    s.v = v_base_addr;
    s.out = out_base_addr;
    s.uram = (uint64_t) uram & (2 * 1024 * 1024 - 1);
    if (s.uram + kUramBytes > 2 * 1024 * 1024) {
        return FA_INVALID_ARGUMENT;
    }
    s.cores = Cores;
    s.lane = Cores == 4 ? task : 0;
    s.task = Cores == 4 ? dayan_task_id(DAYAN_TASK_Y) : task;
    s.tasks = Cores == 4 ? dayan_task_dim(DAYAN_TASK_Y) : tasks;
    s.scale = float_as_u32(scale_log2e);
    s.head_chunks = 1;
    const long head_ratio = q_heads / kv_heads;
    if (ggml_dayan_flash_attention_policy::kDecodeHeadSharding && GroupedHeads && q_len == 1) {
        const uint64_t head_groups = (uint64_t) batch * kv_heads;
        const uint64_t needed = ((uint64_t) s.tasks - 1) / head_groups + 1;
        s.head_chunks = min_long(head_ratio, needed);
    }
    s.head_chunk_width = (head_ratio + s.head_chunks - 1) / s.head_chunks;
    s.groups = SplitKV ? (head_ratio + kBr - 1) / kBr :
               s.packed_heads ? (s.head_chunk_width + kBr - 1) / kBr : q_groups;
    // A single packed block consumes all heads in this chunk. No later block
    // can hit this KV tag, so a cold cache fill would add only local copies.
    if (s.packed_heads && s.groups == 1) {
        s.cache_enabled = false;
    }
    const uint64_t work = (uint64_t) batch * ((SplitKV || GroupedHeads) ? kv_heads : q_heads) *
                          (GroupedHeads ? s.head_chunks : 1);
    const uint64_t task_work = work > s.task ? (work - 1 - s.task) / s.tasks + 1 : 0;
    if (!checked_mul_u64(task_work, s.groups, &s.blocks) ||
        !checked_mul_u64(s.blocks, s.heads_per_work(), &s.blocks)) {
        return FA_SIZE_OVERFLOW;
    }
    for (long i = 0; i < kVecLanes; ++i) {
        ((uint32_t *) (uram + kUramZero))[i] = 0;
        ((int32_t *) (uram + kUramMaskRows))[i] = i / 8;
        ((int32_t *) (uram + kUramMaskCols))[i] = i % 8;
        ((int32_t *) (uram + kUramMaskDelta))[i] = i % 8 - i / 8;
    }
    if constexpr (Cores == 4) {
        if (!cfg->cluster_workspace && !shared) {
            return FA_INVALID_ARGUMENT;
        }
        auto & cluster = dayan_cluster_state(cfg->cluster_workspace);
        cluster.core[s.lane].uram = uram;
        dayan_cluster_flush(cfg->cluster_workspace, s.lane);
        check(dayan_cluster_sync());
        for (int peer = 0; peer < 4; ++peer) {
            if (peer != (int) s.lane) { dayan_cluster_invalidate(cfg->cluster_workspace, peer); }
            s.peer_uram[peer] = cluster.core[peer].uram;
        }
        check(dayan_cluster_sync());
    }
    dayan_thread_resources_t resources = {};
    resources.local_resource_count = kLocalResources;
    resources.shared_resource_count = Cores == 4 && !SplitKV ? kSharedResources : 0;
    resources.lsu_tcsr_count = 1;
    check(dayan_create_thread("attn-load-q", load_q, &s, &resources));
    resources.lsu_tcsr_count = 2;
    check(dayan_create_thread("attn-load-k", load_kv<SplitKV ? 1 : Cores, false>, &s, &resources));
    check(dayan_create_thread("attn-load-v", load_kv<SplitKV ? 1 : Cores, true>, &s, &resources));
    resources.lsu_tcsr_count = 0;
    resources.vec_tcsr_count = 1;
    check(dayan_create_thread("attn-softmax", softmax, &s, &resources));
    resources.vec_tcsr_count = 0;
    resources.mat_tcsr_count = 1;
    if constexpr (ggml_dayan_flash_attention_policy::kSliceMatWorkers) {
        // SDK allocates child MAT contexts from the lowest available group.
        // These children own parent groups 0, 1 and 2; root QK uses group 3.
        check(dayan_create_thread("attn-pv-0", calculate_pv<Format, 0>, &s, &resources));
        check(dayan_create_thread("attn-pv-1", calculate_pv<Format, 1>, &s, &resources));
        check(dayan_create_thread("attn-qk-1", calculate_qk_worker<Format, 1>, &s, &resources));
    } else {
        check(dayan_create_thread("attn-pv", calculate_pv<Format>, &s, &resources));
    }
    resources.mat_tcsr_count = 0;
    resources.vec_tcsr_count = 1;
    resources.lsu_tcsr_count = 1;
    if constexpr (Cores == 4 && SplitKV) { resources.shared_resource_count = kDayanClusterResources; }
    check(dayan_create_thread("attn-output", output, &s, &resources));
    if constexpr (ggml_dayan_flash_attention_policy::kSliceMatWorkers) {
        calculate_qk<Format, 0, kMatQK>(s);
    } else {
        calculate_qk<Format>(s);
    }
    check(dayan_thread_join_all());
    if constexpr (Cores == 4) {
        check(dayan_cluster_sync());
    }
    return 0;
}

}; // struct Implementation

template <typename Format>
static int run(const DayanFlashAttentionConfig * cfg, const uint16_t * q, const uint16_t * k, const uint16_t * v,
               float * out, const uint32_t * padding_valid) {
    if (!cfg || !dayan_flash_attention_use_tiled_prefill(cfg->q_len, cfg->head_dim) || dayan_task_mode() != 1) {
        return FA_INVALID_ARGUMENT;
    }
    if (cfg->head_dim == 64) {
        return Implementation<64>::template run<Format, 1>(cfg, q, k, v, out, padding_valid);
    }
    return Implementation<128, 64>::template run<Format, 1>(cfg, q, k, v, out, padding_valid);
}

} // namespace ggml_dayan_flash_attention_optimized_detail

namespace ggml_dayan_flash_decode {

struct VTransfer {
    uint32_t full_panels;
    uint32_t tail_rows;
};

constexpr VTransfer v_transfer(uint32_t cols) {
    return {cols / kVPanel, cols % kVPanel};
}

struct Plan {
    uint32_t rows;
    uint32_t visible;

    constexpr explicit operator bool() const { return rows != 0; }
    constexpr uint32_t tiles() const { return visible / kKeyTile + (visible % kKeyTile != 0); }
    constexpr uint32_t cols(uint32_t tile) const {
        const uint32_t remaining = visible - tile * kKeyTile;
        return remaining < kKeyTile ? remaining : kKeyTile;
    }
    constexpr bool last(uint32_t tile) const { return tile + 1 == tiles(); }
    constexpr bool direct_first_pv(uint32_t tile) const { return tile == 0 && !last(tile); }
    constexpr uint32_t state_consumers(uint32_t tile) const { return tile == 0 || last(tile) ? 1 : 2; }

    static constexpr uint32_t pv_k(uint32_t cols) {
        return ((cols + kVPanel - 1) / kVPanel) * kVPanel;
    }
    static constexpr uint32_t softmax_instructions(uint32_t cols, bool masked, bool first, bool last) {
        const uint32_t parts = pv_k(cols) / 8;
        // Take the maximum in score order, then scale it once after reduction.
        return (masked ? 231 : 167) - (16 - parts) * (masked ? 13 : 9) -
               (parts - 1) - (first ? 6 : 0) - (last ? 1 : 6);
    }
};

constexpr Plan plan(uint32_t q_len, uint32_t kv_len, uint32_t q_heads, uint32_t kv_heads,
                    uint32_t dim, uint32_t flags, uint32_t offset) {
    if (!supported(q_len, kv_len, q_heads, kv_heads, dim, flags, offset)) {
        return {};
    }
    const uint32_t rows = q_heads / kv_heads;
    return rows <= kHeadRows ? Plan{rows, flags ? offset + 1 : kv_len} : Plan{};
}

struct Group {
    uint32_t batch;
    uint32_t kv_head;
    uint32_t first_q_head;
};

constexpr Group group(uint64_t work, uint32_t kv_heads, uint32_t rows) {
    const uint32_t kv_head = work % kv_heads;
    return {static_cast<uint32_t>(work / kv_heads), kv_head, kv_head * rows};
}



constexpr long kMaxDim = 128;
struct Expert : ggml_dayan_flash_attention_detail::Pipeline<kHeadRows> {
    static constexpr long kTileM = kTilePV + kHeadRows * kMaxDim * sizeof(float);
    static constexpr long kTileL = kTileM + kStateVectorBytes;
    static constexpr long kTileAlpha = kTileL + kStateVectorBytes;
    static constexpr long kTileMask = kTileAlpha + kStateVectorBytes;

    static bool prepare_mask_at(long destination, long vectors, long rows, long cols, bool causal, long first,
                                long col_blocks = kBc / 8) {
        using namespace ggml_dayan_vec_detail;
        if (rows % 8 == 0 && cols == kBc && (!causal || first >= kBc - 1)) {
            return false;
        }
        const bool tail = rows % 8 || cols < kBc;
        const long row_base = extent(first + kBr, kBr + kBc);
        const long instructions = (causal ? 6 : 1) + (rows % 8 ? 7 : 0) + (cols < kBc ? 7 : 0) + (tail ? 4 : 0) + 1;
        configure_vec_grid((rows + 7) / 8, col_blocks);
        __tx_vec_tcsr_write<kVecV2Base + 3>(0);
        __tx_vec_tcsr_write<kVecV3Base + 4>(32);
        __tx_vec_tcsr_write<VEC_S0_BASE>(row_base);
        begin_vec_block(instructions);
        if (causal) {
            // Compare lane_col - lane_row with first + 8 * group - 8 * part.
            __tx_vec_s_iter_gets<0, 0, 0, 0>();
            __tx_vec_s_iter_gets<1, 0, 0, 1>();
            __tx_vec_s_int32_sub<0, 0, 1>();
            __tx_vec_lsu_s2v_broadcast32<0, 2, 0>();
            __tx_vec_lsu_u2v<1, 2>(vectors + 2 * kVecBytes);
            __tx_vec_vv_int32_cmp<16, 0, 0, 0b110>();
        } else {
            __tx_vec_lsu_g2s<0>(-1);
        }
        if (tail) {
            __tx_vec_lsu_g2v_broadcast32<0, 2>(0);
            __tx_vec_lsu_g2v_mask_broadcast32<0, 0, 0>(1);
        }
        if (rows % 8) {
            __tx_vec_s_iter_gets<1, 0, 0, 0>();
            __tx_vec_lsu_g2s<2>(rows + row_base);
            __tx_vec_s_int32_sub<1, 2, 1>();
            __tx_vec_lsu_s2v_broadcast32<1, 2, 1>();
            __tx_vec_lsu_u2v<1, 2>(vectors);
            __tx_vec_vv_int32_cmp<16, 17, 1, 0b011>();
            __tx_vec_lsu_g2v_mask_broadcast32<0, 0, 1>(0);
        }
        if (cols < kBc) {
            __tx_vec_s_iter_gets<1, 0, 0, 1>();
            __tx_vec_lsu_g2s<2>(cols + kBr);
            __tx_vec_s_int32_sub<1, 2, 1>();
            __tx_vec_lsu_s2v_broadcast32<1, 2, 1>();
            __tx_vec_lsu_u2v<1, 2>(vectors + kVecBytes);
            __tx_vec_vv_int32_cmp<16, 17, 1, 0b011>();
            __tx_vec_lsu_g2v_mask_broadcast32<0, 0, 1>(0);
        }
        if (tail) {
            __tx_vec_lsu_g2v_broadcast32<1, 2>(0);
            __tx_vec_vv_int32_cmp<0, 16, 0, 0b001>();
        }
        __tx_vec_lsu_s2u<0, 3>(destination);
        __asm__ volatile("" ::: "memory");
        __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
        // Both softmax passes read the packed masks from URAM.
        dayan_wait_vec();
        __tx_vec_tcsr_write<kVecDim3>(0);
        __tx_vec_tcsr_write<kVecV2Base + 3>(kVecBytes);
        __tx_vec_tcsr_write<kVecV3Base + 4>(0);
        return true;
    }

    template <bool First, bool Last> static inline void update_output(long base, long out) {
        using namespace ggml_dayan_vec_detail;
        constexpr long instructions = (First ? 2 : 6) + (Last ? 3 : 0);
        begin_vec_block(instructions);
        __tx_vec_lsu_u2v<0, 0>(base + kTilePV);
        if constexpr (!First) {
            __tx_vec_lsu_u2v<1, 0>(out);
            __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileAlpha);
            __tx_vec_vv_fp32_mul<1, 17, 16, 0>();
            __tx_vec_vv_fp32_add<0, 0, 16, 0>();
        }
        if constexpr (Last) {
            __tx_vec_lsu_u2v_broadcast32<1, 2>(base + kTileL);
            __tx_vec_v_fp32_eru<1, 16, 1>();
            __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        }
        __tx_vec_lsu_v2u<0, 0>(out);
        __asm__ volatile("" ::: "memory");
        __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
    }
};
namespace vec = ggml_dayan_vec_detail;

constexpr long kQBytes = kHeadRows * kMaxDim * sizeof(uint16_t);
constexpr long kOBytes = kHeadRows * kMaxDim * sizeof(float);
constexpr long kKVBytes = kKeyTile * kMaxDim * sizeof(uint16_t);
constexpr long kO = 2 * kQBytes;
constexpr long kK = kO + 2 * kOBytes;
constexpr long kV = kK + 2 * kKVBytes;
constexpr long kTiles = kV + 2 * kKVBytes;
// Score/P, PV and online state. The optional column-tail mask is read-only.
constexpr long kTileBytes = Expert::kTileMask;
constexpr long kMasks = kTiles + 2 * kTileBytes;
constexpr long kMaskVectors = kMasks + Expert::kMaskBytes;
constexpr long kLayoutBytes = kMaskVectors + 3 * Expert::kVecBytes;
constexpr long kUramBytes = ((kLayoutBytes + DAYAN_URAM_ALLOCATION_GRANULE - 1) /
                              DAYAN_URAM_ALLOCATION_GRANULE) * DAYAN_URAM_ALLOCATION_GRANULE;
static_assert(kLayoutBytes <= kUramBytes && kKeyTile == Expert::kBc);

enum Resource : long { Q = 0, K = 2, V = 4, Score = 6, P = 8, State = 10, PV = 12, O = 14 };
constexpr uint8_t kResources = 16;
constexpr uint8_t kThreads = 3;
constexpr uint8_t kLsuGroups = 4;
constexpr uint8_t kMatGroups = 2;
constexpr uint8_t kVecGroups = 2;

static inline dayan_resource_t resource(Resource r, long slot) { return DAYAN_LOCAL_RESOURCE(r + slot); }
static inline uint64_t mask(Resource r, long slot) { return DAYAN_RESOURCE_MASK(resource(r, slot)); }
static inline uint32_t phase(uint64_t phases, uint64_t bit) { return (phases & bit) != 0; }

struct Invocation {
    const DayanFlashAttentionConfig * cfg;
    Plan plan;
    uint64_t q, k, v, out;
    long uram, physical_uram;
    uint64_t first_work, work_end, work_step;
    uint32_t scale;
};

static void load(void * argument) {
    const auto & s = *static_cast<const Invocation *>(argument);
    const auto & cfg = *s.cfg;
    const long row_bytes = cfg.head_dim * sizeof(uint16_t);
    Expert::configure_lsu_rows<0>(row_bytes, cfg.q_head_stride, row_bytes);
    Expert::configure_lsu_rows<1>(row_bytes, cfg.k_row_stride, row_bytes);
    Expert::configure_v_transpose<2>(cfg.head_dim, cfg.v_row_stride);
    if (s.plan.visible >= 2 * kVPanel) {
        // DIM0 selects a 64-byte head-dimension strip. DIM1 selects a
        // full token panel while preserving the expert's transposed row pitch.
        __tx_lsu_tcsr_write<2 * LSU_GROUPSZ + LSU_INDIM1STRIDE>(kVPanel * cfg.v_row_stride);
        __tx_lsu_tcsr_write<2 * LSU_GROUPSZ + LSU_OUTDIM1STRIDE>(kVPanel * sizeof(uint16_t));
    }
    const long swizzle = Expert::qk_swizzle(cfg.head_dim);
    __tx_lsu_tcsr_write<LSU_URAMWRITESWIZZLEMBS>(swizzle);
    __tx_lsu_tcsr_write<LSU_GROUPSZ + LSU_URAMWRITESWIZZLEMBS>(swizzle);
    __tx_lsu_tcsr_write<2 * LSU_GROUPSZ + LSU_URAMWRITESWIZZLEMBS>(Expert::kVSwizzle);
    Expert::set_lsu_rows<0>(s.plan.rows);
    long last_k_rows = 0;
    long last_v_rows = kVPanel;
    long last_v_panels = 1;
    long q_slot = 0;
    for (uint64_t w = s.first_work; w < s.work_end; w += s.work_step, q_slot ^= 1) {
        const auto g = group(w, cfg.kv_heads, s.plan.rows);
        const uint64_t q = s.q + g.batch * cfg.q_batch_stride + g.first_q_head * cfg.q_head_stride;
        const uint64_t k = s.k + g.batch * cfg.k_batch_stride + g.kv_head * cfg.k_head_stride;
        const uint64_t v = s.v + g.batch * cfg.v_batch_stride + g.kv_head * cfg.v_head_stride;
        Expert::check(dayan_resource_wait_free(resource(Q, q_slot)));
        __tx_lsu_dma_d2u<0>(s.uram + q_slot * kQBytes, q);
        Expert::check(dayan_resource_produce_lsu(resource(Q, q_slot), 1, 0));
        for (uint32_t tile = 0; tile < s.plan.tiles(); ++tile) {
            const long slot = tile & 1;
            const long cols = s.plan.cols(tile);
            const uint64_t first = static_cast<uint64_t>(tile) * kKeyTile;
            Expert::check(dayan_resource_wait_free(resource(K, slot)));
            if (last_k_rows != cols) {
                Expert::set_lsu_rows<1>(cols);
                last_k_rows = cols;
            }
            __tx_lsu_dma_d2u<1>(s.uram + kK + slot * kKVBytes, k + first * cfg.k_row_stride);
            Expert::check(dayan_resource_produce_lsu(resource(K, slot), 1, 0));

            // The consumer of the previous V slot may still be in PV. Leave
            // the next K in flight while waiting for that V slot independently.
            Expert::check(dayan_resource_wait_free(resource(V, slot)));
            const auto transfer = v_transfer(cols);
            const long dest = s.uram + kV + slot * kKVBytes;
            const uint64_t source = v + first * cfg.v_row_stride;
            if (transfer.full_panels) {
                if (last_v_rows != kVPanel) {
                    __tx_lsu_tcsr_write<2 * LSU_GROUPSZ + LSU_BLOCK>(kVPanel - 1);
                    last_v_rows = kVPanel;
                }
                if (last_v_panels != transfer.full_panels) {
                    __tx_lsu_tcsr_write<2 * LSU_GROUPSZ + LSU_DIM1>(transfer.full_panels - 1);
                    last_v_panels = transfer.full_panels;
                }
                __tx_lsu_dma_d2u<2>(dest, source);
            }
            if (transfer.tail_rows) {
                if (last_v_rows != transfer.tail_rows) {
                    __tx_lsu_tcsr_write<2 * LSU_GROUPSZ + LSU_BLOCK>(transfer.tail_rows - 1);
                    last_v_rows = transfer.tail_rows;
                }
                if (last_v_panels != 1) {
                    __tx_lsu_tcsr_write<2 * LSU_GROUPSZ + LSU_DIM1>(0);
                    last_v_panels = 1;
                }
                const long tail = transfer.full_panels * kVPanel;
                __tx_lsu_dma_d2u<2>(dest + tail * sizeof(uint16_t), source + tail * cfg.v_row_stride);
            }
            Expert::check(dayan_resource_produce_lsu(resource(V, slot), 1, 0));
        }
    }
    dayan_wait_lsu();
}

template <typename Format> static void qk(const Invocation & s) {
    // The PV child owns parent MAT group 0. The root owns group 1.
    constexpr long mat = 1;
    const long d = s.cfg->head_dim;
    const long uram = s.physical_uram;
    Expert::configure_mat<Format, mat>(s.plan.rows, kKeyTile, d, d * 2, d * 2, kKeyTile * 4);
    __tx_mat_tcsr_write<mat * MAT_GROUPSZ + MAT_ASWIZZLEMBS>(Expert::qk_swizzle(d));
    __tx_mat_tcsr_write<mat * MAT_GROUPSZ + MAT_BSWIZZLEMBS>(Expert::qk_swizzle(d));
    uint64_t phases = 0;
    long last_cols = kKeyTile;
    long q_slot = 0;
    for (uint64_t w = s.first_work; w < s.work_end; w += s.work_step, q_slot ^= 1) {
        const uint64_t q = mask(Q, q_slot);
        for (uint32_t tile = 0; tile < s.plan.tiles(); ++tile) {
            const long slot = tile & 1;
            const long cols = s.plan.cols(tile);
            const uint64_t k = mask(K, slot);
            Expert::check(dayan_resource_wait(mask(Score, slot) | mask(P, slot), q | k, phases, 0));
            if (last_cols != cols) {
                __tx_mat_tcsr_write<mat * MAT_GROUPSZ + MAT_N>(cols - 1);
                last_cols = cols;
            }
            __tx_mat_mm<mat>(uram + kTiles + slot * kTileBytes + Expert::kTileScore,
                             uram + q_slot * kQBytes, uram + kK + slot * kKVBytes);
            const uint64_t release = k | (s.plan.last(tile) ? q : 0);
            Expert::check(dayan_resource_produce_mat(resource(Score, slot), 1, release));
            phases ^= release;
        }
    }
    dayan_wait_mat();
}

// Stage 3 online recurrence, with SFU Exp2 and a variable number of live 8-column parts.
template <bool Mask, bool First, bool Last>
static inline void softmax_tile(long base, long previous, long mask_base, long cols, uint32_t scale) {
    using namespace vec;
    const long parts = Plan::pv_k(cols) / 8;
    const long instructions = Plan::softmax_instructions(cols, Mask, First, Last);
    begin_vec_block(instructions);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(scale);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0xff7fffffU);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0);
    for (long p = 0; p < parts; ++p) {
        __tx_vec_lsu_u2v<0, 0>(base + Expert::kTileScore + p * 32);
        if constexpr (Mask) {
            __tx_vec_lsu_u2s<0, 3>(mask_base + p * 32);
            __tx_vec_vv_mux2<0, 17, 0, 0>();
        }
        if (p) {
            __tx_vec_vv_fp32_max<0, Mask ? 2 : 1, 0, 0>();
        }
    }
    for (long amount = 4; amount; amount /= 2) {
        __tx_vec_shuffle_xor<1, 0>(amount);
        __tx_vec_vv_fp32_max<0, 0, 16, 0>();
    }
    // Nonnegative scale preserves the ordering of finite scores. Keep M,
    // the second pass and the cross-tile recurrence in scaled coordinates.
    // Q1 age was 2 after the constant broadcasts; each of the three XOR
    // shuffles pushes Q1, making the scale age 5 (selector 16 + 5).
    __tx_vec_vv_fp32_mul<0, 0, 21, 0>();
    if constexpr (First) {
        __tx_vec_lsu_g2v_broadcast32<1, 0>(0xff7fffffU);
    } else {
        __tx_vec_lsu_u2v<1, 1>(previous + Expert::kTileM);
    }
    __tx_vec_vv_fp32_max<1, 0, 16, 0>();
    for (long p = 0; p < parts; ++p) {
        __tx_vec_lsu_u2v<0, 0>(base + Expert::kTileScore + p * 32);
        __tx_vec_vv_fp32_mul<0, 0, 23, 0>();
        __tx_vec_vv_fp32_sub<0, 0, 16, 0>();
        __tx_vec_v_fp32_sfu<0, 0, 1>();
        if constexpr (Mask) {
            __tx_vec_lsu_u2s<0, 3>(mask_base + p * 32);
            __tx_vec_vv_mux2<0, 21, 0, 0>();
        }
        __tx_vec_lsu_v2u<0, 0>(base + Expert::kTileScore + p * 32);
        if (p) {
            __tx_vec_vv_fp32_add<0, Mask ? 5 : 4, 0, 0>();
        }
    }
    if constexpr (!First) {
        __tx_vec_vv_fp32_sub<0, 17, 16, 0>();
        __tx_vec_v_fp32_sfu<0, 0, 1>();
        __tx_vec_lsu_v2u<0, 2>(base + Expert::kTileAlpha);
        __tx_vec_lsu_u2v<1, 1>(previous + Expert::kTileL);
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        __tx_vec_vv_fp32_add<0, 3, 0, 0>();
    }
    if constexpr (Last) {
        for (long amount = 4; amount; amount /= 2) {
            __tx_vec_shuffle_xor<1, 0>(amount);
            __tx_vec_vv_fp32_add<0, 0, 16, 0>();
        }
    }
    __tx_vec_lsu_v2u<0, 1>(base + Expert::kTileL);
    if constexpr (!Last) {
        // Only the next tile needs M. The output path reads L and alpha.
        constexpr long m_age = 16 + (First ? 0 : 1);
        __tx_vec_lsu_v2u<m_age, 1>(base + Expert::kTileM);
    }
    __asm__ volatile("" ::: "memory");
    __tx_vec_tcsr_write<kVecControl>(vec_control(instructions));
}

template <bool Mask>
static inline void submit_softmax(long base, long prev, long mask_base, long cols,
                                  uint32_t scale, bool first, bool last) {
    if (first) {
        if (last) softmax_tile<Mask, true, true>(base, prev, mask_base, cols, scale);
        else softmax_tile<Mask, true, false>(base, prev, mask_base, cols, scale);
    } else {
        if (last) softmax_tile<Mask, false, true>(base, prev, mask_base, cols, scale);
        else softmax_tile<Mask, false, false>(base, prev, mask_base, cols, scale);
    }
}

static void softmax(void * argument) {
    const auto & s = *static_cast<const Invocation *>(argument);
    const long tail = s.plan.cols(s.plan.tiles() - 1);
    const long tail_mask = s.uram + kMasks;
    const long row_groups = (s.plan.rows + 7) / 8;
    Expert::initialize_vec();
    // Both XOR reductions stay within one 8-column score row. Scratch also
    // has room for rounded rows, while MAT and output use only live query rows.
    // Therefore only padding within a live row needs masking.
    const bool masked_tail = tail != Plan::pv_k(tail) &&
        Expert::prepare_mask_at(tail_mask, s.uram + kMaskVectors, row_groups * 8, tail, false, 0,
                                Plan::pv_k(tail) / 8);
    vec::configure_vec_grid(row_groups);
    uint64_t score_phases = 0;
    uint64_t state_phases = 0;
    for (uint64_t w = s.first_work; w < s.work_end; w += s.work_step) {
        for (uint32_t tile = 0; tile < s.plan.tiles(); ++tile) {
            const long slot = tile & 1;
            const bool first = tile == 0;
            const bool last = s.plan.last(tile);
            const long cols = s.plan.cols(tile);
            const long base = s.uram + kTiles + slot * kTileBytes;
            const long prev = s.uram + kTiles + (slot ^ 1) * kTileBytes;
            const uint64_t score = mask(Score, slot);
            const uint64_t prev_state = first ? 0 : mask(State, slot ^ 1);
            const uint64_t state = mask(State, slot);
            Expert::check(dayan_resource_wait(state, score | prev_state,
                                               score_phases | (prev_state & ~state_phases), 0));
            if (last && masked_tail) {
                submit_softmax<true>(base, prev, tail_mask, cols, s.scale, first, last);
            } else {
                submit_softmax<false>(base, prev, tail_mask, cols, s.scale, first, last);
            }
            Expert::check(dayan_resource_produce_vec(resource(P, slot), 1, score));
            // The direct first PV does not read alpha or L. Other outputs
            // consume one credit and the next softmax consumes the other.
            const uint32_t readers = s.plan.state_consumers(tile);
            Expert::check(dayan_resource_produce_vec(resource(State, slot), readers, prev_state));
            score_phases ^= score;
            state_phases ^= state;
        }
    }
    dayan_wait_vec();
}

template <typename Format> static void pv_output(void * argument) {
    using namespace vec;
    const auto & s = *static_cast<const Invocation *>(argument);
    const auto & cfg = *s.cfg;
    const long d = cfg.head_dim;
    constexpr long value_type = Format::kMatDataType == BaseNPUInstBuilder::DT_BF16 ?
        BaseNPUInstBuilder::DT_MATIN_BF16 : BaseNPUInstBuilder::DT_MATIN_FP16;
    Expert::configure_mat<Format, 0>(s.plan.rows, d, kKeyTile, kKeyTile * 4, kKeyTile * 2, d * 4);
    __tx_mat_tcsr_write<MAT_DATATYPE>(MAT_DATATYPE_PAIR(BaseNPUInstBuilder::DT_MATIN_TF32, value_type));
    __tx_mat_tcsr_write<MAT_BSWIZZLEMBS>(Expert::kVSwizzle);
    Expert::configure_lsu_rows<0>(d * 4, d * 4, d * 4);
    Expert::set_lsu_rows<0>(s.plan.rows);
    configure_vec_grid(s.plan.rows, d / 64);
    configure_vec_iterator<kVecV0Base>(0, 0, d * 4, Expert::kVecBytes);
    configure_vec_iterator<kVecV2Base>(0, 0, 32, 0);
    uint64_t phases = 0;
    long mat_k = kKeyTile;
    long out_slot = 0;
    for (uint64_t w = s.first_work; w < s.work_end; w += s.work_step, out_slot ^= 1) {
        const long out_offset = kO + out_slot * kOBytes;
        const long out = s.uram + out_offset;
        const auto output = resource(O, out_slot);
        const uint64_t o = mask(O, out_slot);
        Expert::check(dayan_resource_wait_free(output));
        for (uint32_t tile = 0; tile < s.plan.tiles(); ++tile) {
            const long slot = tile & 1;
            const bool first = tile == 0;
            const bool last = s.plan.last(tile);
            const bool direct = s.plan.direct_first_pv(tile);
            const uint64_t inputs = mask(P, slot) | mask(V, slot);
            const uint64_t state = direct ? 0 : mask(State, slot);
            const uint64_t pv = mask(PV, slot);
            Expert::check(dayan_resource_wait(direct ? 0 : pv, inputs | state, phases, 0));
            const long live_k = Plan::pv_k(s.plan.cols(tile));
            if (mat_k != live_k) {
                __tx_mat_tcsr_write<MAT_K>(live_k - 1);
                mat_k = live_k;
            }
            const long base = s.uram + kTiles + slot * kTileBytes;
            const long mat_base = s.physical_uram + kTiles + slot * kTileBytes;
            __tx_mat_mm<0>(direct ? s.physical_uram + out_offset : mat_base + Expert::kTilePV,
                           mat_base + Expert::kTileScore, s.physical_uram + kV + slot * kKVBytes);
            if (direct) {
                Expert::check(dayan_resource_consume_mat(inputs));
                dayan_wait_mat();
            } else {
                Expert::check(dayan_resource_produce_mat(resource(PV, slot), 1, inputs));
                Expert::check(dayan_resource_wait_ready(resource(PV, slot), phase(phases, pv)));
                // MAT may overlap the previous VEC update. O updates themselves
                // are ordered and the last one is drained before the store.
                if (!first) {
                    // Tile 0 wrote O directly in MAT, so there is no
                    // earlier VEC update to drain at tile 1.
                    if (tile > 1) dayan_wait_vec();
                    if (last) Expert::update_output<false, true>(base, out);
                    else Expert::update_output<false, false>(base, out);
                } else {
                    Expert::update_output<true, true>(base, out);
                }
                if (last) {
                    Expert::check(dayan_resource_produce_vec(output, 1, pv | state));
                } else {
                    Expert::check(dayan_resource_consume_vec(pv | state));
                }
                phases ^= pv;
            }
            phases ^= inputs | state;
            // The softmax alone consumes the first nonfinal state generation.
            if (direct) phases ^= mask(State, slot);
        }
        Expert::check(dayan_resource_wait_ready(output, phase(phases, o)));
        const auto g = group(w, cfg.kv_heads, s.plan.rows);
        const uint64_t row = static_cast<uint64_t>(g.batch) * cfg.q_heads + g.first_q_head;
        __tx_lsu_dma_u2d<0>(s.out + row * d * sizeof(float), out);
        Expert::check(dayan_resource_consume_lsu(o));
        phases ^= o;
    }
    // The other slot can be used while the last store drains. Join must still
    // cover every final DMA before the host reads the output.
    dayan_wait_lsu();
}

template <typename Format>
static int run(const DayanFlashAttentionConfig * cfg, const uint16_t * q, const uint16_t * k,
               const uint16_t * v, float * out) {
    if (!cfg || !q || !k || !v || !out || !cfg->batch || dayan_task_mode() != 1 ||
        dayan_task_dim(DAYAN_TASK_Y) != 1 || dayan_task_dim(DAYAN_TASK_Z) != 1) {
        return Expert::FA_INVALID_ARGUMENT;
    }
    const auto p = plan(cfg->q_len, cfg->kv_len, cfg->q_heads, cfg->kv_heads,
                        cfg->head_dim, cfg->flags, cfg->causal_offset);
    const uint32_t task = dayan_task_id(DAYAN_TASK_X);
    const uint32_t tasks = dayan_task_dim(DAYAN_TASK_X);
    const uint64_t row_bytes = cfg->head_dim * sizeof(uint16_t);
    const uint64_t qa = reinterpret_cast<uint64_t>(q), ka = reinterpret_cast<uint64_t>(k);
    const uint64_t va = reinterpret_cast<uint64_t>(v), oa = reinterpret_cast<uint64_t>(out);
    if (!p || task >= tasks || cfg->q_row_stride < row_bytes || cfg->k_row_stride < row_bytes ||
        cfg->v_row_stride < row_bytes ||
        ((qa | ka | va | oa | cfg->q_row_stride | cfg->q_head_stride | cfg->q_batch_stride |
          cfg->k_row_stride | cfg->k_head_stride | cfg->k_batch_stride |
          cfg->v_row_stride | cfg->v_head_stride | cfg->v_batch_stride) & 63U)) {
        return Expert::FA_INVALID_ARGUMENT;
    }
    const uint32_t scale = float_as_u32(u32_as_float(cfg->scale_bits) * 1.4426950408889634f);
    if ((scale & 0x7f800000U) == 0x7f800000U || ((scale & 0x80000000U) && (scale & 0x7fffffffU))) {
        return Expert::FA_INVALID_ARGUMENT;
    }
    uint64_t qs, ks, vs, os;
    if (!Expert::checked_strided_tensor_span(cfg->batch, cfg->q_heads, 1, row_bytes,
                                            cfg->q_batch_stride, cfg->q_head_stride, cfg->q_row_stride, &qs) ||
        !Expert::checked_strided_tensor_span(cfg->batch, cfg->kv_heads, cfg->kv_len, row_bytes,
                                            cfg->k_batch_stride, cfg->k_head_stride, cfg->k_row_stride, &ks) ||
        !Expert::checked_strided_tensor_span(cfg->batch, cfg->kv_heads, cfg->kv_len, row_bytes,
                                            cfg->v_batch_stride, cfg->v_head_stride, cfg->v_row_stride, &vs) ||
        !Expert::checked_tensor_bytes(cfg->batch, cfg->q_heads, 1, cfg->head_dim, sizeof(float), &os) ||
        !Expert::valid_address_range(qa, qs) || !Expert::valid_address_range(ka, ks) ||
        !Expert::valid_address_range(va, vs) || !Expert::valid_address_range(oa, os)) {
        return Expert::FA_SIZE_OVERFLOW;
    }
    if (Expert::ranges_overlap(oa, os, qa, qs) || Expert::ranges_overlap(oa, os, ka, ks) ||
        Expert::ranges_overlap(oa, os, va, vs)) {
        return Expert::FA_OUTPUT_ALIAS;
    }
    const uint64_t work = static_cast<uint64_t>(cfg->batch) * cfg->kv_heads;
    if (task >= work) return 0;
    const long raw = reinterpret_cast<long>(dayan_uram_base());
    const long uram = raw & (2 * 1024 * 1024 - 1);
    if (!raw || dayan_uram_size() < kUramBytes || uram + kUramBytes > 2 * 1024 * 1024) {
        return Expert::FA_INVALID_ARGUMENT;
    }
    if (p.visible % kVPanel) {
        for (long i = 0; i < Expert::kVecLanes; ++i) {
            reinterpret_cast<int32_t *>(raw + kMaskVectors + Expert::kVecBytes)[i] = i % 8;
        }
    }
    Invocation s{cfg, p, qa, ka, va, oa, raw, uram, task, work, tasks, scale};
    dayan_thread_resources_t r = {};
    r.local_resource_count = kResources;
    r.lsu_tcsr_count = 3;
    Expert::check(dayan_create_thread("decode-load-qkv", load, &s, &r));
    r.lsu_tcsr_count = 0;
    r.vec_tcsr_count = 1;
    Expert::check(dayan_create_thread("decode-softmax", softmax, &s, &r));
    r.lsu_tcsr_count = 1;
    r.mat_tcsr_count = 1;
    Expert::check(dayan_create_thread("decode-pv-out", pv_output<Format>, &s, &r));
    qk<Format>(s);
    Expert::check(dayan_thread_join_all());
    return 0;
}

} // namespace ggml_dayan_flash_decode
#endif
