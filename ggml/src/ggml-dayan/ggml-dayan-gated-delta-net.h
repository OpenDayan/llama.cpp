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

#include <dayan_intrinsics.h>
#include <dayan_sys.h>
#include <stdint.h>
#include "ggml-dayan-workers.h"

namespace ggml_dayan_gdn_detail {

using ggml_dayan_matmul_detail::NativeContext;

constexpr uint32_t kHeadDim     = 128;
constexpr long     kLanes       = 64;
constexpr long     kVecBytes    = kLanes * sizeof(float);
constexpr long     kStateStride = kHeadDim * sizeof(float) + 64;
constexpr long     kScalarStride = 32;
constexpr long     kRowsPerGroup = kLanes;
constexpr long     kRowGroups    = kHeadDim / kRowsPerGroup;
constexpr long     kRowsPerThread = 8;
constexpr long     kMaskGroupBytes = kRowsPerGroup * kScalarStride;

constexpr long kUramState       = 0x00000;
constexpr long kUramQ           = kHeadDim * kStateStride;
constexpr long kUramK           = kUramQ + 0x200;
constexpr long kUramV           = kUramQ + 0x400;
constexpr long kUramG           = kUramQ + 0x600;
constexpr long kUramGate        = kUramQ + 0x800;
constexpr long kUramGatedK      = kUramQ + 0xa00;
constexpr long kUramMaskTable   = kUramQ + 0xc00;
constexpr long kUramOutputPacked = kUramMaskTable + kRowGroups * kMaskGroupBytes;
constexpr long kUramBeta        = kUramOutputPacked + kMaskGroupBytes + kVecBytes;
constexpr long kUramLog2E       = kUramBeta + 64;
constexpr long kUramEnd         = kUramLog2E + 64;

static_assert(kUramEnd <= DAYAN_GATED_DELTA_NET_TASK_URAM_BYTES, "Gated Delta Net URAM layout is too large");
static_assert(kUramEnd <= 128U * 1024U, "Gated Delta Net worker exceeds URAM budget");

enum VecTcsr {
    kVecControl = 0,
    kVecSync    = 1,
    kVecDim0    = 2,
    kVecDim1    = 3,
    kVecDim2    = 4,
    kVecDim3    = 5,
    kVecDim4    = 6,
    kVecDim5    = 7,
    kVecS0Base  = 9,
    kVecV0Base  = 37,
    kVecV1Base  = 44,
    kVecV2Base  = 51,
    kVecV3Base  = 58,
};

static inline uint64_t uram_address(long offset, const NativeContext & context = {}) {
    return ggml_dayan_matmul_detail::native_uram(context) + offset;
}

template <typename T> static inline T * uram_pointer(long offset, const NativeContext & context = {}) {
    return reinterpret_cast<T *>(uram_address(offset, context));
}

template <long Base>
static inline void configure_vec_iterator(long dim0_stride, long dim1_stride, long dim2_stride, long dim3_stride) {
    __tx_vec_tcsr_write<Base>(0);
    __tx_vec_tcsr_write<Base + 1>(dim0_stride);
    __tx_vec_tcsr_write<Base + 2>(dim1_stride);
    __tx_vec_tcsr_write<Base + 3>(dim2_stride);
    __tx_vec_tcsr_write<Base + 4>(dim3_stride);
    __tx_vec_tcsr_write<Base + 5>(0);
    __tx_vec_tcsr_write<Base + 6>(0);
    if constexpr (Base == kVecV0Base) {
        __tx_vec_tcsr_write<VEC_V0_URAM_CHANNEL_STRIDE>(32);
    } else if constexpr (Base == kVecV1Base) {
        __tx_vec_tcsr_write<VEC_V1_URAM_CHANNEL_STRIDE>(32);
    } else if constexpr (Base == kVecV2Base) {
        __tx_vec_tcsr_write<VEC_V2_URAM_CHANNEL_STRIDE>(32);
    } else if constexpr (Base == kVecV3Base) {
        __tx_vec_tcsr_write<VEC_V3_URAM_CHANNEL_STRIDE>(32);
    }
}

static inline void configure_vec_recurrence() {
    // Each outer context updates eight state rows and packs eight outputs.
    __tx_vec_tcsr_write<kVecDim0>(kRowsPerThread - 1);
    __tx_vec_tcsr_write<kVecDim1>(0);
    __tx_vec_tcsr_write<kVecDim2>(kRowsPerGroup / kRowsPerThread - 1);
    __tx_vec_tcsr_write<kVecDim3>(kRowGroups - 1);
    __tx_vec_tcsr_write<kVecDim4>(0);
    __tx_vec_tcsr_write<kVecDim5>(0);

    configure_vec_iterator<kVecS0Base>(1, 0, 0, 0);
    configure_vec_iterator<kVecV0Base>(0, 0, 0, 0);
    configure_vec_iterator<kVecV1Base>(kStateStride, 0, kRowsPerThread * kStateStride, kRowsPerGroup * kStateStride);
    configure_vec_iterator<kVecV2Base>(0, 0, kRowsPerThread * sizeof(float), kVecBytes);
    configure_vec_iterator<kVecV3Base>(kScalarStride, 0, 0, 0);
}

static inline long vec_control(long prologue0, long prologue1, long loop, long epilogue1, long epilogue0) {
    return static_cast<long>((static_cast<uint64_t>(prologue0) & 0xffU) |
                             ((static_cast<uint64_t>(prologue1) & 0xffU) << 8) |
                             ((static_cast<uint64_t>(loop) & 0xffU) << 16) |
                             ((static_cast<uint64_t>(epilogue1) & 0xffU) << 24) |
                             ((static_cast<uint64_t>(epilogue0) & 0xffU) << 32));
}

static inline void begin_vec_block(long instructions) {
    long free_entries;
    do {
        __tx_vec_tcsr_read<kVecControl>(free_entries);
    } while (free_entries < instructions);
}

static inline void start_vec_block(long prologue0, long prologue1, long loop, long epilogue1, long epilogue0) {
    // Keep CPU URAM stores before VEC submission.
    __asm__ volatile("" ::: "memory");
    __tx_vec_tcsr_write<kVecSync>(0);
    __tx_vec_tcsr_write<kVecControl>(vec_control(prologue0, prologue1, loop, epilogue1, epilogue0));
}

template <long Group>
static inline void configure_lsu_rows(long rows, long row_bytes, long input_stride, long output_stride) {
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCK>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM0>(row_bytes / 64 - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM1>(rows - 1);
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

static inline void emit_sum_64() {
    __tx_vec_shuffle_xor<0, 0>(32);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<0, 0>(16);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<0, 0>(8);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<0, 0>(4);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<0, 0>(2);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<0, 0>(1);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
}

static inline void emit_dot_half(uint64_t input, uint64_t state) {
    __tx_vec_lsu_u2v<0, 0>(input);
    __tx_vec_lsu_u2v<1, 1>(state);
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
}

template <long Delta, long Gate>
static inline void emit_update_half(uint64_t state, uint64_t key, uint64_t query) {
    __tx_vec_vv_fp32_mul<0, 18, Gate, 0>();
    __tx_vec_lsu_u2v<0, 0>(key);
    __tx_vec_vv_fp32_mul<0, Delta, 0, 0>();
    __tx_vec_vv_fp32_add<0, 0, 2, 0>();
    __tx_vec_lsu_v2u<0, 1>(state);
    __tx_vec_lsu_u2v<0, 0>(query);
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
}

static inline void configure_vec_outer(long rows, long halves = 1) {
    __tx_vec_tcsr_write<kVecDim0>(0);
    __tx_vec_tcsr_write<kVecDim1>(0);
    __tx_vec_tcsr_write<kVecDim2>(rows - 1);
    __tx_vec_tcsr_write<kVecDim3>(halves - 1);
    __tx_vec_tcsr_write<kVecDim4>(0);
    __tx_vec_tcsr_write<kVecDim5>(0);
}

static inline void issue_scalar_gate(uint64_t input, const NativeContext & context = {}) {
    constexpr long instructions = 5;
    configure_vec_outer(1);
    __tx_vec_tcsr_write<VEC_V3_URAM_CHANNEL_STRIDE>(32);
    begin_vec_block(instructions);
    __tx_vec_lsu_u2v_broadcast32<0, 0>(input);
    __tx_vec_lsu_u2v_broadcast32<1, 1>(uram_address(kUramLog2E, context));
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    __tx_vec_v_fp32_sfu<0, 0, 1>();
    __tx_vec_lsu_v2u<0, 3>(uram_address(kUramGate, context));
    start_vec_block(instructions, instructions, instructions, instructions, instructions);
    dayan_wait_vec();
}

static inline void issue_vector_gate(uint64_t input, const NativeContext & context = {}) {
    constexpr long instructions = 5;
    configure_vec_outer(kRowGroups);
    configure_vec_iterator<kVecV0Base>(0, 0, kVecBytes, 0);
    configure_vec_iterator<kVecV1Base>(0, 0, 0, 0);
    configure_vec_iterator<kVecV2Base>(0, 0, 0, 0);
    configure_vec_iterator<kVecV3Base>(0, 0, kVecBytes, 0);
    begin_vec_block(instructions);
    __tx_vec_lsu_u2v<0, 0>(input);
    __tx_vec_lsu_u2v_broadcast32<1, 1>(uram_address(kUramLog2E, context));
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    __tx_vec_v_fp32_sfu<0, 0, 1>();
    __tx_vec_lsu_v2u<0, 3>(uram_address(kUramGate, context));
    start_vec_block(instructions, instructions, instructions, instructions, instructions);
    dayan_wait_vec();
}

template <long GateHalfStride>
static inline void issue_gated_key(const NativeContext & context = {}) {
    constexpr long instructions = 4;
    configure_vec_outer(kRowGroups);
    __tx_vec_tcsr_write<kVecV0Base + 3>(kVecBytes);
    __tx_vec_tcsr_write<kVecV1Base + 3>(GateHalfStride);
    __tx_vec_tcsr_write<kVecV3Base + 3>(kVecBytes);
    __tx_vec_tcsr_write<VEC_V0_URAM_CHANNEL_STRIDE>(32);
    __tx_vec_tcsr_write<VEC_V1_URAM_CHANNEL_STRIDE>(32);
    begin_vec_block(instructions);
    __tx_vec_lsu_u2v<0, 0>(uram_address(kUramK, context));
    __tx_vec_lsu_u2v<1, 1>(uram_address(kUramGate, context));
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    __tx_vec_lsu_v2u<0, 3>(uram_address(kUramGatedK, context));
    start_vec_block(instructions, instructions, instructions, instructions, instructions);
    dayan_wait_vec();
}

template <long GateHalfStride>
static inline void emit_recurrence_row(uint32_t scale_bits, const NativeContext & context = {}) {
    // Queue 1 keeps both state halves until their updates finish.
    emit_dot_half(uram_address(kUramGatedK, context), uram_address(kUramState, context));
    emit_dot_half(uram_address(kUramGatedK + kVecBytes, context), uram_address(kUramState + kVecBytes, context));
    __tx_vec_vv_fp32_add<0, 0, 2, 0>();
    emit_sum_64();
    __tx_vec_s_iter_gets<0, 0, 0, 0>();
    __tx_vec_shuffle_broadcast_dyn<0, 18, 0>();
    __tx_vec_vv_fp32_sub<0, 0, 1, 0>();
    __tx_vec_lsu_u2v_broadcast32<0, 0>(uram_address(kUramBeta, context));
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<1, 0>(0);

    emit_update_half<16, GateHalfStride == 0 ? 20 : 21>(uram_address(kUramState, context), uram_address(kUramK, context), uram_address(kUramQ, context));
    __tx_vec_shuffle_xor<1, 0>(0);
    emit_update_half<17, 21>(uram_address(kUramState + kVecBytes, context), uram_address(kUramK + kVecBytes, context),
                            uram_address(kUramQ + kVecBytes, context));
    __tx_vec_vv_fp32_add<0, 16, 0, 0>();
    emit_sum_64();
    __tx_vec_lsu_g2v_broadcast32<0, 0>(scale_bits);
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_lsu_u2s<0, 3>(uram_address(kUramMaskTable, context));
    __tx_vec_vv_mux2<1, GateHalfStride == 0 ? 22 : 23, 0, 0>();
    // Restore V, gate halves and packed output for the next row.
    if constexpr (GateHalfStride == 0) {
        __tx_vec_shuffle_xor<1, 22>(0);
        __tx_vec_shuffle_xor<1, 22>(0);
    } else {
        __tx_vec_shuffle_xor<1, 23>(0);
        __tx_vec_shuffle_xor<1, 23>(0);
        __tx_vec_shuffle_xor<1, 23>(0);
    }
}

template <long GateHalfStride>
static inline void issue_recurrence(uint32_t scale_bits, const NativeContext & context = {}) {
    constexpr long prologue0 = 0;
    constexpr long group_prologue = GateHalfStride == 0 ? 3 : 4;
    constexpr long row_instructions = GateHalfStride == 0 ? 59 : 60;
    constexpr long group_epilogue = 2;
    const long prologue1 = prologue0 + group_prologue;
    const long loop = prologue1 + row_instructions;
    const long epilogue1 = loop + group_epilogue;

    begin_vec_block(epilogue1);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0);
    __tx_vec_lsu_u2v<1, 0>(uram_address(kUramGate, context));
    if constexpr (GateHalfStride != 0) {
        __tx_vec_lsu_u2v<1, 0>(uram_address(kUramGate + GateHalfStride, context));
    }
    __tx_vec_lsu_u2v<1, 2>(uram_address(kUramV, context));
    emit_recurrence_row<GateHalfStride>(scale_bits, context);
    __tx_vec_lsu_g2s<0>((1U << kRowsPerThread) - 1);
    __tx_vec_lsu_v2u_mask<GateHalfStride == 0 ? 18 : 19, 2, 0>(uram_address(kUramOutputPacked, context));
    start_vec_block(prologue0, prologue1, loop, epilogue1, epilogue1);
}

template <long Column>
static inline void emit_decode_cached_update(const NativeContext & context) {
    // Q1 entries 0/1 hold delta/gate; the remaining state/key pairs stay live.
    __tx_vec_vv_fp32_mul<0, 48 - 2 * Column, 17, 0>();
    __tx_vec_vv_fp32_mul<0, 16, 49 - 2 * Column, 0>();
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_lsu_v2u<0, 1>(uram_address(kUramState + Column * kScalarStride, context));
    __tx_vec_lsu_u2v<0, 0>(uram_address(kUramQ + Column * kScalarStride, context));
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_vv_fp32_add<0, 0, 5, 0>();
}

static inline void issue_decode(uint32_t scale_bits, const NativeContext & context = {}) {
    configure_vec_outer(kHeadDim / 8);
    __tx_vec_tcsr_write<kVecDim0>(kHeadDim / 16 - 1);
    configure_vec_iterator<kVecV0Base>(kScalarStride, 0, 0, 0);
    configure_vec_iterator<kVecV1Base>(kScalarStride, 0, 8 * kStateStride, 0);
    configure_vec_iterator<kVecV3Base>(0, 0, kScalarStride, 0);
    __tx_vec_tcsr_write<VEC_V0_URAM_CHANNEL_STRIDE>(0);
    __tx_vec_tcsr_write<VEC_V1_URAM_CHANNEL_STRIDE>(kStateStride);
    __tx_vec_tcsr_write<VEC_V3_URAM_CHANNEL_STRIDE>(0);
    const uint32_t gate_bits = *uram_pointer<uint32_t>(kUramGate, context);
    const uint32_t beta_bits = *uram_pointer<uint32_t>(kUramBeta, context);

    begin_vec_block(154);
    for (long column = 0; column < kHeadDim / 16; ++column) {
        const long offset = column * kScalarStride;
        __tx_vec_lsu_u2v<0, 0>(uram_address(kUramK + offset, context));
        __tx_vec_lsu_u2v<1, 1>(uram_address(kUramState + offset, context));
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        if (column != 0) {
            __tx_vec_vv_fp32_add<0, 0, 2, 0>();
        }
    }
    // Queue 1 keeps the last eight state and key tiles.
    for (long column = kHeadDim / 16; column < kHeadDim / 8; ++column) {
        const long offset = column * kScalarStride;
        __tx_vec_lsu_u2v<1, 0>(uram_address(kUramK + offset, context));
        __tx_vec_lsu_u2v<1, 1>(uram_address(kUramState + offset, context));
        __tx_vec_vv_fp32_mul<0, 16, 17, 0>();
        __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    }
    __tx_vec_shuffle_xor<0, 0>(4);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<0, 0>(2);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<0, 0>(1);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_lsu_g2v_broadcast32<0, 0>(gate_bits);
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_lsu_u2v<0, 3>(uram_address(kUramV, context));
    __tx_vec_shuffle_compress<0, 0>(0x22);
    __tx_vec_vv_fp32_sub<0, 0, 2, 0>();
    __tx_vec_lsu_g2v_broadcast32<0, 0>(beta_bits);
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();

    __tx_vec_lsu_g2v_broadcast32<0, 0>(gate_bits);
    __tx_vec_vv_fp32_mul<0, 30, 0, 0>();
    __tx_vec_vv_fp32_mul<0, 2, 31, 0>();
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    // The first cached state/key pair is dead before gate and delta replace it.
    __tx_vec_shuffle_xor<1, 3>(0);
    __tx_vec_shuffle_xor<1, 4>(0);
    __tx_vec_lsu_v2u<0, 1>(uram_address(kUramState + 8 * kScalarStride, context));
    __tx_vec_lsu_u2v<0, 0>(uram_address(kUramQ + 8 * kScalarStride, context));
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();

    emit_decode_cached_update<9>(context);
    emit_decode_cached_update<10>(context);
    emit_decode_cached_update<11>(context);
    emit_decode_cached_update<12>(context);
    emit_decode_cached_update<13>(context);
    emit_decode_cached_update<14>(context);
    emit_decode_cached_update<15>(context);

    __tx_vec_lsu_u2v<0, 1>(uram_address(kUramState, context));
    __tx_vec_vv_fp32_mul<0, 0, 17, 0>();
    __tx_vec_lsu_u2v<0, 0>(uram_address(kUramK, context));
    __tx_vec_vv_fp32_mul<0, 16, 0, 0>();
    __tx_vec_vv_fp32_add<0, 0, 2, 0>();
    __tx_vec_lsu_v2u<0, 1>(uram_address(kUramState, context));
    __tx_vec_lsu_u2v<0, 0>(uram_address(kUramQ, context));
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_vv_fp32_add<0, 0, 7, 0>();

    __tx_vec_shuffle_xor<0, 0>(4);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<0, 0>(2);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_shuffle_xor<0, 0>(1);
    __tx_vec_vv_fp32_add<0, 0, 1, 0>();
    __tx_vec_lsu_g2v_broadcast32<0, 0>(scale_bits);
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_shuffle_compress<0, 0>(0x02);
    __tx_vec_lsu_g2s<0>(0xff);
    __tx_vec_lsu_v2u_mask<0, 3, 0>(uram_address(kUramOutputPacked, context));
    start_vec_block(0, 134, 143, 154, 154);
}

template <long Group> static inline void configure_lsu_scalar() {
    configure_lsu_rows<Group>(1, 64, 64, 64);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTREADSIZE>(sizeof(float) - 1);
}

template <long Group>
static inline void configure_lsu_recurrent_rows(long rows, long row_bytes, long input_stride, long output_stride, long read_bytes = 64) {
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM0>(row_bytes / 64 - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM1>(rows - 1);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM1STRIDE>(input_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM1STRIDE>(output_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTREADSIZE>(read_bytes - 1);
}

static inline const float * gdn_row(const float *  base,
                                    const uint64_t nb[4],
                                    uint32_t       head,
                                    uint32_t       token,
                                    uint32_t       sequence) {
    return reinterpret_cast<const float *>(reinterpret_cast<const char *>(base) + (uint64_t) head * nb[1] +
                                           (uint64_t) token * nb[2] + (uint64_t) sequence * nb[3]);
}

static inline void load_gdn_pair(uint64_t destination0, uint64_t destination1,
                                  const float * source0, const float * source1,
                                  uint64_t stride0, uint64_t stride1) {
    const uint64_t source_delta = (uint64_t) source1 - (uint64_t) source0;
    // DIM2 joins two tensors with equal row strides; hardware strides are 28 bits.
    if (stride0 == stride1 && source_delta < (uint64_t{1} << 28)) {
        __tx_lsu_tcsr_write<LSU_DIM2>(1);
        __tx_lsu_tcsr_write<LSU_INDIM2STRIDE>(source_delta);
        __tx_lsu_tcsr_write<LSU_OUTDIM2STRIDE>(destination1 - destination0);
        __tx_lsu_dma_d2u<0>(destination0, (uint64_t) source0);
    } else {
        __tx_lsu_tcsr_write<LSU_DIM2>(0);
        __tx_lsu_dma_d2u<0>(destination0, (uint64_t) source0);
        __tx_lsu_tcsr_write<LSU_INDIM1STRIDE>(stride1);
        __tx_lsu_dma_d2u<0>(destination1, (uint64_t) source1);
    }
}

constexpr long kChunkTokens = 64;
constexpr long kSolveBlockTokens = 16;
constexpr long kHeadStride = kHeadDim * sizeof(float) + 64;
constexpr long kChunkStride = kChunkTokens * sizeof(float) + 64;

constexpr long kInputQ = 0;
constexpr long kInputK = kInputQ + kChunkTokens * kHeadStride;
constexpr long kInputV = kInputK + kChunkTokens * kHeadStride;
constexpr long kInputG = kInputV + kChunkTokens * kHeadStride;
constexpr long kInputBeta = kInputG + kVecBytes;
constexpr long kInputBytes = kInputBeta + kVecBytes;

// U and the temporary W transpose share one triangular solve.
constexpr long kPreparedU = 0;
constexpr long kPreparedKT = kPreparedU + kHeadDim * kChunkStride;
constexpr long kPreparedW = kPreparedKT + kHeadDim * kChunkStride;
constexpr long kPreparedQ = kPreparedW + kChunkTokens * kHeadStride;
constexpr long kPreparedA = kPreparedQ + kChunkTokens * kHeadStride;
constexpr long kPreparedG = kPreparedA + kChunkTokens * kChunkStride;
constexpr long kPreparedDecay = kPreparedG + kVecBytes;
constexpr long kPreparedBytes = kPreparedDecay + kVecBytes;

constexpr long kChunkPrepared = 2 * kInputBytes;
constexpr long kChunkState = kChunkPrepared + 2 * kPreparedBytes;
constexpr long kChunkR = kChunkState + kHeadDim * kHeadStride;
constexpr long kChunkO = kChunkR + kHeadDim * kChunkStride;
constexpr long kChunkKK = kChunkO + kHeadDim * kChunkStride;
constexpr long kChunkKQ = kChunkKK + kChunkTokens * kChunkStride;
constexpr long kChunkGCum = kChunkKQ + kChunkTokens * kChunkStride;
constexpr long kChunkTailDecay = kChunkGCum + kVecBytes;
constexpr long kChunkLower = kChunkTailDecay + kVecBytes;
constexpr long kChunkDiag = kChunkLower + kChunkTokens * kScalarStride;
constexpr long kChunkOneHot = kChunkDiag + kChunkTokens * kScalarStride;
constexpr long kChunkEnd = kChunkOneHot + kChunkTokens * kScalarStride;
static_assert(kChunkEnd <= DAYAN_GATED_DELTA_NET_CHUNK_URAM_BYTES, "GDN pipeline exceeds URAM budget");

struct GdnPipeline {
    const DayanGatedDeltaNetConfig * config;
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
    uint64_t chunks;
    uint64_t generations;
    uint32_t task;
    uint32_t tasks;
};

struct GdnChunk {
    uint32_t head;
    uint32_t sequence;
    uint32_t token;
    long rows;
    long input;
    long prepared;
};

static inline GdnChunk gdn_chunk(const GdnPipeline & pipeline, uint64_t generation) {
    const auto * config = pipeline.config;
    const uint64_t work = pipeline.task + generation / pipeline.chunks * pipeline.tasks;
    const uint32_t token = (uint32_t) (generation % pipeline.chunks * kChunkTokens);
    return { (uint32_t) (work % config->heads), (uint32_t) (work / config->heads), token,
             config->tokens - token < kChunkTokens ? config->tokens - token : kChunkTokens,
             (long) (generation & 1) * kInputBytes,
             kChunkPrepared + (long) (generation & 1) * kPreparedBytes };
}

static inline void gdn_check(int status) {
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

static inline void configure_chunk_mat(long m, long n, long k, long a_stride, long b_stride, long c_stride) {
    __tx_mat_tcsr_write<MAT_M>(m - 1);
    __tx_mat_tcsr_write<MAT_N>(n - 1);
    __tx_mat_tcsr_write<MAT_K>(k - 1);
    __tx_mat_tcsr_write<MAT_ASTRIDE>(a_stride);
    __tx_mat_tcsr_write<MAT_BSTRIDE>(b_stride);
    __tx_mat_tcsr_write<MAT_CSTRIDE>(c_stride);
}

static inline void initialize_chunk_mat() {
    __tx_mat_tcsr_write<MAT_ASWIZZLEMBS>(0);
    __tx_mat_tcsr_write<MAT_BSWIZZLEMBS>(0);
    __tx_mat_tcsr_write<MAT_CSWIZZLEMBS>(0);
    __tx_mat_tcsr_write<MAT_PERSISTENTMODE>(0);
    __tx_mat_tcsr_write<MAT_DATATYPE>(MAT_DATATYPE_PAIR(BaseNPUInstBuilder::DT_MATIN_TF32, BaseNPUInstBuilder::DT_MATIN_TF32));
}

static inline void issue_chunk_prefix(const GdnChunk & chunk) {
    constexpr long instructions = 38;
    configure_vec_outer(1);
    configure_vec_iterator<kVecV0Base>(0, 0, 0, 0);
    begin_vec_block(instructions);
    __tx_vec_lsu_u2v<0, 0>(uram_address(chunk.input + kInputG));
    for (long shift = 1; shift < kChunkTokens; shift *= 2) {
        __tx_vec_lsu_g2s<0>((long) (~uint64_t{0} << shift));
        __tx_vec_shuffle_ror<0, 0>(kChunkTokens - shift);
        __tx_vec_vv_fp32_add<0, 0, 1, 0>();
        __tx_vec_vv_mux2<0, 2, 0, 0>();
    }
    __tx_vec_lsu_v2u<0, 0>(uram_address(kChunkGCum));
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0x3fb8aa3bU);
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    __tx_vec_v_fp32_sfu<0, 0, 1>();
    __tx_vec_lsu_v2u<0, 0>(uram_address(chunk.prepared + kPreparedG));
    __tx_vec_shuffle_broadcast<0, 0>(chunk.rows - 1);
    __tx_vec_lsu_v2u<0, 0>(uram_address(chunk.prepared + kPreparedDecay));
    __tx_vec_lsu_u2v<0, 0>(uram_address(kChunkGCum));
    __tx_vec_shuffle_broadcast<0, 0>(chunk.rows - 1);
    __tx_vec_vv_fp32_sub<0, 0, 1, 0>();
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    __tx_vec_v_fp32_sfu<0, 0, 1>();
    __tx_vec_lsu_v2u<0, 0>(uram_address(kChunkTailDecay));
    start_vec_block(instructions, instructions, instructions, instructions, instructions);
}

static inline void issue_chunk_coefficients(const GdnChunk & chunk, uint32_t scale_bits) {
    constexpr long instructions = 25;
    configure_vec_outer(chunk.rows);
    configure_vec_iterator<kVecS0Base>(0, 0, 1, 0);
    configure_vec_iterator<kVecV0Base>(0, 0, kChunkStride, 0);
    configure_vec_iterator<kVecV1Base>(0, 0, 0, 0);
    configure_vec_iterator<kVecV3Base>(0, 0, kScalarStride, 0);
    begin_vec_block(instructions);
    __tx_vec_lsu_u2v<1, 1>(uram_address(kChunkGCum));
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0);
    __tx_vec_s_iter_gets<0, 0, 0, 0>();
    __tx_vec_shuffle_broadcast_dyn<0, 17, 0>();
    __tx_vec_vv_fp32_sub<0, 17, 0, 0>();
    // Mask unused entries before exp to avoid overflow.
    __tx_vec_lsu_u2s<0, 3>(uram_address(kChunkDiag));
    __tx_vec_vv_mux2<0, 16, 0, 0>();
    __tx_vec_lsu_g2v_broadcast32<0, 0>(0x3fb8aa3bU);
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_v_fp32_sfu<0, 0, 1>();
    __tx_vec_shuffle_xor<1, 0>(0);
    __tx_vec_lsu_u2s<0, 3>(uram_address(kChunkLower));
    __tx_vec_lsu_u2v<0, 0>(uram_address(kChunkKK));
    __tx_vec_lsu_u2v<0, 1>(uram_address(chunk.input + kInputBeta));
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    __tx_vec_vv_mux2<0, 17, 0, 0>();
    __tx_vec_lsu_v2u<0, 0>(uram_address(kChunkKK));
    __tx_vec_lsu_u2s<0, 3>(uram_address(kChunkDiag));
    __tx_vec_lsu_u2v<0, 0>(uram_address(kChunkKQ));
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    __tx_vec_lsu_g2v_broadcast32<0, 0>(scale_bits);
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_vv_mux2<0, 17, 0, 0>();
    __tx_vec_lsu_v2u<0, 0>(uram_address(kChunkKQ));
    start_vec_block(instructions, instructions, instructions, instructions, instructions);
}

static inline void issue_chunk_rhs(const GdnChunk & chunk) {
    configure_vec_outer(kHeadDim);
    configure_vec_iterator<kVecV0Base>(0, 0, kChunkStride, 0);
    configure_vec_iterator<kVecV1Base>(0, 0, 0, 0);
    for (long operand = 0; operand < 2; ++operand) {
        const long instructions = operand == 0 ? 4 : 6;
        const uint64_t address = uram_address(chunk.prepared + operand * kHeadDim * kChunkStride);
        begin_vec_block(instructions);
        __tx_vec_lsu_u2v<1, 1>(uram_address(chunk.input + kInputBeta));
        if (operand != 0) {
            __tx_vec_lsu_u2v<1, 1>(uram_address(chunk.prepared + kPreparedG));
            __tx_vec_vv_fp32_mul<1, 16, 17, 0>();
        }
        __tx_vec_lsu_u2v<0, 0>(address);
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        __tx_vec_lsu_v2u<0, 0>(address);
        start_vec_block(instructions, instructions, instructions, instructions, instructions);
        dayan_wait_vec();
    }
}

static inline void issue_chunk_identity(long output) {
    constexpr long instructions = 5;
    configure_vec_outer(kChunkTokens);
    configure_vec_iterator<kVecV0Base>(0, 0, 0, 0);
    configure_vec_iterator<kVecV1Base>(0, 0, 0, 0);
    configure_vec_iterator<kVecV2Base>(0, 0, kScalarStride, 0);
    configure_vec_iterator<kVecV3Base>(0, 0, kChunkStride, 0);
    begin_vec_block(instructions);
    __tx_vec_lsu_u2s<0, 2>(uram_address(kChunkOneHot));
    __tx_vec_lsu_g2v_broadcast32<0, 0>(0x3f800000U);
    __tx_vec_lsu_g2v_broadcast32<1, 0>(0);
    __tx_vec_vv_mux2<0, 16, 0, 0>();
    __tx_vec_lsu_v2u<0, 3>(uram_address(output));
    start_vec_block(instructions, instructions, instructions, instructions, instructions);
}

// The chunk solve computes RHS * (I + N)^-1, where N (kChunkKK after the coefficient step) is
// nonzero only right of the diagonal.  The 64 columns are taken in four blocks of
// kSolveBlockTokens.  VEC does the forward substitution inside each block only; MAT carries
// the result from block to block (solve_chunk_mat).
//
// Row r of block j starts as the identity row e_r and takes the elimination steps of its own
// block, x -= x[step] * N[step].  Afterwards its own block's columns hold row r of
// D_j = (I + N_jj)^-1, the columns of every later block l hold row r of -(D_j * N_jl), and
// the columns of earlier blocks stay zero.  Call the result S.
//
// The VEC loop is rectangular, so the rows of a block are taken in groups of
// kInverseGroupRows and each group starts at its first row's step (earlier steps multiply by
// a zero x[step] and change nothing).  A full chunk takes 768 inner iterations.  The last row
// of a block has no step for its own block but still feeds the later blocks, so full blocks
// run every step; the chunk's last block has no later block and stops one step earlier.
// Rows from rows - 1 up stay identity rows, and steps at or above rows are never run: N rows
// there are left over from an earlier chunk.
constexpr long kInverseGroupRows = 8;
// All full blocks in one VEC launch, with the block as the Dim3 context.  Set to false to
// launch once per block (no Dim3 stride on the scalar iterator).
constexpr bool kInverseBatchBlocks = true;

static inline void issue_block_inverse(long output, long first_block, long blocks, long group, long rows, long steps) {
    const long first = first_block * kSolveBlockTokens + group;
    __tx_vec_tcsr_write<kVecDim0>(steps - 1);
    __tx_vec_tcsr_write<kVecDim2>(rows - 1);
    __tx_vec_tcsr_write<kVecDim3>(blocks - 1);
    __tx_vec_tcsr_write<kVecS0Base>(first);
    begin_vec_block(7);
    __tx_vec_lsu_u2v<1, 1>(uram_address(output + first * kChunkStride));
    __tx_vec_s_iter_gets<0, 0, 0, 0>();
    __tx_vec_shuffle_broadcast_dyn<0, 16, 0>();
    __tx_vec_lsu_u2v<0, 0>(uram_address(kChunkKK + first * kChunkStride));
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_vv_fp32_sub<1, 16, 0, 0>();
    __tx_vec_lsu_v2u<16, 1>(uram_address(output + first * kChunkStride));
    start_vec_block(1, 1, 6, 6, 7);
}

static inline void issue_chunk_inverse(const GdnChunk & chunk, long output) {
    if (chunk.rows <= 1) {
        return;
    }
    configure_vec_outer(kInverseGroupRows);
    configure_vec_iterator<kVecS0Base>(1, 0, 0, kSolveBlockTokens);
    configure_vec_iterator<kVecV0Base>(kChunkStride, 0, 0, kSolveBlockTokens * kChunkStride);
    configure_vec_iterator<kVecV1Base>(0, 0, kChunkStride, kSolveBlockTokens * kChunkStride);
    const long full = chunk.rows / kSolveBlockTokens;
    const long tail = chunk.rows % kSolveBlockTokens;
    bool issued = false;
    const auto launch = [&](long first_block, long blocks, long group, long rows, long steps) {
        if (issued) {
            // The next launch reprograms the loop bounds; let the Hart go meanwhile.
            dayan_wait_vec();
        }
        issue_block_inverse(output, first_block, blocks, group, rows, steps);
        issued = true;
    };
    for (long group = 0; group < kSolveBlockTokens; group += kInverseGroupRows) {
        // A chunk of full blocks only ends in a full block; its last step changes no column
        // that is read, and running it keeps the launch uniform.
        if constexpr (kInverseBatchBlocks) {
            if (full != 0) {
                launch(0, full, group, kInverseGroupRows, kSolveBlockTokens - group);
            }
        } else {
            for (long block = 0; block < full; ++block) {
                launch(block, 1, group, kInverseGroupRows, kSolveBlockTokens - group);
            }
        }
        const long steps = tail - 1 - group;
        if (steps > 0) {
            launch(full, 1, group, steps < kInverseGroupRows ? steps : kInverseGroupRows, steps);
        }
    }
}

static inline void solve_chunk_mat(const GdnChunk & chunk, long & checksum) {
    const long inverse = chunk.prepared + kPreparedW;
    const long rhs = chunk.prepared + kPreparedU;

    // Build S with 64 VEC rows, then apply it to the 256 RHS rows with MAT.
    issue_chunk_identity(inverse);
    dayan_wait_vec();
    issue_chunk_inverse(chunk, inverse);
    dayan_wait_vec();
    set_lsu_matrix<0, true, 2>(checksum, kChunkTokens, kChunkTokens * sizeof(float), kChunkStride, kChunkStride);
    __tx_lsu_dma_u2u<0>(uram_address(kChunkKQ), uram_address(inverse));
    dayan_wait_lsu();

    const long blocks = (chunk.rows + kSolveBlockTokens - 1) / kSolveBlockTokens;
    // With Y_l = (RHS_l - sum_{j<l} Y_j * N_jl) * D_l and R_l the bracket, Y_j * N_jl equals
    // -R_j * S_jl.  First R_l = RHS_l + sum_{j<l} R_j * S_jl, in ascending order: block l
    // reads the columns the earlier blocks have just written, so each product is waited for.
    for (long block = 1; block < blocks; ++block) {
        const long column = block * kSolveBlockTokens;
        const long columns = chunk.rows - column < kSolveBlockTokens ? chunk.rows - column : kSolveBlockTokens;
        configure_chunk_mat(2 * kHeadDim, columns, column, kChunkStride, kChunkStride, kChunkStride);
        __tx_mat_mma<0>(uram_address(rhs + column * sizeof(float)), uram_address(rhs),
                        uram_address(kChunkKQ + column * kChunkStride));
        dayan_wait_mat();
    }
    // Then Y_l = R_l * S_ll in place, each block on its own columns.
    for (long block = 0; block < blocks; ++block) {
        const long column = block * kSolveBlockTokens;
        const long columns = chunk.rows - column < kSolveBlockTokens ? chunk.rows - column : kSolveBlockTokens;
        configure_chunk_mat(2 * kHeadDim, columns, columns, kChunkStride, kChunkStride, kChunkStride);
        __tx_mat_mm<0>(uram_address(rhs + column * sizeof(float)), uram_address(rhs + column * sizeof(float)),
                       uram_address(kChunkKQ + column * kChunkStride + column * sizeof(float)));
    }
}

// Zero URAM rows of kVecBytes with the same two-instruction VEC block load_chunks uses, in
// blocks of at most the row count load_chunks already issues.
static inline void clear_uram_rows(long offset, long rows) {
    constexpr long kRowsPerBlock = kInputBytes / kVecBytes;
    for (long row = 0; row < rows; row += kRowsPerBlock) {
        const long count = rows - row < kRowsPerBlock ? rows - row : kRowsPerBlock;
        configure_vec_outer(count);
        configure_vec_iterator<kVecV0Base>(0, 0, kVecBytes, 0);
        begin_vec_block(2);
        __tx_vec_lsu_g2v_broadcast32<0, 0>(0);
        __tx_vec_lsu_v2u<0, 0>(uram_address(offset + row * kVecBytes));
        start_vec_block(2, 2, 2, 2, 2);
        dayan_wait_vec();
    }
}

// The single-buffered chunk workspace (state, R, O, KK, KQ, prefix sums) is written by MAT only
// for the chunk's rows and columns, but the VEC steps work on all 64 lanes.  Clear it once per
// launch so a task's first chunk, when it has fewer than kChunkTokens rows, never computes with
// URAM left by an earlier kernel (which made the attention output depend on the previous
// workload, and could be Inf/NaN).
static_assert(kChunkState % kVecBytes == 0 && (kChunkLower - kChunkState) % kVecBytes == 0 &&
              kChunkKQ % kVecBytes == 0 && (kChunkTokens * kChunkStride) % kVecBytes == 0,
              "GDN chunk workspace is not VEC-row aligned");
static inline void clear_chunk_workspace() {
    clear_uram_rows(kChunkState, (kChunkLower - kChunkState) / kVecBytes);
}

static inline void issue_chunk_residual(long prepared, uint32_t scale_bits) {
    constexpr long instructions = 10;
    configure_vec_outer(kHeadDim);
    configure_vec_iterator<kVecV0Base>(0, 0, kChunkStride, 0);
    configure_vec_iterator<kVecV1Base>(0, 0, 0, 0);
    begin_vec_block(instructions);
    __tx_vec_lsu_u2v<1, 1>(uram_address(prepared + kPreparedG));
    __tx_vec_lsu_u2v<0, 0>(uram_address(kChunkR));
    __tx_vec_lsu_u2v<0, 0>(uram_address(prepared + kPreparedU));
    __tx_vec_vv_fp32_sub<0, 0, 1, 0>();
    __tx_vec_lsu_v2u<0, 0>(uram_address(kChunkR));
    __tx_vec_lsu_u2v<0, 0>(uram_address(kChunkO));
    __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
    __tx_vec_lsu_g2v_broadcast32<0, 0>(scale_bits);
    __tx_vec_vv_fp32_mul<0, 0, 1, 0>();
    __tx_vec_lsu_v2u<0, 0>(uram_address(kChunkO));
    start_vec_block(instructions, instructions, instructions, instructions, instructions);
}

static void load_chunks(void * opaque) {
    const auto & pipeline = *static_cast<const GdnPipeline *>(opaque);
    const auto * config = pipeline.config;
    for (uint64_t generation = 0; generation < pipeline.generations; ++generation) {
        const GdnChunk chunk = gdn_chunk(pipeline, generation);
        const auto resource = DAYAN_LOCAL_RESOURCE(generation & 1);
        gdn_check(dayan_resource_wait_free(resource));
        if (chunk.rows != kChunkTokens) {
            configure_vec_outer(kInputBytes / kVecBytes);
            configure_vec_iterator<kVecV0Base>(0, 0, kVecBytes, 0);
            begin_vec_block(2);
            __tx_vec_lsu_g2v_broadcast32<0, 0>(0);
            __tx_vec_lsu_v2u<0, 0>(uram_address(chunk.input));
            start_vec_block(2, 2, 2, 2, 2);
            dayan_wait_vec();
        }

        const uint32_t q_sequence = chunk.sequence / (config->sequences / config->q_sequences);
        const uint32_t k_sequence = chunk.sequence / (config->sequences / config->k_sequences);
        configure_lsu_rows<0>(chunk.rows, kHeadDim * sizeof(float), config->q_nb[2], kHeadStride);
        load_gdn_pair(uram_address(chunk.input + kInputQ), uram_address(chunk.input + kInputK),
                       gdn_row(pipeline.q, config->q_nb, chunk.head % config->q_heads, chunk.token, q_sequence),
                       gdn_row(pipeline.k, config->k_nb, chunk.head % config->k_heads, chunk.token, k_sequence),
                       config->q_nb[2], config->k_nb[2]);
        configure_lsu_rows<0>(chunk.rows, kHeadDim * sizeof(float), config->v_nb[2], kHeadStride);
        __tx_lsu_dma_d2u<0>(uram_address(chunk.input + kInputV),
                            (uint64_t) gdn_row(pipeline.v, config->v_nb, chunk.head, chunk.token, chunk.sequence));
        configure_lsu_rows<0>(chunk.rows, 64, config->g_nb[2], sizeof(float));
        __tx_lsu_tcsr_write<LSU_REQUESTREADSIZE>(sizeof(float) - 1);
        __tx_lsu_tcsr_write<LSU_REQUESTWRITESIZE>(sizeof(float) - 1);
        load_gdn_pair(uram_address(chunk.input + kInputG), uram_address(chunk.input + kInputBeta),
                       gdn_row(pipeline.g, config->g_nb, chunk.head, chunk.token, chunk.sequence),
                       gdn_row(pipeline.beta, config->beta_nb, chunk.head, chunk.token, chunk.sequence),
                       config->g_nb[2], config->beta_nb[2]);
        gdn_check(dayan_resource_produce_lsu(resource, 1, 0));
    }
    dayan_wait_lsu();
}

static void prepare_chunks(void * opaque) {
    const auto & pipeline = *static_cast<const GdnPipeline *>(opaque);
    uint64_t phases = 0;
    long checksum = 0;
    long previous_rows = 0;
    initialize_chunk_mat();
    for (uint64_t generation = 0; generation < pipeline.generations; ++generation) {
        const GdnChunk chunk = gdn_chunk(pipeline, generation);
        const auto input = DAYAN_RESOURCE_MASK(DAYAN_LOCAL_RESOURCE(generation & 1));
        const auto prepared = DAYAN_LOCAL_RESOURCE(2 + (generation & 1));
        gdn_check(dayan_resource_wait(DAYAN_RESOURCE_MASK(prepared), input, phases, 0));
        // KQ beyond this chunk's rows x rows still holds the previous chunk's S (solve_chunk_mat
        // copies it there; like the inverse it is zero left of the diagonal and identity from
        // that chunk's last row on), and the O += R * A product reads A rows up to the
        // next multiple of 16 when rows is not one.  Rows at or above the previous chunk's row
        // count are untouched identity rows, zero in the lanes read, so only a chunk with fewer
        // rows than the previous one (e.g. 1-15 tokens after a full chunk) needs KQ cleared; the
        // launch-time clear covers the first chunk.  Without this such a chunk had wrong
        // attention output (state stayed correct).  The clear costs a VEC wait, so skip it
        // whenever it is not needed.
        if (chunk.rows % 16 != 0 && chunk.rows < previous_rows) {
            clear_uram_rows(kChunkKQ, kChunkTokens * kChunkStride / kVecBytes);
        }
        previous_rows = chunk.rows;

        configure_chunk_mat(chunk.rows, chunk.rows, kHeadDim, kHeadStride, kHeadStride, kChunkStride);
        __tx_mat_mm<0>(uram_address(kChunkKK), uram_address(chunk.input + kInputK), uram_address(chunk.input + kInputK));
        __tx_mat_mm<0>(uram_address(kChunkKQ), uram_address(chunk.input + kInputK), uram_address(chunk.input + kInputQ));
        set_lsu_matrix<0, true, 2>(checksum, kChunkTokens, kHeadDim * sizeof(float), kHeadStride, kChunkStride);
        __tx_lsu_dma_u2u<0>(uram_address(chunk.prepared + kPreparedU), uram_address(chunk.input + kInputV));
        __tx_lsu_dma_u2u<0>(uram_address(chunk.prepared + kPreparedKT), uram_address(chunk.input + kInputK));
        configure_lsu_rows<0>(chunk.rows, kHeadDim * sizeof(float), kHeadStride, kHeadStride);
        __tx_lsu_dma_u2u<0>(uram_address(chunk.prepared + kPreparedQ), uram_address(chunk.input + kInputQ));
        issue_chunk_prefix(chunk);
        dayan_wait_mat();
        dayan_wait_lsu();
        dayan_wait_vec();

        issue_chunk_coefficients(chunk, pipeline.config->scale_bits);
        dayan_wait_vec();
        set_lsu_matrix<0, true, 2>(checksum, kChunkTokens, kChunkTokens * sizeof(float), kChunkStride, kChunkStride);
        __tx_lsu_dma_u2u<0>(uram_address(chunk.prepared + kPreparedA), uram_address(kChunkKQ));
        issue_chunk_rhs(chunk);
        dayan_wait_lsu();
        solve_chunk_mat(chunk, checksum);
        dayan_wait_mat();

        set_lsu_matrix<0, true, 2>(checksum, kHeadDim, kChunkTokens * sizeof(float), kChunkStride, kHeadStride);
        __tx_lsu_dma_u2u<0>(uram_address(chunk.prepared + kPreparedW), uram_address(chunk.prepared + kPreparedKT));
        set_lsu_matrix<0, true, 2>(checksum, kChunkTokens, kHeadDim * sizeof(float), kHeadStride, kChunkStride);
        __tx_lsu_dma_u2u<0>(uram_address(chunk.prepared + kPreparedKT), uram_address(chunk.input + kInputK));
        gdn_check(dayan_resource_consume_lsu(input));
        phases ^= input;
        dayan_wait_lsu();

        configure_vec_outer(kHeadDim);
        configure_vec_iterator<kVecV0Base>(0, 0, kChunkStride, 0);
        configure_vec_iterator<kVecV1Base>(0, 0, 0, 0);
        begin_vec_block(4);
        __tx_vec_lsu_u2v<1, 1>(uram_address(kChunkTailDecay));
        __tx_vec_lsu_u2v<0, 0>(uram_address(chunk.prepared + kPreparedKT));
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        __tx_vec_lsu_v2u<0, 0>(uram_address(chunk.prepared + kPreparedKT));
        start_vec_block(4, 4, 4, 4, 4);
        gdn_check(dayan_resource_produce_vec(prepared, 1, 0));
    }
    dayan_wait_vec();
}

static long run_chunked(const DayanGatedDeltaNetConfig * config, const float * q, const float * k,
                        const float * v, const float * g, const float * beta, const float * state, float * output) {
    DAYAN_PARAMS_IF(dayan_uram_size() < DAYAN_GATED_DELTA_NET_CHUNK_URAM_BYTES) {
        return -22;
    }
    const uint32_t task = dayan_task_id(DAYAN_TASK_X);
    const uint32_t tasks = dayan_task_dim(DAYAN_TASK_X);
    const uint64_t work_items = (uint64_t) config->heads * config->sequences;
    const uint64_t chunks = ((uint64_t) config->tokens + kChunkTokens - 1) / kChunkTokens;
    GdnPipeline pipeline = { config, q, k, v, g, beta, chunks,
                             task < work_items ? (work_items - task + tasks - 1) / tasks * chunks : 0, task, tasks };
    for (long j = 0; j < kChunkTokens; ++j) {
        *uram_pointer<uint64_t>(kChunkLower + j * kScalarStride) = j == 63 ? 0 : ~uint64_t{0} << (j + 1);
        *uram_pointer<uint64_t>(kChunkDiag + j * kScalarStride) = ~uint64_t{0} << j;
        *uram_pointer<uint64_t>(kChunkOneHot + j * kScalarStride) = uint64_t{1} << j;
    }
    clear_chunk_workspace();

    dayan_thread_resources_t resources = {};
    resources.lsu_tcsr_count = 1;
    resources.vec_tcsr_count = 1;
    resources.local_resource_count = 4;
    gdn_check(dayan_create_thread("gdn-load", load_chunks, &pipeline, &resources));
    resources.mat_tcsr_count = 1;
    gdn_check(dayan_create_thread("gdn-prepare", prepare_chunks, &pipeline, &resources));
    initialize_chunk_mat();

    uint64_t phases = 0;
    long checksum = 0;
    const uint64_t attn_count = (uint64_t) config->sequences * config->tokens * config->heads * kHeadDim;
    for (uint64_t generation = 0; generation < pipeline.generations; ++generation) {
        const GdnChunk chunk = gdn_chunk(pipeline, generation);
        const auto input = DAYAN_RESOURCE_MASK(DAYAN_LOCAL_RESOURCE(2 + (generation & 1)));
        const uint64_t state_index = ((uint64_t) chunk.sequence * config->heads + chunk.head) * kHeadDim * kHeadDim;
        if (chunk.token == 0) {
            configure_lsu_rows<0>(kHeadDim, kHeadDim * sizeof(float), kHeadDim * sizeof(float), kHeadStride);
            __tx_lsu_dma_d2u<0>(uram_address(kChunkState), (uint64_t) (state + state_index));
            dayan_wait_lsu();
        }
        gdn_check(dayan_resource_wait(0, input, phases, 0));

        configure_chunk_mat(kHeadDim, chunk.rows, kHeadDim, kHeadStride, kHeadStride, kChunkStride);
        __tx_mat_mm<0>(uram_address(kChunkR), uram_address(kChunkState), uram_address(chunk.prepared + kPreparedW));
        __tx_mat_mm<0>(uram_address(kChunkO), uram_address(kChunkState), uram_address(chunk.prepared + kPreparedQ));
        dayan_wait_mat();
        issue_chunk_residual(chunk.prepared, config->scale_bits);
        dayan_wait_vec();
        configure_chunk_mat(kHeadDim, chunk.rows, chunk.rows, kChunkStride, kChunkStride, kChunkStride);
        __tx_mat_mma<0>(uram_address(kChunkO), uram_address(kChunkR), uram_address(chunk.prepared + kPreparedA));

        configure_vec_outer(kRowGroups, kHeadDim);
        configure_vec_iterator<kVecV0Base>(0, 0, kVecBytes, kHeadStride);
        configure_vec_iterator<kVecV1Base>(0, 0, 0, 0);
        begin_vec_block(4);
        __tx_vec_lsu_u2v<0, 0>(uram_address(kChunkState));
        __tx_vec_lsu_u2v_broadcast32<1, 1>(uram_address(chunk.prepared + kPreparedDecay));
        __tx_vec_vv_fp32_mul<0, 0, 16, 0>();
        __tx_vec_lsu_v2u<0, 0>(uram_address(kChunkState));
        start_vec_block(4, 4, 4, 4, 4);
        dayan_wait_mat();
        dayan_wait_vec();

        configure_chunk_mat(kHeadDim, kHeadDim, chunk.rows, kChunkStride, kChunkStride, kHeadStride);
        __tx_mat_mma<0>(uram_address(kChunkState), uram_address(kChunkR), uram_address(chunk.prepared + kPreparedKT));
        // Q is no longer read; reuse its slot for the transposed output.
        set_lsu_matrix<0, true, 2>(checksum, kHeadDim, kChunkTokens * sizeof(float), kChunkStride, kHeadStride);
        __tx_lsu_dma_u2u<0>(uram_address(chunk.prepared + kPreparedQ), uram_address(kChunkO));
        dayan_wait_lsu();
        const uint64_t value_index = (((uint64_t) chunk.sequence * config->tokens + chunk.token) * config->heads + chunk.head) * kHeadDim;
        configure_lsu_rows<0>(chunk.rows, kHeadDim * sizeof(float), kHeadStride, (uint64_t) config->heads * kHeadDim * sizeof(float));
        __tx_lsu_dma_u2d<0>((uint64_t) (output + value_index), uram_address(chunk.prepared + kPreparedQ));
        dayan_wait_mat();
        if (chunk.token + chunk.rows == config->tokens) {
            configure_lsu_rows<0>(kHeadDim, kHeadDim * sizeof(float), kHeadStride, kHeadDim * sizeof(float));
            __tx_lsu_dma_u2d<0>((uint64_t) (output + attn_count + state_index), uram_address(kChunkState));
        }
        gdn_check(dayan_resource_consume_lsu(input));
        phases ^= input;
    }
    dayan_wait_lsu();
    return dayan_thread_join_all();
}


template <long LsuGroup>
static inline long run_gated_delta_net_task(const DayanGatedDeltaNetConfig * config,
                                            const float *                    q,
                                            const float *                    k,
                                            const float *                    v,
                                            const float *                    g,
                                            const float *                    beta,
                                            const float *                    state,
                                            float *                          output, const NativeContext & context = {}) {
    DAYAN_PARAMS_IF(config == nullptr || q == nullptr || k == nullptr || v == nullptr || g == nullptr ||
                    beta == nullptr || state == nullptr || output == nullptr || config->head_dim != kHeadDim ||
                    config->heads == 0 || config->tokens == 0 || config->sequences == 0 || config->snapshots == 0 ||
                    (config->gate_width != 1 && config->gate_width != kHeadDim) || config->q_heads == 0 ||
                    config->k_heads == 0 || config->heads % config->q_heads != 0 ||
                    config->heads % config->k_heads != 0 || config->q_sequences == 0 || config->k_sequences == 0 ||
                    config->sequences % config->q_sequences != 0 || config->sequences % config->k_sequences != 0 ||
                    !ggml_dayan_matmul_detail::dayan_native_task_mode_valid() || dayan_task_dim(DAYAN_TASK_X) == 0U ||
                    dayan_task_id(DAYAN_TASK_X) >= dayan_task_dim(DAYAN_TASK_X) ||
                    dayan_task_dim(DAYAN_TASK_Y) != 1U || dayan_task_dim(DAYAN_TASK_Z) != 1U ||
                    dayan_uram_base() == nullptr ||
                    dayan_uram_size() < DAYAN_GATED_DELTA_NET_TASK_URAM_BYTES) {
        return -22;
    }

    if (config->gate_width == 1 && config->snapshots == 1 && config->tokens >= 16) {
        return run_chunked(config, q, k, v, g, beta, state, output);
    }

    if (ggml_dayan_matmul_detail::native_dispatch(context,
            {(uint64_t) config->sequences * config->heads * config->tokens * kHeadDim * kHeadDim,
             (uint64_t) config->sequences * config->heads, 128U * 1024U, 1, 0, 1}, [&](const NativeContext & worker) {
                const long status = run_gated_delta_net_task<LsuGroup>(config, q, k, v, g, beta, state, output, worker);
                if (status < 0) { dayan_thread_exit(status); }
            })) { return 0; }

    const uint64_t vector_count     = (uint64_t) config->sequences * config->tokens * config->heads;
    const uint64_t state_count      = (uint64_t) config->sequences * config->heads * kHeadDim * kHeadDim;
    const uint64_t attn_count       = vector_count * kHeadDim;
    const uint64_t state_slot_count = state_count;

    *uram_pointer<float>(kUramLog2E, context) = 1.4426950408889634f;
    // All recurrent paths keep iterator bases at zero.
    configure_vec_iterator<kVecV0Base>(0, 0, 0, 0);
    configure_vec_iterator<kVecV1Base>(0, 0, 0, 0);
    configure_vec_iterator<kVecV2Base>(0, 0, 0, 0);
    configure_vec_iterator<kVecV3Base>(0, 0, 0, 0);

    if (config->tokens != 1 || config->gate_width != 1) {
        for (long group = 0; group < kRowGroups; ++group) {
            for (long lane = 0; lane < kRowsPerGroup; ++lane) {
                *uram_pointer<uint64_t>(kUramMaskTable + group * kMaskGroupBytes + lane * kScalarStride, context) =
                    uint64_t{ 1 } << lane;
            }
        }
    }

    configure_lsu_rows<LsuGroup>(1, kHeadDim * sizeof(float), kHeadDim * sizeof(float), kHeadDim * sizeof(float));

    const uint32_t task       = context.task;
    const uint32_t tasks      = context.tasks;
    const uint64_t work_items = (uint64_t) config->sequences * config->heads;
    for (uint64_t work = task; work < work_items; work += tasks) {
        const uint32_t sequence    = (uint32_t) (work / config->heads);
        const uint32_t head        = (uint32_t) (work % config->heads);
        const uint64_t state_index = ((uint64_t) sequence * config->heads + head) * kHeadDim * kHeadDim;
        configure_lsu_recurrent_rows<LsuGroup>(kHeadDim, kHeadDim * sizeof(float), kHeadDim * sizeof(float), kStateStride);
        __tx_lsu_dma_d2u<LsuGroup>(uram_address(kUramState, context), reinterpret_cast<uint64_t>(state + state_index));

        for (uint32_t token = 0; token < config->tokens; ++token) {
            const uint64_t vector_index = ((uint64_t) sequence * config->tokens + token) * config->heads + head;
            const uint64_t value_index  = vector_index * kHeadDim;
            const uint32_t q_sequence   = sequence / (config->sequences / config->q_sequences);
            const uint32_t k_sequence   = sequence / (config->sequences / config->k_sequences);
            const float *  q_row        = gdn_row(q, config->q_nb, head % config->q_heads, token, q_sequence);
            const float *  k_row        = gdn_row(k, config->k_nb, head % config->k_heads, token, k_sequence);
            const float *  v_row        = gdn_row(v, config->v_nb, head, token, sequence);
            const float *  g_row        = gdn_row(g, config->g_nb, head, token, sequence);
            const float *  beta_row     = gdn_row(beta, config->beta_nb, head, token, sequence);
            configure_lsu_recurrent_rows<LsuGroup>(1, kHeadDim * sizeof(float), kHeadDim * sizeof(float),
                                         kHeadDim * sizeof(float));
            __tx_lsu_dma_d2u<LsuGroup>(uram_address(kUramQ, context), reinterpret_cast<uint64_t>(q_row));
            __tx_lsu_dma_d2u<LsuGroup>(uram_address(kUramK, context), reinterpret_cast<uint64_t>(k_row));
            __tx_lsu_dma_d2u<LsuGroup>(uram_address(kUramV, context), reinterpret_cast<uint64_t>(v_row));
            if (config->gate_width == kHeadDim) {
                __tx_lsu_dma_d2u<LsuGroup>(uram_address(kUramG, context), reinterpret_cast<uint64_t>(g_row));
            }
            configure_lsu_recurrent_rows<LsuGroup>(1, 64, 64, 64, sizeof(float));
            if (config->gate_width == 1) {
                __tx_lsu_dma_d2u<LsuGroup>(uram_address(kUramG, context), reinterpret_cast<uint64_t>(g_row));
            }
            __tx_lsu_dma_d2u<LsuGroup>(uram_address(kUramBeta, context), reinterpret_cast<uint64_t>(beta_row));
            dayan_wait_lsu();

            float * attn_output = output + value_index;
            if (config->gate_width == 1) {
                issue_scalar_gate(uram_address(kUramG, context), context);
                if (config->tokens == 1) {
                    issue_decode(config->scale_bits, context);
                } else {
                    issue_gated_key<0>(context);
                    configure_vec_recurrence();
                    issue_recurrence<0>(config->scale_bits, context);
                }
            } else {
                issue_vector_gate(uram_address(kUramG, context), context);
                issue_gated_key<kVecBytes>(context);
                configure_vec_recurrence();
                issue_recurrence<kVecBytes>(config->scale_bits, context);
            }
            dayan_wait_vec();
            configure_lsu_recurrent_rows<LsuGroup>(1, kHeadDim * sizeof(float), kHeadDim * sizeof(float), kHeadDim * sizeof(float));
            __tx_lsu_dma_u2d<LsuGroup>(reinterpret_cast<uint64_t>(attn_output), uram_address(kUramOutputPacked, context));

            const int64_t target_slot = (int64_t) config->tokens - 1 - token;
            if (target_slot >= 0 && target_slot < config->snapshots) {
                const uint64_t output_state_index =
                    attn_count + (uint64_t) target_slot * state_slot_count + state_index;
                configure_lsu_recurrent_rows<LsuGroup>(kHeadDim, kHeadDim * sizeof(float), kStateStride,
                                             kHeadDim * sizeof(float));
                __tx_lsu_dma_u2d<LsuGroup>(reinterpret_cast<uint64_t>(output + output_state_index),
                                           uram_address(kUramState, context));
            }
            dayan_wait_lsu();
        }
    }

    return 0;
}

static inline long run_gated_delta_net(const DayanGatedDeltaNetConfig * config,
                                       const float *                    q,
                                       const float *                    k,
                                       const float *                    v,
                                       const float *                    g,
                                       const float *                    beta,
                                       const float *                    state,
                                       float *                          output) {
    return run_gated_delta_net_task<0>(config, q, k, v, g, beta, state, output);
}

}  // namespace ggml_dayan_gdn_detail
