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

#include "ggml-dayan-elementwise.h"

#if defined(__DAYAN_DEVICE__)

namespace ggml_dayan_matmul_detail {

static inline uint32_t memory_type_bytes(uint32_t type) {
    if (type == kDayanDataTypeF32 || type == kDayanDataTypeI32) {
        return sizeof(uint32_t);
    }
    return type == kDayanDataTypeI64 ? sizeof(uint64_t) : sizeof(uint16_t);
}

enum : uint64_t {
    kMemoryLsuMaxDimension = 1ULL << 24,
    kMemoryLsuMaxStride    = (1ULL << 28) - 1U,
    kMemoryMaxCopyDimensions = 8,
};

struct MemoryCopyDimension {
    uint64_t count;
    uint64_t input_stride;
    uint64_t output_stride;
};

template <long Group>
static inline void configure_memory_lsu_3d(uint32_t dim0,
                                           uint64_t input_dim0_stride,
                                           uint64_t output_dim0_stride,
                                           uint32_t dim1,
                                           uint64_t input_dim1_stride,
                                           uint64_t output_dim1_stride,
                                           uint32_t dim2,
                                           uint64_t input_dim2_stride,
                                           uint64_t output_dim2_stride,
                                           uint32_t read_bytes,
                                           uint32_t write_bytes) {
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCK>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM0>(dim0 - 1U);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM1>(dim1 - 1U);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_DIM2>(dim2 - 1U);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INBLOCKSTRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM0STRIDE>(input_dim0_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM1STRIDE>(input_dim1_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_INDIM2STRIDE>(input_dim2_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTBLOCKSTRIDE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM0STRIDE>(output_dim0_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM1STRIDE>(output_dim1_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_OUTDIM2STRIDE>(output_dim2_stride);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKTRANSPOSE>(6);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_BLOCKPADDING>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTREADSIZE>(read_bytes - 1U);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMWRITESWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_URAMREADSWIZZLEMBS>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_REQUESTWRITESIZE>(write_bytes - 1U);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_PADDINGVALUE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESIZE>(0);
    __tx_lsu_tcsr_write<Group * LSU_GROUPSZ + LSU_TABLESTRIDE>(64);
}

template <long Group>
static inline void configure_memory_lsu(uint32_t transactions,
                                        uint64_t input_stride,
                                        uint64_t output_stride,
                                        uint32_t read_bytes,
                                        uint32_t write_bytes) {
    configure_memory_lsu_3d<Group>(transactions, input_stride, output_stride, 1, 0, 0, 1, 0, 0, read_bytes,
                                   write_bytes);
}

template <long Group>
static inline void configure_memory_d2d_lsu(uint32_t transactions,
                                            uint64_t input_stride,
                                            uint64_t output_stride,
                                            uint32_t transaction_bytes) {
    configure_memory_lsu<Group>(transactions, input_stride, output_stride, transaction_bytes, transaction_bytes);
}

static inline bool memory_stride_fits(uint64_t stride) {
    return stride <= kMemoryLsuMaxStride;
}

static inline bool memory_dimensions_contiguous(const MemoryCopyDimension & inner,
                                                const MemoryCopyDimension & outer) {
    if (inner.input_stride != 0 && inner.count > UINT64_MAX / inner.input_stride) {
        return false;
    }
    if (inner.output_stride != 0 && inner.count > UINT64_MAX / inner.output_stride) {
        return false;
    }
    return outer.input_stride == inner.input_stride * inner.count &&
           outer.output_stride == inner.output_stride * inner.count;
}

static inline uint32_t memory_compact_dimensions(MemoryCopyDimension * dimensions, uint32_t count) {
    uint32_t compact_count = 0;
    for (uint32_t index = 0; index < count; ++index) {
        if (dimensions[index].count <= 1U) {
            continue;
        }
        if (compact_count != 0U && memory_dimensions_contiguous(dimensions[compact_count - 1U], dimensions[index]) &&
            dimensions[compact_count - 1U].count <= UINT64_MAX / dimensions[index].count) {
            dimensions[compact_count - 1U].count *= dimensions[index].count;
            continue;
        }
        dimensions[compact_count++] = dimensions[index];
    }
    return compact_count;
}

template <bool SourceUram>
static inline void memory_issue_3d(uint64_t destination,
                                   uint64_t source,
                                   uint32_t transaction_bytes,
                                   const MemoryCopyDimension dimensions[3]) {
    for (uint64_t first2 = 0; first2 < dimensions[2].count;) {
        const uint32_t count2 = dimensions[2].count - first2 < kMemoryLsuMaxDimension ?
                                    (uint32_t) (dimensions[2].count - first2) :
                                    (uint32_t) kMemoryLsuMaxDimension;
        for (uint64_t first1 = 0; first1 < dimensions[1].count;) {
            const uint32_t count1 = dimensions[1].count - first1 < kMemoryLsuMaxDimension ?
                                        (uint32_t) (dimensions[1].count - first1) :
                                        (uint32_t) kMemoryLsuMaxDimension;
            for (uint64_t first0 = 0; first0 < dimensions[0].count;) {
                const uint32_t count0 = dimensions[0].count - first0 < kMemoryLsuMaxDimension ?
                                            (uint32_t) (dimensions[0].count - first0) :
                                            (uint32_t) kMemoryLsuMaxDimension;
                configure_memory_lsu_3d<1>(count0, dimensions[0].input_stride, dimensions[0].output_stride, count1,
                                           dimensions[1].input_stride, dimensions[1].output_stride, count2,
                                           dimensions[2].input_stride, dimensions[2].output_stride, transaction_bytes,
                                           transaction_bytes);
                const uint64_t output_address = destination + first0 * dimensions[0].output_stride +
                                                first1 * dimensions[1].output_stride +
                                                first2 * dimensions[2].output_stride;
                const uint64_t input_address = source + first0 * dimensions[0].input_stride +
                                               first1 * dimensions[1].input_stride +
                                               first2 * dimensions[2].input_stride;
                if constexpr (SourceUram) {
                    __tx_lsu_dma_u2d<1>(output_address, input_address);
                } else {
                    __tx_lsu_dma_d2d<1>(output_address, input_address);
                }
                first0 += count0;
            }
            first1 += count1;
        }
        first2 += count2;
    }
}

template <bool SourceUram>
static inline void memory_issue_region_from(uint64_t destination,
                                            uint64_t source,
                                            uint32_t transaction_bytes,
                                            MemoryCopyDimension * dimensions,
                                            uint32_t dimension_count) {
    if (dimension_count > kMemoryMaxCopyDimensions) {
        DAYAN_PARAMS_ERROR();
    }
    dimension_count = memory_compact_dimensions(dimensions, dimension_count);

    MemoryCopyDimension encoded[3] = { { 1, 0, 0 }, { 1, 0, 0 }, { 1, 0, 0 } };
    MemoryCopyDimension looped[kMemoryMaxCopyDimensions] = {};
    bool                selected[kMemoryMaxCopyDimensions] = {};
    uint32_t            encoded_count = 0;
    uint32_t            looped_count  = 0;

    for (; encoded_count < 3U; ++encoded_count) {
        int best = -1;
        for (uint32_t index = 0; index < dimension_count; ++index) {
            if (!selected[index] && memory_stride_fits(dimensions[index].input_stride) &&
                memory_stride_fits(dimensions[index].output_stride) &&
                (best < 0 || dimensions[index].count > dimensions[best].count)) {
                best = (int) index;
            }
        }
        if (best < 0) {
            break;
        }
        selected[best]          = true;
        encoded[encoded_count] = dimensions[best];
    }
    for (uint32_t index = 0; index < dimension_count; ++index) {
        if (!selected[index]) {
            looped[looped_count++] = dimensions[index];
        }
    }

    uint64_t combinations = 1;
    for (uint32_t index = 0; index < looped_count; ++index) {
        if (looped[index].count == 0 || combinations > UINT64_MAX / looped[index].count) {
            DAYAN_PARAMS_ERROR();
        }
        combinations *= looped[index].count;
    }
    for (uint64_t linear = 0; linear < combinations; ++linear) {
        uint64_t index         = linear;
        uint64_t input_offset  = 0;
        uint64_t output_offset = 0;
        for (uint32_t dimension = 0; dimension < looped_count; ++dimension) {
            const uint64_t coordinate = index % looped[dimension].count;
            index /= looped[dimension].count;
            input_offset += coordinate * looped[dimension].input_stride;
            output_offset += coordinate * looped[dimension].output_stride;
        }
        memory_issue_3d<SourceUram>(destination + output_offset, source + input_offset, transaction_bytes, encoded);
    }
}

static inline void memory_issue_region(uint64_t destination,
                                       uint64_t source,
                                       uint32_t transaction_bytes,
                                       MemoryCopyDimension * dimensions,
                                       uint32_t dimension_count) {
    memory_issue_region_from<false>(destination, source, transaction_bytes, dimensions, dimension_count);
}

static inline void memory_issue_copy_dimensions(uint64_t destination,
                                                uint64_t source,
                                                uint64_t row_bytes,
                                                MemoryCopyDimension * dimensions,
                                                uint32_t dimension_count) {
    if (dimension_count > kMemoryMaxCopyDimensions ||
        (row_bytes > 64U && dimension_count == kMemoryMaxCopyDimensions)) {
        DAYAN_PARAMS_ERROR();
    }
    if (row_bytes <= 64U) {
        memory_issue_region(destination, source, (uint32_t) row_bytes, dimensions, dimension_count);
        return;
    }

    const uint64_t full_blocks = row_bytes / 64U;
    const uint32_t tail        = (uint32_t) (row_bytes % 64U);
    if (full_blocks != 0U) {
        MemoryCopyDimension full[kMemoryMaxCopyDimensions] = {};
        full[0] = { full_blocks, 64, 64 };
        for (uint32_t index = 0; index < dimension_count; ++index) {
            full[index + 1U] = dimensions[index];
        }
        memory_issue_region(destination, source, 64, full, dimension_count + 1U);
    }
    if (tail != 0U) {
        const uint64_t offset = full_blocks * 64U;
        memory_issue_region(destination + offset, source + offset, tail, dimensions, dimension_count);
    }
}

static inline void memory_issue_fill_dimensions(uint64_t destination,
                                                uint64_t source,
                                                uint64_t row_bytes,
                                                const MemoryCopyDimension * dimensions,
                                                uint32_t dimension_count) {
    if (dimension_count > kMemoryMaxCopyDimensions ||
        (row_bytes > 64U && dimension_count == kMemoryMaxCopyDimensions)) {
        DAYAN_PARAMS_ERROR();
    }

    MemoryCopyDimension outer[kMemoryMaxCopyDimensions] = {};
    for (uint32_t index = 0; index < dimension_count; ++index) {
        outer[index] = { dimensions[index].count, 0, dimensions[index].output_stride };
    }
    if (row_bytes <= 64U) {
        memory_issue_region_from<true>(destination, source, (uint32_t) row_bytes, outer, dimension_count);
        return;
    }

    const uint64_t full_blocks = row_bytes / 64U;
    const uint32_t tail        = (uint32_t) (row_bytes % 64U);
    if (full_blocks != 0U) {
        MemoryCopyDimension full[kMemoryMaxCopyDimensions] = {};
        full[0] = { full_blocks, 0, 64 };
        for (uint32_t index = 0; index < dimension_count; ++index) {
            full[index + 1U] = outer[index];
        }
        memory_issue_region_from<true>(destination, source, 64, full, dimension_count + 1U);
    }
    if (tail != 0U) {
        memory_issue_region_from<true>(destination + full_blocks * 64U, source, tail, outer, dimension_count);
    }
}

static inline void memory_issue_fill(uint64_t destination, uint64_t source, uint64_t bytes) {
    memory_issue_fill_dimensions(destination, source, bytes, nullptr, 0);
}

static inline bool memory_issue_linear_copy(uint64_t destination,
                                            uint64_t source,
                                            uint64_t bytes) {
    const uint64_t full_blocks = bytes / 64U;
    bool           issued      = false;

    if (full_blocks != 0U) {
        MemoryCopyDimension dimensions[4] = {
            { full_blocks, 64, 64 },
            { 1, 0, 0 },
            { 1, 0, 0 },
            { 1, 0, 0 },
        };
        memory_issue_region(destination, source, 64, dimensions, 1);
        issued = true;
    }
    const uint32_t tail = (uint32_t) (bytes % 64U);
    if (tail != 0U) {
        MemoryCopyDimension dimensions[4] = {
            { 1, 0, 0 },
            { 1, 0, 0 },
            { 1, 0, 0 },
            { 1, 0, 0 },
        };
        memory_issue_region(destination + full_blocks * 64U, source + full_blocks * 64U, tail, dimensions, 0);
        issued = true;
    }
    return issued;
}

template <long ElementLog2>
static inline void memory_transpose_copy(uint64_t destination, uint64_t source, const uint32_t ne[4],
                                         const uint64_t input_nb[4], const uint64_t output_nb[4], const NativeContext & context = {}) {
    constexpr uint32_t tile = ElementLog2 == 2 ? 128 : 32;
    constexpr uint32_t bytes = 1U << ElementLog2;
    constexpr uint32_t block = 64 / bytes;
    constexpr uint32_t stride = tile * bytes;
    const uint64_t staging = native_uram(context);
    const uint64_t transposed = staging + tile * stride;
    static_assert(2 * tile * stride <= NormalizationLayout::kTotalBytes, "Transpose tile exceeds URAM");
    for (uint32_t i3 = 0; i3 < ne[3]; ++i3) {
        for (uint32_t i2 = 0; i2 < ne[2]; ++i2) {
            for (uint32_t i0 = 0; i0 < ne[0]; i0 += tile) {
                const uint32_t rows = min_int(tile, ne[0] - i0);
                for (uint32_t i1 = 0; i1 < ne[1]; i1 += tile) {
                    const uint32_t columns = min_int(tile, ne[1] - i1);
                    const uint64_t src = source + i3 * input_nb[3] + i2 * input_nb[2] + i0 * input_nb[0] + i1 * bytes;
                    const uint64_t dst = destination + i3 * output_nb[3] + i2 * output_nb[2] + i0 * bytes + i1 * output_nb[1];
                    long checksum = 0;
                    if (((src | input_nb[0]) & 63U) == 0 && rows % block == 0 && columns % block == 0) {
                        set_lsu_matrix<0, true, ElementLog2>(checksum, rows, columns * bytes, input_nb[0], stride);
                        __tx_lsu_dma_d2u<0>(transposed, src);
                    } else {
                        set_lsu_matrix<0>(checksum, rows, stride, input_nb[0], stride);
                        load_matrix<0>(columns * bytes, rows, stride, rows, staging, src);
                        dayan_wait_lsu();
                        set_lsu_matrix<0, true, ElementLog2>(checksum, align_up(rows, block), align_up(columns, block) * bytes, stride, stride);
                        __tx_lsu_dma_u2u<0>(transposed, staging);
                    }
                    dayan_wait_lsu();
                    set_lsu_matrix<0>(checksum, columns, stride, stride, output_nb[1]);
                    store_matrix<0>(rows * bytes, columns, stride, columns, transposed, dst);
                    dayan_wait_lsu();
                }
            }
        }
    }
}

static inline bool memory_issue_tensor_copy(uint64_t destination,
                                            uint64_t source,
                                            const uint32_t ne[4],
                                            const uint64_t input_nb[4],
                                            const uint64_t output_nb[4],
                                            uint32_t element_bytes, const NativeContext & context = {}) {
    for (uint32_t dimension = 0; dimension < 4U; ++dimension) {
        if (ne[dimension] == 0U) {
            return false;
        }
    }
    uint64_t row_bytes = element_bytes;
    bool merged[4] = {};
    for (uint32_t pass = 0; pass < 4; ++pass) {
        for (uint32_t dimension = 0; dimension < 4; ++dimension) {
            if (!merged[dimension] && (ne[dimension] == 1 ||
                (input_nb[dimension] == row_bytes && output_nb[dimension] == row_bytes))) {
                row_bytes *= ne[dimension];
                merged[dimension] = true;
            }
        }
    }
    MemoryCopyDimension dimensions[4] = {};
    uint32_t dimension_count = 0;
    for (uint32_t dimension = 0; dimension < 4; ++dimension) {
        if (!merged[dimension]) {
            dimensions[dimension_count++] = { ne[dimension], input_nb[dimension], output_nb[dimension] };
        }
    }
    if (dimension_count == 0) {
        return memory_issue_linear_copy(destination, source, row_bytes);
    }
    if (input_nb[1] == element_bytes && output_nb[0] == element_bytes &&
        input_nb[0] >= (uint64_t) ne[1] * element_bytes && output_nb[1] >= (uint64_t) ne[0] * element_bytes &&
        input_nb[0] <= kMemoryLsuMaxStride / 32 && memory_stride_fits(output_nb[1])) {
        // Transpose aligned URAM tiles instead of issuing one DRAM request per element.
        dayan_wait_lsu();
        if (element_bytes == 4) {
            memory_transpose_copy<2>(destination, source, ne, input_nb, output_nb, context);
            return true;
        }
        if (element_bytes == 2) {
            memory_transpose_copy<1>(destination, source, ne, input_nb, output_nb, context);
            return true;
        }
    }
    memory_issue_copy_dimensions(destination, source, row_bytes, dimensions, dimension_count);
    return true;
}

static inline void memory_validate(const void * config, const NativeContext & context = {}) {
    if (config == nullptr) {
        DAYAN_PARAMS_ERROR();
    }
    (void) dayan_native_task_id(context);
    DAYAN_PARAMS_IF(native_uram(context) == 0 || native_uram_size(context) < NormalizationLayout::kTotalBytes) {
        DAYAN_PARAMS_ERROR();
    }
}

static inline uint64_t memory_tile_count(uint64_t elements) {
    return (elements + NormalizationLayout::kTileElements - 1U) / NormalizationLayout::kTileElements;
}

static inline void memory_copy_uram(uint64_t destination, uint64_t source, uint32_t bytes) {
    const uint32_t full = bytes / 64U;
    const uint32_t tail = bytes % 64U;
    bool           issued = false;
    if (full != 0U) {
        configure_memory_d2d_lsu<1>(full, 64, 64, 64);
        __tx_lsu_dma_u2u<1>((long) destination, (long) source);
        issued = true;
    }
    if (tail != 0U) {
        configure_memory_d2d_lsu<1>(1, 0, 0, tail);
        __tx_lsu_dma_u2u<1>((long) (destination + (uint64_t) full * 64U),
                            (long) (source + (uint64_t) full * 64U));
        issued = true;
    }
    if (issued) {
        dayan_wait_lsu();
    }
}

static inline void memory_load_bytes(uint64_t destination, const void * source, uint64_t bytes) {
    constexpr uint64_t max_bytes = kMemoryLsuMaxDimension * 64U;
    uint64_t           offset    = 0;
    bool               issued    = false;
    while (bytes - offset >= 64U) {
        const uint64_t remaining = bytes - offset;
        const uint64_t chunk     = remaining < max_bytes ? remaining & ~63ULL : max_bytes;
        configure_memory_lsu<1>((uint32_t) (chunk / 64U), 64, 64, 64, 64);
        __tx_lsu_dma_d2u<1>((long) (destination + offset), (long) ((const char *) source + offset));
        issued = true;
        offset += chunk;
    }
    if (offset != bytes) {
        const uint32_t tail = (uint32_t) (bytes - offset);
        configure_memory_lsu<1>(1, 0, 0, tail, tail);
        __tx_lsu_dma_d2u<1>((long) (destination + offset), (long) ((const char *) source + offset));
        issued = true;
    }
    if (issued) {
        dayan_wait_lsu();
    }
}

static inline void memory_store_bytes(void * destination, uint64_t source, uint64_t bytes) {
    constexpr uint64_t max_bytes = kMemoryLsuMaxDimension * 64U;
    uint64_t           offset    = 0;
    bool               issued    = false;
    while (bytes - offset >= 64U) {
        const uint64_t remaining = bytes - offset;
        const uint64_t chunk     = remaining < max_bytes ? remaining & ~63ULL : max_bytes;
        configure_memory_lsu<1>((uint32_t) (chunk / 64U), 64, 64, 64, 64);
        __tx_lsu_dma_u2d<1>((long) ((char *) destination + offset), (long) (source + offset));
        issued = true;
        offset += chunk;
    }
    if (offset != bytes) {
        const uint32_t tail = (uint32_t) (bytes - offset);
        configure_memory_lsu<1>(1, 0, 0, tail, tail);
        __tx_lsu_dma_u2d<1>((long) ((char *) destination + offset), (long) (source + offset));
        issued = true;
    }
    if (issued) {
        dayan_wait_lsu();
    }
}

static inline void memory_load(uint64_t uram, const void * dram, uint32_t elements, uint32_t type) {
    memory_load_bytes(uram, dram, (uint64_t) elements * memory_type_bytes(type));
}

static inline void memory_store(void * dram, uint64_t uram, uint32_t elements, uint32_t type) {
    memory_store_bytes(dram, uram, (uint64_t) elements * memory_type_bytes(type));
}

static inline void memory_copy_device(void * destination, const void * source, uint64_t bytes) {
    if (memory_issue_linear_copy(reinterpret_cast<uint64_t>(destination), reinterpret_cast<uint64_t>(source), bytes)) {
        dayan_wait_lsu();
    }
}

static inline uint64_t memory_read_index(const void * indices, uint32_t index, uint32_t type, uint64_t scratch) {
    const uint32_t bytes = memory_type_bytes(type);
    if (type != kDayanDataTypeI32 && type != kDayanDataTypeI64) {
        DAYAN_PARAMS_ERROR();
    }
    configure_memory_lsu<1>(1, 0, 0, bytes, bytes);
    __tx_lsu_dma_d2u<1>((long) scratch, (long) ((const char *) indices + (uint64_t) index * bytes));
    dayan_wait_lsu();
    if (type == kDayanDataTypeI32) {
        const int32_t value = *(const int32_t *) (uintptr_t) scratch;
        if (value < 0) {
            DAYAN_PARAMS_ERROR();
        }
        return (uint64_t) value;
    }
    if (type == kDayanDataTypeI64) {
        const int64_t value = *(const int64_t *) (uintptr_t) scratch;
        if (value < 0) {
            DAYAN_PARAMS_ERROR();
        }
        return (uint64_t) value;
    }
    DAYAN_PARAMS_ERROR();
    return 0;
}

static inline uint64_t memory_lowp_staging(const NativeContext & context = {}) {
    return native_uram(context) + NormalizationLayout::kLowp;
}

template <void (*Convert)()>
static inline void memory_load_configured_lowp_to_f32(uint64_t output, const void * input, uint32_t elements, const NativeContext & context = {}) {
    const uint64_t staging = memory_lowp_staging(context);
    memory_load_bytes(staging, input, (uint64_t) elements * sizeof(uint16_t));
    ggml_dayan_vec_detail::configure_f32_iterators();
    ggml_dayan_vec_detail::issue_lowp_to_f32<Convert>(output, staging, elements);
}

template <void (*Convert)()>
static inline void memory_convert_32bit(uint64_t output, uint64_t input, uint32_t elements);

static inline void memory_load_f32(uint64_t output, const void * input, uint32_t elements, uint32_t type, const NativeContext & context = {}) {
    if (type == kDayanDataTypeF32) {
        memory_load(output, input, elements, type);
        return;
    }
    if (type == kDayanDataTypeI32) {
        memory_load(output, input, elements, type);
        memory_convert_32bit<__tx_vec_cvt_fp32_int32<0, 0, 0>>(output, output, elements);
        return;
    }
    if (type != kDayanDataTypeBF16 && type != kDayanDataTypeF16) {
        DAYAN_PARAMS_ERROR();
    }

    if (type == kDayanDataTypeBF16) {
        memory_load_configured_lowp_to_f32<__tx_vec_cvt_fp32_bf16<0, 0, 0>>(output, input, elements, context);
    } else {
        memory_load_configured_lowp_to_f32<__tx_vec_cvt_fp32_fp16<0, 0, 0>>(output, input, elements, context);
    }
}

template <void (*Convert)()>
static inline void memory_convert_32bit(uint64_t output, uint64_t input, uint32_t elements) {
    constexpr long instructions = 3;
    ggml_dayan_vec_detail::configure_f32_iterators();
    ggml_dayan_vec_detail::configure_f32_tile(elements);
    ggml_dayan_vec_detail::begin_vec_block(instructions);
    __tx_vec_lsu_u2v<0, 0>((long) input);
    Convert();
    __tx_vec_lsu_v2u<0, 3>((long) output);
    ggml_dayan_vec_detail::start_vec_block(instructions);
    dayan_wait_vec();
}

static inline uint64_t memory_convert_from_f32(uint64_t output, uint64_t input, uint32_t elements, uint32_t type) {
    if (type == kDayanDataTypeF32) {
        if (output != input) {
            memory_copy_uram(output, input, elements * sizeof(float));
        }
        return output;
    }

    if (type == kDayanDataTypeBF16) {
        ggml_dayan_vec_detail::convert_f32_to_lowp<BaseNPUInstBuilder::DT_BF16, 1>(
            { input, (long) elements * (long) sizeof(float) },
            { input, (long) elements * (long) sizeof(float) },
            { output, (long) elements * (long) sizeof(uint16_t) }, 1, elements);
    } else if (type == kDayanDataTypeF16) {
        ggml_dayan_vec_detail::convert_f32_to_lowp<BaseNPUInstBuilder::DT_FP16, 1>(
            { input, (long) elements * (long) sizeof(float) },
            { input, (long) elements * (long) sizeof(float) },
            { output, (long) elements * (long) sizeof(uint16_t) }, 1, elements);
    } else if (type == kDayanDataTypeI32) {
        memory_convert_32bit<__tx_vec_cvt_s32_fp32<0, 0, 1>>(output, input, elements);
    } else {
        DAYAN_PARAMS_ERROR();
    }
    return output;
}

template <void (*Convert)()>
static inline void memory_copy_lowp_to_f32(const DayanCopyConfig * config,
                                           const void *            source,
                                           float *                 destination, const NativeContext & context = {}) {
    configure_normalization_lsu();
    ggml_dayan_vec_detail::configure_f32_iterators();

    const uint32_t task        = dayan_native_task_id(context);
    const uint32_t tasks       = dayan_native_task_count(context);
    const uint64_t uram        = native_uram(context);
    const uint64_t value_uram  = uram + NormalizationLayout::kValue;
    const uint64_t staging     = memory_lowp_staging(context);
    const uint64_t source_rows = config->elements / config->source_ne[0];
    const uint64_t tiles       = memory_tile_count(config->source_ne[0]);
    const uint64_t work_items  = source_rows * tiles;
    for (uint64_t work = task; work < work_items; work += tasks) {
        const uint64_t row    = work / tiles;
        const uint32_t offset = (uint32_t) (work % tiles) * NormalizationLayout::kTileElements;
        uint64_t       index  = row;
        const uint32_t index1 = (uint32_t) (index % config->source_ne[1]);
        index /= config->source_ne[1];
        const uint32_t index2     = (uint32_t) (index % config->source_ne[2]);
        const uint32_t index3     = (uint32_t) (index / config->source_ne[2]);
        const char *   source_row = (const char *) source + (uint64_t) index1 * config->source_nb[1] +
                                  (uint64_t) index2 * config->source_nb[2] +
                                  (uint64_t) index3 * config->source_nb[3];
        const uint32_t elements = min_int((int) (config->source_ne[0] - offset),
                                          (int) NormalizationLayout::kTileElements);
        if (config->source_nb[0] == sizeof(uint16_t)) {
            memory_load_bytes(staging, source_row + (uint64_t) offset * sizeof(uint16_t),
                              (uint64_t) elements * sizeof(uint16_t));
        } else {
            configure_memory_lsu<1>(elements, config->source_nb[0], sizeof(uint16_t), sizeof(uint16_t),
                                    sizeof(uint16_t));
            __tx_lsu_dma_d2u<1>((long) staging,
                                (long) (source_row + (uint64_t) offset * config->source_nb[0]));
            dayan_wait_lsu();
        }
        ggml_dayan_vec_detail::issue_lowp_to_f32<Convert>(value_uram, staging, elements);
        normalization_store_f32(destination + row * config->source_ne[0] + offset, value_uram, elements);
        dayan_wait_lsu();
    }
}

struct GetRowsLayout {
    enum : uint32_t {
        kWorkers = 2,
        kWorkerBytes = 256U * 1024U,
        kTileElements = 32768,
        kIndexCount = 64,
        kLowp = kTileElements * sizeof(float),
        kIndices = kLowp + kTileElements * sizeof(uint16_t),
    };
};

static_assert(GetRowsLayout::kIndices + GetRowsLayout::kIndexCount * sizeof(int64_t) <= GetRowsLayout::kWorkerBytes,
              "GET_ROWS scratch exceeds URAM");
static_assert(GetRowsLayout::kWorkers * GetRowsLayout::kWorkerBytes <= DAYAN_GET_ROWS_URAM_BYTES,
              "GET_ROWS workers exceed URAM");

struct GetRowsWorkerArgs {
    const DayanRowsConfig * config;
    const void * source;
    const void * indices;
    void * output;
    uint64_t uram;
    uint32_t task;
    uint32_t tasks;
};

static inline uint64_t get_rows_source_row(const DayanRowsConfig * config, const void * indices, uint32_t row,
                                           uint64_t scratch, uint32_t & first, uint32_t & count) {
    const uint32_t column = row % config->index_ne[0];
    const uint32_t index1 = row / config->index_ne[0] % config->index_ne[1];
    const uint32_t index2 = row / config->index_ne[0] / config->index_ne[1];
    const uint32_t bytes = memory_type_bytes(config->index_type);
    if (row < first || row - first >= count) {
        first = row;
        count = min_int(config->index_ne[0] - column, GetRowsLayout::kIndexCount);
        const char * address = (const char *) indices + column * config->index_nb[0] +
                               index1 * config->index_nb[1] + index2 * config->index_nb[2];
        if (config->index_nb[0] == bytes) {
            memory_load_bytes(scratch, address, count * bytes);
        } else {
            if (!memory_stride_fits(config->index_nb[0])) { count = 1; }
            configure_memory_lsu<1>(count, count == 1 ? 0 : config->index_nb[0], bytes, bytes, bytes);
            __tx_lsu_dma_d2u<1>(scratch, (long) address);
            dayan_wait_lsu();
        }
    }
    const int64_t selected = config->index_type == kDayanDataTypeI32 ?
                                 ((const int32_t *) (uintptr_t) scratch)[row - first] :
                                 ((const int64_t *) (uintptr_t) scratch)[row - first];
    const uint64_t source_row = selected + config->source_ne[0] * (index1 + (uint64_t) config->source_ne[1] * index2);
    if (selected < 0 || (uint64_t) selected >= config->source_ne[0] || source_row >= config->source_rows) {
        DAYAN_PARAMS_ERROR();
    }
    return source_row;
}

static inline void run_get_rows_mxfp4(const DayanRowsConfig * config, const void * source, const void * indices, void * output,
                                      uint64_t uram, uint32_t task, uint32_t tasks) {
    using namespace ggml_dayan_vec_detail;
    constexpr uint32_t tile_elements = GetRowsLayout::kTileElements;
    constexpr uint64_t payload_offset = tile_elements * sizeof(float);
    constexpr uint64_t scales_offset = payload_offset + tile_elements / 2 + 256;
    constexpr uint64_t raw_scales_offset = scales_offset + tile_elements * 2;
    constexpr uint64_t shifts_offset = raw_scales_offset + tile_elements / 4;
    constexpr uint64_t index_offset = shifts_offset + 256;
    static_assert(index_offset + GetRowsLayout::kIndexCount * sizeof(int64_t) <= GetRowsLayout::kWorkerBytes,
                  "MXFP4 rows scratch exceeds URAM");
    if (source == nullptr || indices == nullptr || output == nullptr || config->rows == 0 ||
        config->row_elements == 0 || config->row_elements % 32 != 0 ||
        (config->destination_type != kDayanDataTypeF32 && config->destination_type != kDayanDataTypeBF16 &&
         config->destination_type != kDayanDataTypeF16) || config->source_row_stride < config->row_elements / 2 ||
        config->source_scale_stride < config->source_rows * 4 || !memory_stride_fits(config->source_scale_stride)) {
        DAYAN_PARAMS_ERROR();
    }
    const uint64_t tiles = ((uint64_t) config->row_elements + tile_elements - 1) / tile_elements;
    uint32_t first_index = 0, index_count = 0;
    for (uint32_t i = 0; i < 64; ++i) { ((uint32_t *) (uintptr_t) (uram + shifts_offset))[i] = (i % 8) * 4; }
    for (uint64_t work = task; work < config->rows * tiles; work += tasks) {
        const uint32_t row = work / tiles, offset = work % tiles * tile_elements;
        const uint32_t elements = min_int(config->row_elements - offset, tile_elements);
        const uint64_t source_row = get_rows_source_row(config, indices, row, uram + index_offset, first_index, index_count);
        memory_load_bytes(uram + payload_offset, (const char *) source + source_row * config->source_row_stride + offset / 2,
                          (elements / 2 + 31U) & ~31U);
        const uint32_t planes = (elements + 127) / 128;
        configure_memory_lsu<1>(planes, config->source_scale_stride, 32, 32, 32);
        __tx_lsu_dma_d2u<1>(uram + raw_scales_offset, (long) source + config->source_scale_offset +
                            (offset / 128) * config->source_scale_stride + (source_row / 8) * 32);
        dayan_wait_lsu();
        configure_memory_lsu_3d<1>(4, 1, 64, planes, 32, 256, 1, 0, 0, 1, 64);
        __tx_lsu_dma_u2u<1>(uram + scales_offset, uram + raw_scales_offset + source_row % 8 * 4);
        dayan_wait_lsu();

        configure_vec_grid((elements + 63) / 64);
        configure_vec_iterator<kVecV0Base>(0, 0, 32, 0);
        configure_vec_iterator<kVecV1Base>(0, 0, 128, 0);
        configure_vec_iterator<kVecV2Base>(0, 0, 0, 0);
        const bool lowp = config->destination_type != kDayanDataTypeF32;
        const int instructions = lowp ? 28 : 25;
        configure_vec_iterator<kVecV3Base>(0, 0, lowp ? 128 : 256, 0);
        // Expand eight packed words to 64 lanes; queue 0 keeps the decoded value during scale conversion.
        begin_vec_block(instructions);
        __tx_vec_lsu_u2v<0, 0>(uram + payload_offset);
        __tx_vec_shuffle_compress<0, 0>(0x22);
        __tx_vec_lsu_u2v<1, 2>(uram + shifts_offset);
        __tx_vec_vv_int32_srl<0, 0, 16>();
        __tx_vec_lsu_g2v_broadcast32<1, 2>(7);
        __tx_vec_vv_int32_bitwise<0, 0, 16, 8>();
        __tx_vec_v_int32_sll<0, 0, 2>();
        __tx_vec_lsu_g2v_broadcast32<1, 2>(0xc8643210U);
        __tx_vec_vv_int32_srl<0, 16, 0>();
        __tx_vec_lsu_g2v_broadcast32<1, 2>(15);
        __tx_vec_vv_int32_bitwise<0, 0, 16, 8>();
        __tx_vec_cvt_fp32_int32<0, 0, 0>();
        __tx_vec_v_int32_srl<1, 5, 3>();
        __tx_vec_v_int32_sll<1, 16, 31>();
        __tx_vec_vv_int32_bitwise<0, 0, 16, 14>();
        __tx_vec_lsu_u2v_broadcast32<1, 1>(uram + scales_offset);
        __tx_vec_lsu_u2v_broadcast32<0, 1>(uram + scales_offset + 64);
        __tx_vec_lsu_g2s<0>((long) 0xffffffff00000000ULL);
        __tx_vec_vv_mux2<1, 16, 0, 0>();
        __tx_vec_cvt_fp32_int32<1, 16, 0>();
        __tx_vec_lsu_g2v_broadcast32<1, 2>((long) f32_bits(-128.0f));
        __tx_vec_vv_fp32_add<1, 17, 16, 0>();
        __tx_vec_v_fp32_sfu<1, 16, 1>();
        __tx_vec_vv_fp32_mul<0, 1, 16, 0>();
        if (lowp) {
            if (config->destination_type == kDayanDataTypeBF16) { __tx_vec_cvt_bf16_fp32<0, 0, 0>(); }
            else { __tx_vec_cvt_fp16_fp32<0, 0, 0>(); }
            __tx_vec_shuffle_compress<0, 0>(0);
            __tx_vec_lsu_g2s<0>(0xffffffffULL);
            __tx_vec_lsu_v2u_mask<0, 3, 0>(uram);
        } else {
            __tx_vec_lsu_v2u<0, 3>(uram);
        }
        start_vec_block(instructions);
        dayan_wait_vec();
        memory_store((char *) output + ((uint64_t) row * config->row_elements + offset) * memory_type_bytes(config->destination_type),
                     uram, elements, config->destination_type);
    }
}

template <typename RowType, typename IndexType>
static inline void get_rows_gather_uram(uint64_t src_uram, uint64_t idx_uram, uint64_t dst_uram,
                                        uint64_t batch, uint32_t src_stride, uint32_t dst_stride) {
    const volatile RowType * src = (const volatile RowType *) (uintptr_t) src_uram;
    const volatile IndexType * idx = (const volatile IndexType *) (uintptr_t) idx_uram;
    volatile RowType * dst = (volatile RowType *) (uintptr_t) dst_uram;
    for (uint64_t b = 0; b < batch; ++b) {
        const volatile RowType * group_src = src + b * src_stride;
        const volatile IndexType * group_idx = idx + b * dst_stride;
        volatile RowType * group_dst = dst + b * dst_stride;
        for (uint32_t c = 0; c < dst_stride; ++c) {
            const int64_t sel = (int64_t) group_idx[c];
            if (sel < 0 || (uint64_t) sel >= src_stride) {
                DAYAN_PARAMS_ERROR();
            }
            group_dst[c] = group_src[(uint64_t) sel];
        }
    }
}

static void get_rows_worker(void * argument) {
    const auto & args = *(const GetRowsWorkerArgs *) argument;
    const DayanRowsConfig * config = args.config;
    const void * source = args.source;
    const void * indices = args.indices;
    void * output = args.output;
    const uint64_t uram = args.uram;
    const uint32_t task = args.task, tasks = args.tasks;
    if (config->index_ne[0] == 0 || config->index_ne[1] == 0 ||
        (config->index_type != kDayanDataTypeI32 && config->index_type != kDayanDataTypeI64)) {
        DAYAN_PARAMS_ERROR();
    }
    if (config->source_type == kDayanDataTypeMXFP4) {
        run_get_rows_mxfp4(config, source, indices, output, uram, task, tasks);
        return;
    }
    if (source == nullptr || indices == nullptr || output == nullptr || config->row_elements == 0 ||
        config->rows == 0 ||
        (config->source_type != kDayanDataTypeF32 && config->source_type != kDayanDataTypeBF16 &&
         config->source_type != kDayanDataTypeF16 && config->source_type != kDayanDataTypeI32) ||
        (config->destination_type != kDayanDataTypeF32 && config->destination_type != config->source_type)) {
        DAYAN_PARAMS_ERROR();
    }

    const uint64_t source_row_bytes = (uint64_t) config->row_elements * memory_type_bytes(config->source_type);
    const uint64_t output_row_bytes = (uint64_t) config->row_elements * memory_type_bytes(config->destination_type);
    const uint64_t source_address = (uint64_t) (uintptr_t) source;
    const uint64_t output_address = (uint64_t) (uintptr_t) output;
    const uint64_t source_bytes   = config->source_rows * source_row_bytes;
    const uint64_t output_bytes   = (uint64_t) config->rows * output_row_bytes;
    const uint64_t index_uram     = uram + GetRowsLayout::kIndices;
    uint32_t first_index = 0, index_count = 0;
    const bool disjoint = source_address < output_address ? output_address - source_address >= source_bytes :
                                                              source_address - output_address >= output_bytes;
    if (config->source_type == config->destination_type && disjoint) {
        if ((source_row_bytes == sizeof(uint32_t) || source_row_bytes == sizeof(uint16_t)) &&
            config->index_ne[2] != 0 && config->source_ne[0] != 0 && config->source_ne[1] != 0) {
            const uint32_t index_bytes = memory_type_bytes(config->index_type);
            const uint64_t total_groups = (uint64_t) config->index_ne[1] * config->index_ne[2];
            const uint64_t group_src_bytes = (uint64_t) config->source_ne[0] * source_row_bytes;
            const uint64_t group_idx_bytes = (uint64_t) config->index_ne[0] * index_bytes;
            const uint64_t group_dst_bytes = (uint64_t) config->index_ne[0] * source_row_bytes;
            const uint64_t per_group = group_src_bytes + group_idx_bytes + group_dst_bytes;
            if (total_groups <= config->rows &&
                config->rows == total_groups * config->index_ne[0] &&
                config->index_nb[0] == index_bytes &&
                config->index_ne[1] <= config->source_ne[1] &&
                config->source_rows / config->source_ne[0] >=
                    (uint64_t) config->source_ne[1] * (config->index_ne[2] - 1U) + config->index_ne[1] &&
                (config->index_ne[1] == 1U || memory_stride_fits(config->index_nb[1])) &&
                group_src_bytes <= 16384U && per_group + 192U <= GetRowsLayout::kWorkerBytes) {
                const uint64_t max_batch = (GetRowsLayout::kWorkerBytes - 192U) / per_group;
                const uint64_t group_begin = total_groups * task / tasks;
                const uint64_t group_end = total_groups * (task + 1) / tasks;
                const uint32_t src_stride = config->source_ne[0];
                const uint32_t dst_stride = config->index_ne[0];
                const bool i32_idx = config->index_type == kDayanDataTypeI32;
                const bool u32_row = source_row_bytes == sizeof(uint32_t);
                for (uint64_t group = group_begin; group < group_end;) {
                    const uint32_t index1 = (uint32_t) (group % config->index_ne[1]);
                    const uint32_t index2 = (uint32_t) (group / config->index_ne[1]);
                    uint64_t batch = group_end - group;
                    if (batch > max_batch) { batch = max_batch; }
                    const uint64_t dim1_rem = config->index_ne[1] - index1;
                    if (batch > dim1_rem) { batch = dim1_rem; }

                    const uint64_t src_uram = uram;
                    const uint64_t idx_uram = align_up(src_uram + batch * group_src_bytes, 64);
                    const uint64_t dst_uram = align_up(idx_uram + batch * group_idx_bytes, 64);

                    const uint64_t src_base_row =
                        (uint64_t) config->source_ne[0] * (index1 + (uint64_t) config->source_ne[1] * index2);
                    memory_load_bytes(src_uram, (const char *) source + src_base_row * source_row_bytes,
                                      batch * group_src_bytes);

                    const char * idx_dram = (const char *) indices +
                                            (uint64_t) index1 * config->index_nb[1] +
                                            (uint64_t) index2 * config->index_nb[2];
                    if (batch == 1 || config->index_nb[1] == group_idx_bytes) {
                        memory_load_bytes(idx_uram, idx_dram, batch * group_idx_bytes);
                    } else {
                        const uint64_t whole = group_idx_bytes / 64U;
                        const uint32_t tail = (uint32_t) (group_idx_bytes % 64U);
                        if (whole != 0U) {
                            configure_memory_lsu_3d<1>((uint32_t) whole, 64, 64,
                                                       (uint32_t) batch, config->index_nb[1], group_idx_bytes,
                                                       1, 0, 0, 64, 64);
                            __tx_lsu_dma_d2u<1>((long) idx_uram, (long) idx_dram);
                        }
                        if (tail != 0U) {
                            configure_memory_lsu<1>((uint32_t) batch, config->index_nb[1], group_idx_bytes,
                                                    tail, tail);
                            __tx_lsu_dma_d2u<1>((long) (idx_uram + whole * 64U),
                                                (long) (idx_dram + whole * 64U));
                        }
                        dayan_wait_lsu();
                    }

                    if (u32_row) {
                        if (i32_idx) {
                            get_rows_gather_uram<uint32_t, int32_t>(src_uram, idx_uram, dst_uram,
                                                                    batch, src_stride, dst_stride);
                        } else {
                            get_rows_gather_uram<uint32_t, int64_t>(src_uram, idx_uram, dst_uram,
                                                                    batch, src_stride, dst_stride);
                        }
                    } else {
                        if (i32_idx) {
                            get_rows_gather_uram<uint16_t, int32_t>(src_uram, idx_uram, dst_uram,
                                                                    batch, src_stride, dst_stride);
                        } else {
                            get_rows_gather_uram<uint16_t, int64_t>(src_uram, idx_uram, dst_uram,
                                                                    batch, src_stride, dst_stride);
                        }
                    }

                    __asm__ volatile("" ::: "memory");
                    memory_store_bytes((char *) output + group * group_dst_bytes, dst_uram, batch * group_dst_bytes);
                    group += batch;
                }
                return;
            }
        }
        bool issued = false;
        const uint64_t end = (uint64_t) config->rows * (task + 1) / tasks;
        for (uint64_t row = (uint64_t) config->rows * task / tasks; row < end;) {
            const uint64_t source_index = get_rows_source_row(config, indices, row, index_uram, first_index, index_count);
            uint64_t rows = 1;
            while (row + rows < end && get_rows_source_row(config, indices, row + rows, index_uram, first_index, index_count) == source_index + rows) {
                ++rows;
            }
            issued = memory_issue_linear_copy(output_address + (uint64_t) row * output_row_bytes,
                                              source_address + source_index * source_row_bytes, rows * source_row_bytes) ||
                     issued;
            row += rows;
        }
        if (issued) {
            dayan_wait_lsu();
        }
        return;
    }
    if (config->source_type == config->destination_type) {
        DAYAN_PARAMS_ERROR();
    }

    ggml_dayan_vec_detail::configure_f32_iterators();
    const uint64_t total = (uint64_t) config->rows * config->row_elements;
    const uint64_t per_task = align_up((total + tasks - 1) / tasks, 128);
    const uint32_t tile = per_task < GetRowsLayout::kTileElements ? per_task : GetRowsLayout::kTileElements;
    for (uint64_t first = (uint64_t) task * tile; first < total; first += (uint64_t) tasks * tile) {
        const uint32_t elements = total - first < tile ? total - first : tile;
        for (uint32_t loaded = 0; loaded < elements;) {
            const uint64_t position = first + loaded;
            const uint32_t row = position / config->row_elements, column = position % config->row_elements;
            const uint64_t source_index = get_rows_source_row(config, indices, row, index_uram, first_index, index_count);
            uint32_t span = min_int(config->row_elements - column, elements - loaded);
            while (span < elements - loaded) {
                const uint32_t next_row = (position + span) / config->row_elements;
                const uint64_t next_source = get_rows_source_row(config, indices, next_row, index_uram, first_index, index_count);
                if (next_source * config->row_elements != source_index * config->row_elements + column + span) { break; }
                span += min_int(config->row_elements, elements - loaded - span);
            }
            memory_load_bytes(uram + GetRowsLayout::kLowp + (uint64_t) loaded * sizeof(uint16_t),
                              (const char *) source + source_index * source_row_bytes + (uint64_t) column * sizeof(uint16_t),
                              (uint64_t) span * sizeof(uint16_t));
            loaded += span;
        }
        if (config->source_type == kDayanDataTypeBF16) {
            ggml_dayan_vec_detail::issue_lowp_to_f32<__tx_vec_cvt_fp32_bf16<0, 0, 0>>(uram, uram + GetRowsLayout::kLowp, elements);
        } else {
            ggml_dayan_vec_detail::issue_lowp_to_f32<__tx_vec_cvt_fp32_fp16<0, 0, 0>>(uram, uram + GetRowsLayout::kLowp, elements);
        }
        memory_store_bytes((float *) output + first, uram, (uint64_t) elements * sizeof(float));
    }
}

static inline int run_get_rows(const DayanRowsConfig * config, const void * source, const void * indices, void * output, const NativeContext & context = {}) {
    memory_validate(config);
    const uint64_t total = (uint64_t) config->rows * config->row_elements;
    const uint64_t units = config->source_type == config->destination_type ? config->rows :
                           (total + GetRowsLayout::kTileElements - 1) / GetRowsLayout::kTileElements;
    if (native_dispatch(context, {total, units, GetRowsLayout::kWorkerBytes}, [&](const NativeContext & worker) {
            run_get_rows(config, source, indices, output, worker);
        })) { return 0; }
    GetRowsWorkerArgs args = {config, source, indices, output, context.uram, context.task, context.tasks};
    get_rows_worker(&args);
    return 0;
}

// Indices run_set_rows fetches with one transfer.
enum : uint32_t { kSetRowsIndexCount = 64 };
static_assert(kSetRowsIndexCount * sizeof(int64_t) <= NormalizationLayout::kFloatBytes,
              "SET_ROWS indices exceed their URAM area");

static inline uint64_t set_rows_index(uint64_t uram, uint32_t position, uint32_t type) {
    const int64_t value = type == kDayanDataTypeI32 ? ((const int32_t *) (uintptr_t) uram)[position] :
                                                      ((const int64_t *) (uintptr_t) uram)[position];
    if (value < 0) {
        DAYAN_PARAMS_ERROR();
    }
    return (uint64_t) value;
}

static inline void run_set_rows(const DayanRowsConfig * config,
                                const float *           source,
                                const void *            indices,
                                void *                  destination, const NativeContext & context = {}) {
    if (!config) { DAYAN_PARAMS_ERROR(); }
    if (native_dispatch(context, {(uint64_t) config->row_elements * config->rows, (uint64_t) config->rows * memory_tile_count(config->row_elements), 256U * 1024U}, [&](const NativeContext & worker) {
            run_set_rows(config, source, indices, destination, worker);
        })) { return; }

    memory_validate(config, context);
    if (source == nullptr || indices == nullptr || destination == nullptr || config->row_elements == 0 ||
        config->rows == 0 || config->source_type != kDayanDataTypeF32 ||
        (config->destination_type != kDayanDataTypeF32 && config->destination_type != kDayanDataTypeBF16 &&
         config->destination_type != kDayanDataTypeF16)) {
        DAYAN_PARAMS_ERROR();
    }

    if (config->index_type != kDayanDataTypeI32 && config->index_type != kDayanDataTypeI64) {
        DAYAN_PARAMS_ERROR();
    }

    configure_normalization_lsu();
    const uint64_t uram       = native_uram(context);
    const uint64_t input_uram = uram + NormalizationLayout::kInput;
    const uint64_t out_uram   = config->destination_type == kDayanDataTypeF32 ? uram + NormalizationLayout::kValue :
                                                                                uram + NormalizationLayout::kLowp;
    // The load, the conversion and the store use kInput, kValue and kLowp only, so the
    // indices can stay in kAux while the rows they select are moved.
    const uint64_t index_uram        = uram + NormalizationLayout::kAux;
    const uint32_t index_bytes       = memory_type_bytes(config->index_type);
    const uint32_t destination_bytes = memory_type_bytes(config->destination_type);
    const uint64_t row_bytes         = (uint64_t) config->row_elements * destination_bytes;
    const uint64_t source_row_bytes  = (uint64_t) config->row_elements * sizeof(float);
    const uint64_t destination_stride = config->destination_row_stride;
    if (config->source_row_stride < source_row_bytes || config->source_row_stride % sizeof(float) != 0 ||
        destination_stride < row_bytes || destination_stride % destination_bytes != 0 ||
        (destination_stride != row_bytes && (config->destination_ne[1] != 1 || config->destination_ne[2] != 1))) {
        DAYAN_PARAMS_ERROR();
    }
    const uint32_t task              = dayan_native_task_id(context);
    const uint32_t tasks             = dayan_native_task_count(context);
    // Each worker takes one range of rows.  Neighbouring rows usually go to neighbouring
    // destination rows (a KV cache write), and a range keeps them together.
    const uint32_t end = (uint32_t) ((uint64_t) config->rows * (task + 1) / tasks);
    for (uint32_t row = (uint32_t) ((uint64_t) config->rows * task / tasks); row < end;) {
        const uint32_t source1 = row % config->source_ne[0];
        const uint32_t source2 = row / config->source_ne[0] % config->source_ne[1];
        const uint32_t source3 = row / config->source_ne[0] / config->source_ne[1];
        const char * index_address = (const char *) indices + source1 * config->index_nb[0] +
                                     (source2 % config->index_ne[1]) * config->index_nb[1] +
                                     (source3 % config->index_ne[2]) * config->index_nb[2];
        const uint64_t base    = (uint64_t) config->destination_ne[0] *
                                 (source2 + (uint64_t) config->destination_ne[1] * source3);
        // Up to the end of this source_ne[0] group the rows read consecutive indices and
        // add the same base to them: fetch those indices with one transfer.
        uint32_t count = config->source_ne[0] - source1;
        count          = min_int((int) count, (int) (end - row));
        count          = min_int((int) count, (int) kSetRowsIndexCount);
        if (config->index_nb[0] == index_bytes) {
            memory_load_bytes(index_uram, index_address, (uint64_t) count * index_bytes);
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                memory_load_bytes(index_uram + i * index_bytes, index_address + i * config->index_nb[0], index_bytes);
            }
        }
        for (uint32_t done = 0; done < count;) {
            const uint64_t selected = set_rows_index(index_uram, done, config->index_type);
            if (selected >= config->destination_ne[0] || selected + base >= config->destination_rows) {
                DAYAN_PARAMS_ERROR();
            }
            // Merge rows only when both source and destination use compact rows.
            uint32_t run = 1;
            while (config->source_row_stride == source_row_bytes && destination_stride == row_bytes && done + run < count) {
                const uint64_t next = set_rows_index(index_uram, done + run, config->index_type);
                if (next != selected + run || next >= config->destination_ne[0] ||
                    next + base >= config->destination_rows) {
                    break;
                }
                ++run;
            }
            const float * source_run = (const float *) ((const char *) source +
                                       (source1 + done) * config->source_row_stride +
                                       source2 * config->source_batch_stride[0] + source3 * config->source_batch_stride[1]);
            char * destination_run = (char *) destination + (selected + base) * destination_stride;
            const uint64_t total           = (uint64_t) run * config->row_elements;
            for (uint64_t offset = 0; offset < total; offset += NormalizationLayout::kTileElements) {
                const uint32_t elements = total - offset < NormalizationLayout::kTileElements ?
                                              (uint32_t) (total - offset) :
                                              (uint32_t) NormalizationLayout::kTileElements;
                normalization_load(input_uram, source_run + offset, elements, context);
                memory_convert_from_f32(out_uram, input_uram, elements, config->destination_type);
                memory_store(destination_run + offset * destination_bytes, out_uram, elements,
                             config->destination_type);
            }
            done += run;
        }
        row += count;
    }
}

static inline void run_copy(const DayanCopyConfig * config, const void * source, void * destination, const NativeContext & context = {}) {
    if (!config) { DAYAN_PARAMS_ERROR(); }
    if (native_dispatch(context, {config->elements, config->source_type == config->destination_type ? 1 : (config->elements + 8191) / 8192, 256U * 1024U}, [&](const NativeContext & worker) {
            run_copy(config, source, destination, worker);
        })) { return; }

    memory_validate(config, context);
    const bool float_copy =
        (config->source_type == kDayanDataTypeF32 || config->source_type == kDayanDataTypeBF16 ||
         config->source_type == kDayanDataTypeF16) &&
        (config->destination_type == kDayanDataTypeF32 || config->destination_type == kDayanDataTypeBF16 ||
         config->destination_type == kDayanDataTypeF16);
    const bool i32_copy =
        (config->source_type == kDayanDataTypeI32 &&
         (config->destination_type == kDayanDataTypeI32 || config->destination_type == kDayanDataTypeF32)) ||
        (config->source_type == kDayanDataTypeF32 && config->destination_type == kDayanDataTypeI32);
    if (source == nullptr || destination == nullptr || config->elements == 0 || (!float_copy && !i32_copy)) {
        DAYAN_PARAMS_ERROR();
    }
    uint64_t source_elements = 1;
    for (uint32_t dimension = 0; dimension < 4; ++dimension) {
        if (config->source_ne[dimension] == 0 || config->source_nb[dimension] == 0) {
            DAYAN_PARAMS_ERROR();
        }
        source_elements *= config->source_ne[dimension];
    }
    if (source_elements != config->elements) {
        DAYAN_PARAMS_ERROR();
    }
    const uint32_t source_bytes        = memory_type_bytes(config->source_type);
    const uint32_t destination_bytes   = memory_type_bytes(config->destination_type);
    const uint32_t task                = dayan_native_task_id(context);
    const uint32_t tasks               = dayan_native_task_count(context);
    const uint64_t source_address      = (uint64_t) (uintptr_t) source;
    const uint64_t destination_address = (uint64_t) (uintptr_t) destination;
    uint64_t source_span = source_bytes;
    for (uint32_t dimension = 0; dimension < 4; ++dimension) {
        source_span += (uint64_t) (config->source_ne[dimension] - 1U) * config->source_nb[dimension];
    }
    // The destination is contiguous and holds elements * destination_bytes.  A cast from
    // F32 writes half of what it reads, so a destination that ends where the source begins
    // is only that far below it.
    const uint64_t destination_span = config->elements * destination_bytes;
    const bool disjoint = source_address < destination_address ? destination_address - source_address >= source_span :
                                                                   source_address - destination_address >= destination_span;
    if (config->source_type == config->destination_type && disjoint) {
        if (task != 0U) {
            return;
        }
        uint64_t destination_nb[4] = {
            destination_bytes,
            (uint64_t) config->source_ne[0] * destination_bytes,
            (uint64_t) config->source_ne[0] * config->source_ne[1] * destination_bytes,
            (uint64_t) config->source_ne[0] * config->source_ne[1] * config->source_ne[2] * destination_bytes,
        };
        const bool issued = memory_issue_tensor_copy(destination_address, source_address, config->source_ne,
                                                     config->source_nb, destination_nb, source_bytes, context);
        if (issued) {
            dayan_wait_lsu();
        }
        return;
    }

    if (config->destination_type == kDayanDataTypeF32 && config->source_type == kDayanDataTypeBF16) {
        memory_copy_lowp_to_f32<__tx_vec_cvt_fp32_bf16<0, 0, 0>>(config, source, (float *) destination, context);
        return;
    }
    if (config->destination_type == kDayanDataTypeF32 && config->source_type == kDayanDataTypeF16) {
        memory_copy_lowp_to_f32<__tx_vec_cvt_fp32_fp16<0, 0, 0>>(config, source, (float *) destination, context);
        return;
    }

    if (disjoint && config->source_type == kDayanDataTypeF32 && config->destination_type != kDayanDataTypeF32 &&
        config->source_nb[0] == sizeof(float) && config->source_ne[0] % Constants::kVecLanes == 0 &&
        config->source_ne[0] <= GetRowsLayout::kTileElements && memory_stride_fits(config->source_nb[1])) {
        const uint64_t width = config->source_ne[0];
        const uint64_t row_bytes = width * sizeof(float);
        const uint64_t tile_rows = GetRowsLayout::kTileElements / width;
        const uint64_t row_tiles = (config->source_ne[1] + tile_rows - 1) / tile_rows;
        const uint64_t work_items = row_tiles * config->source_ne[2] * config->source_ne[3];
        const uint64_t uram = native_uram(context);
        const uint64_t packed = uram + GetRowsLayout::kLowp;
        for (uint64_t work = task; work < work_items; work += tasks) {
            const uint64_t first_row = (work % row_tiles) * tile_rows;
            const uint64_t index2 = (work / row_tiles) % config->source_ne[2];
            const uint64_t index3 = work / (row_tiles * config->source_ne[2]);
            const uint64_t rows = config->source_ne[1] - first_row < tile_rows ? config->source_ne[1] - first_row : tile_rows;
            const uint64_t input = source_address + first_row * config->source_nb[1] + index2 * config->source_nb[2] + index3 * config->source_nb[3];
            const uint64_t output = destination_address + (first_row + (index2 + index3 * config->source_ne[2]) * config->source_ne[1]) * width * destination_bytes;
            configure_memory_lsu_3d<1>(row_bytes / 64, 64, 64, rows, config->source_nb[1], row_bytes, 1, 0, 0, 64, 64);
            __tx_lsu_dma_d2u<1>(uram, input);
            dayan_wait_lsu();
            memory_convert_from_f32(packed, uram, rows * width, config->destination_type);
            memory_store_bytes((void *) (uintptr_t) output, packed, rows * width * destination_bytes);
        }
        return;
    }

    configure_normalization_lsu();
    if (config->source_type != kDayanDataTypeF32) {
        ggml_dayan_vec_detail::configure_f32_iterators();
    }
    const uint64_t uram       = native_uram(context);
    const uint64_t input_uram = uram + NormalizationLayout::kInput;
    const uint64_t value_uram = uram + NormalizationLayout::kValue;
    const uint64_t out_uram =
        config->destination_type == kDayanDataTypeF32 ? value_uram : uram + NormalizationLayout::kLowp;
    const uint64_t source_rows = config->elements / config->source_ne[0];
    const uint64_t tiles       = memory_tile_count(config->source_ne[0]);
    const uint64_t work_items  = source_rows * tiles;
    for (uint64_t work = task; work < work_items; work += tasks) {
        const uint64_t row    = work / tiles;
        const uint32_t offset = (uint32_t) (work % tiles) * NormalizationLayout::kTileElements;
        uint64_t       index  = row;
        const uint32_t index1 = (uint32_t) (index % config->source_ne[1]);
        index /= config->source_ne[1];
        const uint32_t index2     = (uint32_t) (index % config->source_ne[2]);
        const uint32_t index3     = (uint32_t) (index / config->source_ne[2]);
        const char *   source_row = (const char *) source + (uint64_t) index1 * config->source_nb[1] +
                                    (uint64_t) index2 * config->source_nb[2] + (uint64_t) index3 * config->source_nb[3];
        const uint64_t output_row = row * config->source_ne[0];
        const uint32_t elements = min_int((int) (config->source_ne[0] - offset),
                                          (int) NormalizationLayout::kTileElements);
        const uint64_t output_offset = output_row + offset;
        if (config->source_type == config->destination_type) {
            if (config->source_nb[0] == source_bytes) {
                memory_load(input_uram, source_row + (uint64_t) offset * source_bytes, elements,
                            config->source_type);
            } else {
                configure_memory_lsu<1>(elements, config->source_nb[0], source_bytes, source_bytes, source_bytes);
                __tx_lsu_dma_d2u<1>((long) input_uram,
                                    (long) (source_row + (uint64_t) offset * config->source_nb[0]));
                dayan_wait_lsu();
            }
            memory_store((char *) destination + output_offset * destination_bytes, input_uram, elements,
                         config->destination_type);
            continue;
        }
        if (config->source_nb[0] == source_bytes) {
            memory_load_f32(value_uram, source_row + (uint64_t) offset * source_bytes, elements,
                            config->source_type, context);
        } else {
            const uint64_t staging = config->source_type == kDayanDataTypeF32 ? value_uram :
                                     config->source_type == kDayanDataTypeI32 ? input_uram : memory_lowp_staging(context);
            configure_memory_lsu<1>(elements, config->source_nb[0], source_bytes, source_bytes, source_bytes);
            __tx_lsu_dma_d2u<1>((long) staging,
                                (long) (source_row + (uint64_t) offset * config->source_nb[0]));
            dayan_wait_lsu();
            if (config->source_type == kDayanDataTypeBF16) {
                ggml_dayan_vec_detail::issue_lowp_to_f32<__tx_vec_cvt_fp32_bf16<0, 0, 0>>(
                    value_uram, staging, elements);
            } else if (config->source_type == kDayanDataTypeF16) {
                ggml_dayan_vec_detail::issue_lowp_to_f32<__tx_vec_cvt_fp32_fp16<0, 0, 0>>(
                    value_uram, staging, elements);
            } else if (config->source_type == kDayanDataTypeI32) {
                memory_convert_32bit<__tx_vec_cvt_fp32_int32<0, 0, 0>>(value_uram, staging, elements);
            }
        }
        memory_convert_from_f32(out_uram, value_uram, elements, config->destination_type);
        memory_store((char *) destination + output_offset * destination_bytes, out_uram, elements,
                     config->destination_type);
    }
}

static inline void run_repeat(const DayanRepeatConfig * config, const void * source, void * output, const NativeContext & context = {}) {
    memory_validate(config, context);
    if (source == nullptr || output == nullptr ||
        (config->type != kDayanDataTypeF32 && config->type != kDayanDataTypeBF16 &&
         config->type != kDayanDataTypeF16)) {
        DAYAN_PARAMS_ERROR();
    }
    for (uint32_t dimension = 0; dimension < 4; ++dimension) {
        if (config->source_ne[dimension] == 0 || config->output_ne[dimension] == 0 ||
            config->output_ne[dimension] % config->source_ne[dimension] != 0) {
            DAYAN_PARAMS_ERROR();
        }
    }

    if (dayan_native_task_id(context) != 0U) {
        return;
    }

    const uint64_t type_bytes = memory_type_bytes(config->type);
    uint64_t source_stride     = (uint64_t) config->source_ne[0] * type_bytes;
    uint64_t output_stride     = (uint64_t) config->output_ne[0] * type_bytes;
    MemoryCopyDimension dimensions[7] = {
        { config->output_ne[0] / config->source_ne[0], 0, source_stride },
        { config->source_ne[1], source_stride, output_stride },
        { config->output_ne[1] / config->source_ne[1], 0, (uint64_t) config->source_ne[1] * output_stride },
        {},
        {},
        {},
        {},
    };
    source_stride *= config->source_ne[1];
    output_stride *= config->output_ne[1];
    dimensions[3] = { config->source_ne[2], source_stride, output_stride };
    dimensions[4] = { config->output_ne[2] / config->source_ne[2], 0,
                      (uint64_t) config->source_ne[2] * output_stride };
    source_stride *= config->source_ne[2];
    output_stride *= config->output_ne[2];
    dimensions[5] = { config->source_ne[3], source_stride, output_stride };
    dimensions[6] = { config->output_ne[3] / config->source_ne[3], 0,
                      (uint64_t) config->source_ne[3] * output_stride };

    memory_issue_copy_dimensions(reinterpret_cast<uint64_t>(output), reinterpret_cast<uint64_t>(source),
                                 (uint64_t) config->source_ne[0] * type_bytes, dimensions, 7);
    dayan_wait_lsu();
}

static inline uint64_t memory_strided_offset(const uint64_t nb[4], const uint32_t indices[4]) {
    return (uint64_t) indices[0] * nb[0] + (uint64_t) indices[1] * nb[1] + (uint64_t) indices[2] * nb[2] +
           (uint64_t) indices[3] * nb[3];
}

static inline void run_concat(const DayanConcatConfig * config, const void * left, const void * right, void * output, const NativeContext & context = {}) {
    memory_validate(config, context);
    if (left == nullptr || right == nullptr || output == nullptr || config->axis >= 4 ||
        (config->type != kDayanDataTypeF32 && config->type != kDayanDataTypeBF16 &&
         config->type != kDayanDataTypeF16 && config->type != kDayanDataTypeI32)) {
        DAYAN_PARAMS_ERROR();
    }
    for (uint32_t dimension = 0; dimension < 4; ++dimension) {
        if (config->left_ne[dimension] == 0 || config->right_ne[dimension] == 0 || config->output_ne[dimension] == 0 ||
            (dimension == config->axis ?
                 config->output_ne[dimension] != config->left_ne[dimension] + config->right_ne[dimension] :
                 (config->output_ne[dimension] != config->left_ne[dimension] ||
                  config->output_ne[dimension] != config->right_ne[dimension]))) {
            DAYAN_PARAMS_ERROR();
        }
    }

    const uint32_t element_bytes = memory_type_bytes(config->type);
    const uint32_t task          = dayan_native_task_id(context);
    if (task != 0U) {
        return;
    }
    bool issued = memory_issue_tensor_copy(reinterpret_cast<uint64_t>(output), reinterpret_cast<uint64_t>(left),
                                           config->left_ne, config->left_nb, config->output_nb, element_bytes, context);
    const uint64_t right_offset = (uint64_t) config->left_ne[config->axis] * config->output_nb[config->axis];
    issued = memory_issue_tensor_copy(reinterpret_cast<uint64_t>(output) + right_offset,
                                      reinterpret_cast<uint64_t>(right), config->right_ne, config->right_nb,
                                      config->output_nb, element_bytes, context) ||
             issued;
    if (issued) {
        dayan_wait_lsu();
    }
}

}  // namespace ggml_dayan_matmul_detail

#endif
