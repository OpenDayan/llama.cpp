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

#include "ggml-dayan-memory.h"

#if defined(__DAYAN_DEVICE__)
namespace ggml_dayan_matmul_detail {

static void run_matmul_q8_0(const DayanMatmulConfig * config, const float * activation, const void * weight, float * output,
                            const NativeContext & context = {}) {
    using namespace ggml_dayan_vec_detail;
    constexpr uint32_t block = 32, packed = 34, max_k = 8192;
    constexpr uint32_t rows = 8, columns = 64, in_stride = 64, out_stride = columns * sizeof(float);
    constexpr uint32_t worker_bytes = 256U * 1024U;
    constexpr uint32_t scale_count = rows * (max_k / block);
    constexpr uint64_t a_quant_offset = 0;
    constexpr uint64_t a_scale_offset = a_quant_offset + scale_count * in_stride;
    constexpr uint64_t a_raw_offset = a_scale_offset + scale_count * sizeof(float);
    constexpr uint64_t cast_offset = a_raw_offset + max_k * sizeof(float);
    constexpr uint64_t half_offset = cast_offset + scale_count * sizeof(float);
    constexpr uint64_t b_raw_offset = half_offset + scale_count * sizeof(uint16_t);
    constexpr uint64_t b_quant_offset = b_raw_offset + columns * in_stride;
    constexpr uint64_t b_scale_offset = b_quant_offset + columns * in_stride;
    constexpr uint64_t dot_offset = b_scale_offset + 128 * sizeof(float);
    constexpr uint64_t sum_offset = dot_offset + rows * out_stride;
    static_assert(sum_offset + rows * out_stride <= worker_bytes, "Q8_0 matmul scratch exceeds URAM");

    if (!config || !activation || !weight || !output || !config->m || !config->n || !config->k ||
        config->k > max_k || config->k % block != 0 || config->a_stride != config->k * sizeof(float) ||
        config->bt_stride != config->k / block * packed || config->output_stride != config->n * sizeof(float) ||
        config->batch_ne2 || config->batch_ne3) {
        DAYAN_PARAMS_ERROR();
    }
    const uint64_t nt = (config->n + columns - 1) / columns;
    // The activation load uses LSU group 1.
    if (native_dispatch(context, {config->m * config->n, nt, worker_bytes, 2, 1, 1}, [&](const NativeContext & worker) {
            run_matmul_q8_0(config, activation, weight, output, worker);
        })) { return; }
    const uint64_t base = native_uram(context);
    if (!base || native_uram_size(context) < worker_bytes) { DAYAN_PARAMS_ERROR(); }
    const uint32_t task = dayan_native_task_id(context), tasks = dayan_native_task_count(context);
    if (task >= nt) { return; }
    const uint32_t blocks = config->k / block;
    auto * a_quant = (int8_t *) (uintptr_t) (base + a_quant_offset);
    auto * a_scales = (float *) (uintptr_t) (base + a_scale_offset);
    const auto * a_raw = (const float *) (uintptr_t) (base + a_raw_offset);
    const auto * b_raw = (const uint8_t *) (uintptr_t) (base + b_raw_offset);
    auto * b_quant = (int8_t *) (uintptr_t) (base + b_quant_offset);
    auto * b_half = (uint16_t *) (uintptr_t) (base + half_offset);
    const auto * b_scales = (const float *) (uintptr_t) (base + b_scale_offset);
    const auto * dots = (const float *) (uintptr_t) (base + dot_offset);
    auto * sums = (float *) (uintptr_t) (base + sum_offset);

    const uint64_t local_mask = Constants::kUramWindowStride - 1;
    __tx_mat_tcsr_write<MAT_ASTRIDE>(in_stride);
    __tx_mat_tcsr_write<MAT_BSTRIDE>(in_stride);
    __tx_mat_tcsr_write<MAT_CSTRIDE>(out_stride);
    __tx_mat_tcsr_write<MAT_ASWIZZLEMBS>(0);
    __tx_mat_tcsr_write<MAT_BSWIZZLEMBS>(0);
    __tx_mat_tcsr_write<MAT_CSWIZZLEMBS>(0);
    __tx_mat_tcsr_write<MAT_PERSISTENTMODE>(0);
    __tx_mat_tcsr_write<MAT_DATATYPE>(MAT_DATATYPE_PAIR(BaseNPUInstBuilder::DT_MATIN_S8, BaseNPUInstBuilder::DT_MATIN_S8));
    __tx_mat_tcsr_write<MAT_K>(block - 1);
    long checksum = 0;
    for (uint64_t row = 0; row < config->m; row += rows) {
        const uint32_t m = config->m - row < rows ? config->m - row : rows;
        __tx_mat_tcsr_write<MAT_M>(m - 1);
        for (uint32_t r = 0; r < m; ++r) {
            memory_load_bytes(base + a_raw_offset, activation + (row + r) * config->k, config->a_stride);
            for (uint32_t b = 0; b < blocks; ++b) {
                const float * x = a_raw + b * block;
                float amax = 0.0f;
                for (uint32_t i = 0; i < block; ++i) {
                    const float v = __builtin_fabsf(x[i]);
                    if (v > amax) { amax = v; }
                }
                const float d = amax / 127.0f;
                const float id = d ? 1.0f / d : 0.0f;
                const uint32_t index = b * rows + r;
                a_scales[index] = d;
                for (uint32_t i = 0; i < block; ++i) {
                    const float v = x[i] * id;
                    const int whole = (int) v;
                    const float frac = v - (float) whole;
                    a_quant[index * in_stride + i] = whole + (frac >= 0.5f) - (frac <= -0.5f);
                }
            }
        }
        convert_f32_to_lowp<BaseNPUInstBuilder::DT_FP16, 0>({base + a_scale_offset, 0}, {base + cast_offset, 0},
                                                           {base + half_offset, 0}, 1, blocks * rows);
        issue_lowp_to_f32<__tx_vec_cvt_fp32_fp16<0, 0, 0>>(base + a_scale_offset, base + half_offset, blocks * rows);
        for (uint64_t tile = task; tile < nt; tile += tasks) {
            const uint64_t column = tile * columns;
            const uint32_t n = config->n - column < columns ? config->n - column : columns;
            __tx_mat_tcsr_write<MAT_N>(n - 1);
            for (uint32_t b = 0; b < blocks; ++b) {
                set_lsu_matrix<0>(checksum, n, in_stride, config->bt_stride, in_stride);
                load_matrix<0>(packed, n, in_stride, n, base + b_raw_offset,
                               (uintptr_t) weight + column * config->bt_stride + b * packed);
                dayan_wait_lsu();
                for (uint32_t c = 0; c < n; ++c) {
                    const uint8_t * w = b_raw + c * in_stride;
                    b_half[c] = w[0] | (uint16_t) w[1] << 8;
                    for (uint32_t i = 0; i < block; ++i) { b_quant[c * in_stride + i] = (int8_t) w[2 + i]; }
                }
                issue_lowp_to_f32<__tx_vec_cvt_fp32_fp16<0, 0, 0>>(base + b_scale_offset, base + half_offset, n);
                __tx_mat_mm<0>((base + dot_offset) & local_mask,
                              (base + a_quant_offset + b * rows * in_stride) & local_mask, (base + b_quant_offset) & local_mask);
                dayan_wait_mat();
                for (uint32_t r = 0; r < m; ++r) {
                    const float d = a_scales[b * rows + r];
                    for (uint32_t c = 0; c < n; ++c) {
                        const uint32_t index = r * columns + c;
                        const float value = (d * b_scales[c]) * dots[index];
                        sums[index] = b == 0 ? value : sums[index] + value;
                    }
                }
            }
            set_lsu_matrix<0>(checksum, m, out_stride, out_stride, config->output_stride);
            store_matrix<0>(n * sizeof(float), m, out_stride, m, base + sum_offset,
                            (uintptr_t) output + row * config->output_stride + column * sizeof(float));
            dayan_wait_lsu();
        }
    }
}

} // namespace ggml_dayan_matmul_detail
#endif
