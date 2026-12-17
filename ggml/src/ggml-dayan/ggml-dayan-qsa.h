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

static void run_qsa_score(const DayanQsaScoreConfig * config, const float * q, const float * k,
                          const float * weights, const uint16_t * mask, float * out) {
    using namespace ggml_dayan_vec_detail;
    constexpr uint32_t tile = 32;
    constexpr uint32_t dim = kDayanQsaHeadDim, heads = kDayanQsaHeads;
    constexpr uint32_t q_offset = tile * dim * sizeof(float);
    constexpr uint32_t w_offset = q_offset + heads * dim * sizeof(float);
    constexpr uint32_t half_offset = w_offset + kVecBytes;
    constexpr uint32_t score_offset = half_offset + kVecBytes;
    static_assert(score_offset + 2 * kVecBytes <= kDayanQsaScoreUram, "QSA score scratch exceeds URAM");

    const uint64_t base = (uintptr_t) dayan_uram_base();
    const uint32_t task = dayan_task_id(DAYAN_TASK_X), tasks = dayan_task_dim(DAYAN_TASK_X);
    if (!config || !q || !k || !weights || !mask || !out || !config->pools || config->pools > kDayanSortMaxWidth ||
        !config->tokens || !tasks || task >= tasks || !base || dayan_uram_size() < kDayanQsaScoreUram) {
        DAYAN_PARAMS_ERROR();
    }
    const auto * keys = (const float *) (uintptr_t) base;
    const auto * queries = (const float *) (uintptr_t) (base + q_offset);
    const auto * w = (const float *) (uintptr_t) (base + w_offset);
    auto * scores = (float *) (uintptr_t) (base + score_offset);
    const uint32_t tiles = (config->pools + tile - 1) / tile;

    for (uint64_t work = task; work < (uint64_t) config->tokens * tiles; work += tasks) {
        const uint64_t token = work / tiles;
        const uint32_t first = (work % tiles) * tile;
        const uint32_t remaining = config->pools - first;
        const uint32_t count = remaining < tile ? remaining : tile;
        const uint64_t index = token * config->pools + first;
        memory_load_bytes(base + q_offset, q + token * heads * dim, heads * dim * sizeof(float));
        memory_load_bytes(base + w_offset, weights + token * heads, heads * sizeof(float));
        memory_load_bytes(base, k + first * dim, count * dim * sizeof(float));
        memory_load_bytes(base + half_offset, mask + index, count * sizeof(uint16_t));
        configure_f32_iterators();
        issue_lowp_to_f32<__tx_vec_cvt_fp32_fp16<0, 0, 0>>(base + score_offset, base + half_offset, count);

        for (uint32_t row = 0; row < count; ++row) {
            float score = 0.0f;
            for (uint32_t h = 0; h < heads; ++h) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < dim; ++d) {
                    dot += queries[h * dim + d] * keys[row * dim + d];
                }
                score += (dot > 0.0f ? dot : 0.0f) * w[h];
            }
            scores[row] = score + scores[row];
        }
        memory_store_bytes(out + index, base + score_offset, count * sizeof(float));
    }
}

static void run_qsa_mask(const DayanQsaMaskConfig * config, const void * keep, const int32_t * picks,
                         const float * score, const int32_t * blocks, const int32_t * tail, void * out) {
    constexpr uint32_t dst_offset = kDayanQsaMaxKv * sizeof(uint32_t);
    constexpr uint32_t block_offset = 2 * dst_offset;
    constexpr uint32_t score_offset = block_offset + kDayanSortMaxWidth * kDayanQsaBlock * sizeof(int32_t);
    constexpr uint32_t pick_offset = score_offset + kDayanSortMaxWidth * sizeof(float);
    constexpr uint32_t tail_offset = pick_offset + kDayanQsaMaxPicks * sizeof(int32_t);
    static_assert(tail_offset + 64 <= kDayanQsaMaskUram, "QSA mask scratch exceeds URAM");

    const uint64_t base = (uintptr_t) dayan_uram_base();
    const uint32_t task = dayan_task_id(DAYAN_TASK_X), tasks = dayan_task_dim(DAYAN_TASK_X);
    if (!config || !keep || !picks || !score || !blocks || !tail || !out || !config->tokens ||
        !config->cells || config->cells > kDayanQsaMaxKv || !config->pools || config->pools > kDayanSortMaxWidth ||
        !config->picks || config->picks > kDayanQsaMaxPicks || config->picks > config->pools ||
        (config->element_size != sizeof(uint16_t) && config->element_size != sizeof(uint32_t)) ||
        !tasks || task >= tasks || !base || dayan_uram_size() < kDayanQsaMaskUram) {
        DAYAN_PARAMS_ERROR();
    }
    if (task >= config->tokens) { return; }

    const auto * keep_bits = (const uint8_t *) (uintptr_t) base;
    auto * dst = (uint8_t *) (uintptr_t) (base + dst_offset);
    auto * out_bytes = (uint8_t *) (uintptr_t) out;
    const auto * block_ids = (const int32_t *) (uintptr_t) (base + block_offset);
    const auto * scores = (const float *) (uintptr_t) (base + score_offset);
    const auto * ids = (const int32_t *) (uintptr_t) (base + pick_offset);
    const auto * tail_ids = (const int32_t *) (uintptr_t) (base + tail_offset);
    memory_load_bytes(base, keep, config->cells * config->element_size);
    memory_load_bytes(base + block_offset, blocks, config->pools * kDayanQsaBlock * sizeof(int32_t));

    auto copy_cell = [&](int32_t j) {
        if ((uint32_t) j >= config->cells) { return; }
        if (config->element_size == sizeof(uint16_t)) {
            ((uint16_t *) dst)[j] = ((const uint16_t *) keep_bits)[j];
        } else {
            ((uint32_t *) dst)[j] = ((const uint32_t *) keep_bits)[j];
        }
    };
    for (uint64_t t = task; t < config->tokens; t += tasks) {
        memory_load_bytes(base + score_offset, score + t * config->pools, config->pools * sizeof(float));
        memory_load_bytes(base + pick_offset, picks + t * config->picks, config->picks * sizeof(int32_t));
        memory_load_bytes(base + tail_offset, tail + t * (kDayanQsaBlock - 1), (kDayanQsaBlock - 1) * sizeof(int32_t));
        for (uint32_t j = 0; j < config->cells; ++j) {
            if (config->element_size == sizeof(uint16_t)) {
                ((uint16_t *) dst)[j] = 0xfc00;
            } else {
                ((uint32_t *) dst)[j] = 0xff800000;
            }
        }
        for (uint32_t j = 0; j < config->picks; ++j) {
            const int32_t p = ids[j];
            if ((uint32_t) p >= config->pools || !(scores[p] > -__builtin_inff())) { continue; }
            for (uint32_t i = 0; i < kDayanQsaBlock; ++i) { copy_cell(block_ids[p * kDayanQsaBlock + i]); }
        }
        for (uint32_t i = 0; i < kDayanQsaBlock - 1; ++i) { copy_cell(tail_ids[i]); }
        memory_store_bytes(out_bytes + t * config->cells * config->element_size, base + dst_offset,
                           config->cells * config->element_size);
    }
}

} // namespace ggml_dayan_matmul_detail
#endif
