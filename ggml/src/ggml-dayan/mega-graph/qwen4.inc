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
// Keep the HC projections and the residual in the same launch as the shared MoE block.
#define MEGA_MOE_FFN_ONLY
#define MEGA_FFN_FUSED
MEGA_GRAPH_BEGIN(Qwen4HcFfnDecode, kDayanMegaQwen4HcFfnDecode, true, false)
#include "hc-mix.inc"
#include "moe-ffn.inc"
#include "hc-combine.inc"
MEGA_GRAPH_END()
#undef MEGA_FFN_FUSED
#define MEGA_MOE_SUM
MEGA_GRAPH_BEGIN(Qwen4HcFfnSum, kDayanMegaQwen4HcFfnSum, true, false)
#include "hc-mix.inc"
#include "moe-ffn.inc"
#include "hc-combine.inc"
MEGA_GRAPH_END()
#undef MEGA_MOE_SUM
#undef MEGA_MOE_FFN_ONLY

// Prefer split convolution for both decode and prefill. Keep explicit state updates for other layouts.
#define MEGA_QKVZ
MEGA_GRAPH_BEGIN(Qwen4LinearDecode, kDayanMegaQwen4LinearDecode, false, true)
#include "hc-mix.inc"
MEGA_STEP(input_copy, copy, copy, 1, required,
          pack(copy, at(input_copy)))
MEGA_STEP(qkvz, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(qkvz).nodes[0], at(qkvz).nodes[0]))
MEGA_STEP(conv, ssm_conv_silu, ssm_conv_split, 1, required,
          pack(ssm_conv, at(conv), true))
#include "linear.inc"
#include "hc-combine.inc"
MEGA_GRAPH_END()
MEGA_GRAPH_BEGIN(Qwen4LinearPrefill, kDayanMegaQwen4LinearPrefill, false, true)
#include "hc-mix.inc"
MEGA_STEP(input_copy, copy, copy, 1, required,
          pack(copy, at(input_copy)))
MEGA_STEP(qkvz, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(qkvz).nodes[0], at(qkvz).nodes[0]))
MEGA_STEP(history, concat, concat, 1, required,
          pack(concat, at(history)))
MEGA_STEP(update, copy, copy, 1, required,
          pack(copy, at(update)))
MEGA_STEP(conv, ssm_conv_silu, ssm_conv, 1, required,
          pack(ssm_conv, at(conv), false))
#include "linear.inc"
#include "hc-combine.inc"
MEGA_GRAPH_END()
#undef MEGA_QKVZ

// Update raw and pooled index keys even when all pools fit in top-k.
#define MEGA_QSA
MEGA_GRAPH_BEGIN(Qwen4Qsa, kDayanMegaQwen4Qsa, false, false)
#include "hc-mix.inc"
MEGA_STEP(input_copy, copy, copy, 1, required,
          pack(copy, at(input_copy)))
MEGA_STEP(index_k, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(index_k).nodes[0], at(index_k).nodes[0]))
MEGA_STEP(packed_k, concat, concat, 1, required,
          pack(concat, at(packed_k)))
MEGA_STEP(store_raw, set_rows, set_rows, 1, required,
          pack(rows, at(store_raw), true))
MEGA_STEP(blocks, get_rows, get_rows, 1, required,
          pack(rows, at(blocks), false))
MEGA_STEP(raw, copy, copy, 1, required,
          pack(copy, at(raw)))
MEGA_STEP(first, copy, copy, 1, required,
          pack(copy, at(first)))
MEGA_STEP(sum1, elementwise_add, add, 1, required,
          pack(binary, at(sum1)))
MEGA_STEP(sum2, elementwise_add, add, 1, required,
          pack(binary, at(sum2)))
MEGA_STEP(sum3, elementwise_add, add, 1, required,
          pack(binary, at(sum3)))
MEGA_STEP(mean, scale, scale, 1, required,
          pack(scale, at(mean)))
MEGA_STEP(pool_norm, norm_pipeline, norm_pipeline, 1, required,
          pack(norm, at(pool_norm), false))
MEGA_STEP(pool_rope, rope, rope, 1, required,
          pack(rope, at(pool_rope)))
MEGA_STEP(store_pooled, set_rows, set_rows, 1, required,
          pack(rows, at(store_pooled), true))
#include "full.inc"
#include "hc-combine.inc"
MEGA_GRAPH_END()
#undef MEGA_QSA

// Initial state moves can split the prefill prefix. Rejoin at Q/K normalization.
#define MEGA_QKVZ
MEGA_GRAPH_BEGIN(Qwen4LinearTail, kDayanMegaQwen4LinearTail, false, true)
#include "linear.inc"
#include "hc-combine.inc"
MEGA_GRAPH_END()
#undef MEGA_QKVZ

// The head and split subgraphs can still use the HC steps independently.
MEGA_GRAPH_BEGIN(Qwen4HcMix, kDayanMegaQwen4HcMix, false, false)
#include "hc-mix.inc"
MEGA_GRAPH_END()
MEGA_GRAPH_BEGIN(Qwen4HcCombine, kDayanMegaQwen4HcCombine, false, false)
#include "hc-combine.inc"
MEGA_GRAPH_END()
