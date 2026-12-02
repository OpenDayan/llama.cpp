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
// One Qwen2 layer: RMS norm, Q/K/V projections with bias, RoPE, KV store, attention, output
// projection, FFN norm, SwiGLU FFN, and the residual that the next layer's norm slot carries.
// The two projections after Q are K and V in graph order; RoPE follows the second of them.
MEGA_STEP(norm0, norm_pipeline, norm_pipeline, 1, required,
          pack(norm, at(norm0), ctx.residual_pending))
MEGA_STEP(q, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(q).nodes[0], at(q).nodes[0]))
MEGA_STEP(q_bias, elementwise_add, add, 1, required,
          pack(binary, at(q_bias)))
MEGA_STEP(q_rope, rope, rope, 1, required,
          pack(rope, at(q_rope)))
MEGA_STEP(kv0, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(kv0).nodes[0], at(kv0).nodes[0]))
MEGA_STEP(kv0_bias, elementwise_add, add, 1, required,
          pack(binary, at(kv0_bias)))
MEGA_STEP(kv1, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(kv1).nodes[0], at(kv1).nodes[0]))
MEGA_STEP(kv1_bias, elementwise_add, add, 1, required,
          pack(binary, at(kv1_bias)))
MEGA_STEP(k_rope, rope, rope, 1, required,
          pack(rope, at(k_rope)))
MEGA_STEP(set_k, set_rows, set_rows, 0, required,
          pack(rows, at(set_k), true))
MEGA_STEP(set_v, set_rows, set_rows, 1, required,
          pack(rows, at(set_v), true))
MEGA_STEP(q_copy, copy, copy, 1, required,
          pack(copy, at(q_copy)))
MEGA_STEP(attention, flash_attention, flash_attention_fp16, 1, required,
          pack(flash_attention, at(attention)))
MEGA_STEP(cont, copy, copy, 1, required,
          pack(copy, at(cont)))
MEGA_STEP(out, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(out).nodes[0], at(out).nodes[0]))
MEGA_STEP(ffn_norm, norm_pipeline, norm_pipeline, 1, required,
          pack(norm, at(ffn_norm), true))
#ifdef MEGA_FFN_FUSED
MEGA_STEP(ffn, mul_mat_swiglu, ffn_decode, 1, required,
          pack(ffn, at(ffn), at(down), nullptr, nullptr))
MEGA_STEP(down, mul_mat, noop, 0, required,
          pack(noop, 0))
#else
MEGA_STEP(ffn, mul_mat_swiglu, matmul_swiglu_bf16, 1, required,
          pack(bf16_swiglu, at(ffn)))
MEGA_STEP(down, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(down).nodes[0], at(down).nodes[0]))
#endif
MEGA_STEP(residual, norm_pipeline, residual_add, 0, borrow,
          pack(residual, at(residual), GGML_TYPE_F32))
