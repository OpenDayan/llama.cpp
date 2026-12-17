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
#ifndef MEGA_MOE_FFN_ONLY
MEGA_STEP(ffn_norm, norm_pipeline, norm_pipeline, 1, required,
          pack(norm, at(ffn_norm), true))
#endif
MEGA_STEP(router, mul_mat, matmul_tf32, 1, required,
          pack(tf32, at(router)))
MEGA_STEP(probs, softmax, softmax, 1, required,
          pack(routing, at(probs)))
MEGA_STEP(sort, argsort, moe_sort, 1, required,
          pack(moe_sort, at(sort), at(experts).nodes[0]->src[2], ctx.workspace, ctx.workspace_bytes))
MEGA_STEP(weights, get_rows, get_rows, 1, required,
          pack(rows, at(weights), false))
MEGA_STEP(sum, sum_rows, sum_rows, 1, required,
          pack(routing, at(sum)))
MEGA_STEP(clamp_weights, clamp, clamp, 1, required,
          pack(routing, at(clamp_weights)))
MEGA_STEP(divide_weights, elementwise_div, divide, 1, required,
          pack(binary, at(divide_weights)))
MEGA_STEP(ffn_quant, copy, quantize_mxfp4, 1, required,
          pack(quantize, at(ffn_quant)))
#ifdef MEGA_FFN_FUSED
MEGA_STEP(experts, mul_mat_id_swiglu, ffn_decode, 1, required,
          pack(ffn, at(experts), at(experts_down), &at(weighted), &at(expert_add6)))
MEGA_STEP(experts_down, mul_mat_id, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(weighted, elementwise_mul, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add0, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add1, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add2, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add3, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add4, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add5, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add6, elementwise_add, noop, 0, required,
          pack(noop, 0))
#else
MEGA_STEP(experts, mul_mat_id_swiglu, matmul_id_mxfp4, 1, required,
          pack(matmul, at(experts).nodes[0], at(experts).nodes[1], at(experts).nodes[3], 2, ctx.workspace, ctx.workspace_bytes))
MEGA_STEP(experts_down, mul_mat_id, matmul_id_mxfp4, 1, required,
          pack(matmul, at(experts_down).nodes[0], nullptr, at(experts_down).nodes[0], 0, ctx.workspace, ctx.workspace_bytes))
#ifdef MEGA_MOE_SUM
MEGA_STEP(weighted, elementwise_mul, weighted_sum, 1, required,
          pack(weighted_sum, at(weighted), at(expert_add6)))
MEGA_STEP(expert_add0, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add1, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add2, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add3, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add4, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add5, elementwise_add, noop, 0, required,
          pack(noop, 0))
MEGA_STEP(expert_add6, elementwise_add, noop, 0, required,
          pack(noop, 0))
#else
MEGA_STEP(weighted, elementwise_mul, multiply, 1, required,
          pack(binary, at(weighted)))
MEGA_STEP(expert_add0, elementwise_add, add, 1, required,
          pack(binary, at(expert_add0)))
MEGA_STEP(expert_add1, elementwise_add, add, 1, required,
          pack(binary, at(expert_add1)))
MEGA_STEP(expert_add2, elementwise_add, add, 1, required,
          pack(binary, at(expert_add2)))
MEGA_STEP(expert_add3, elementwise_add, add, 1, required,
          pack(binary, at(expert_add3)))
MEGA_STEP(expert_add4, elementwise_add, add, 1, required,
          pack(binary, at(expert_add4)))
MEGA_STEP(expert_add5, elementwise_add, add, 1, required,
          pack(binary, at(expert_add5)))
MEGA_STEP(expert_add6, elementwise_add, add, 1, required,
          pack(binary, at(expert_add6)))
#endif
#endif
MEGA_STEP(shared_copy, copy, copy, 1, required,
          pack(copy, at(shared_copy)))
#ifdef MEGA_FFN_FUSED
MEGA_STEP(shared_ffn, mul_mat_swiglu, ffn_decode, 1, required,
          pack(ffn, at(shared_ffn), at(shared_down), nullptr, nullptr))
MEGA_STEP(shared_down, mul_mat, noop, 0, required,
          pack(noop, 0))
#else
MEGA_STEP(shared_ffn, mul_mat_swiglu, matmul_swiglu_bf16, 1, required,
          pack(bf16_swiglu, at(shared_ffn)))
MEGA_STEP(shared_down, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(shared_down).nodes[0], at(shared_down).nodes[0]))
#endif
MEGA_STEP(shared_router, mul_mat, matmul_tf32, 1, required,
          pack(tf32, at(shared_router)))
MEGA_STEP(shared_sigmoid, sigmoid, sigmoid, 1, required,
          pack(unary, at(shared_sigmoid)))
MEGA_STEP(shared_gate, elementwise_mul, multiply, 1, required,
          pack(binary, at(shared_gate)))
MEGA_STEP(combine, residual_add, add, 1, required,
          pack(binary, at(combine)))
#ifndef MEGA_MOE_FFN_ONLY
MEGA_STEP(residual, norm_pipeline, residual_add, 0, borrow,
          pack(residual, at(residual), GGML_TYPE_F32))
#endif
