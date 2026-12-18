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
MEGA_STEP(hc_rms, rms_norm, rms_norm, 1, required,
          pack(rms_norm, at(hc_rms)))
MEGA_STEP(hc_gamma, elementwise_mul, multiply, 1, required,
          pack(binary, at(hc_gamma)))
MEGA_STEP(hc_input_copy, copy, copy, 1, required,
          pack(copy, at(hc_input_copy)))
MEGA_STEP(hc_down, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(hc_down).nodes[0], at(hc_down).nodes[0]))
MEGA_STEP(hc_down_scale, scale, scale, 1, required,
          pack(scale, at(hc_down_scale)))
MEGA_STEP(hc_low_copy, copy, copy, 1, optional,
          ctx.missing(hc_low_copy) ? pack(noop_copy, at(hc_low_silu)) : pack(copy, at(hc_low_copy)))
MEGA_STEP(hc_low_silu, silu, silu, 1, required,
          pack(unary, at(hc_low_silu)))
MEGA_STEP(hc_up_copy, copy, copy, 1, required,
          pack(copy, at(hc_up_copy)))
MEGA_STEP(hc_up, mul_mat, matmul_bf16, 1, required,
          pack(bf16_matmul, at(hc_up).nodes[0], at(hc_up).nodes[0]))
MEGA_STEP(hc_gate, sigmoid, sigmoid, 1, required,
          pack(unary, at(hc_gate)))
MEGA_STEP(hc_gated, elementwise_mul, multiply, 1, required,
          pack(binary, at(hc_gated)))
MEGA_STEP(hc_first, copy, copy, 1, required,
          pack(copy, at(hc_first)))
MEGA_STEP(hc_sum1, elementwise_add, add, 1, required,
          pack(binary, at(hc_sum1)))
MEGA_STEP(hc_sum2, elementwise_add, add, 1, required,
          pack(binary, at(hc_sum2)))
MEGA_STEP(hc_sum3, elementwise_add, add, 1, required,
          pack(binary, at(hc_sum3)))
MEGA_STEP(hc_mean, scale, scale, 1, required,
          pack(scale, at(hc_mean)))
