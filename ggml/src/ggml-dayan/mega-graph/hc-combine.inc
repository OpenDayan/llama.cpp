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
MEGA_STEP(hc_expand, repeat, repeat, 1, required,
          pack(repeat, at(hc_expand)))
MEGA_STEP(hc_inject_copy, copy, copy, 1, optional,
          ctx.missing(hc_inject_copy) ? pack(noop_copy, at(hc_inject)) : pack(copy, at(hc_inject_copy)))
MEGA_STEP(hc_inject, sigmoid, sigmoid, 1, required,
          pack(unary, at(hc_inject)))
MEGA_STEP(hc_weight, scale, scale, 1, required,
          pack(scale, at(hc_weight)))
MEGA_STEP(hc_scatter, elementwise_mul, multiply, 1, required,
          pack(binary, at(hc_scatter)))
MEGA_STEP(hc_residual, residual_add, add, 1, required,
          pack(binary, at(hc_residual)))
