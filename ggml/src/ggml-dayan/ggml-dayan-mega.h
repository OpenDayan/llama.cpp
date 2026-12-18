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

#include "ggml-dayan-graph.h"
#include "ggml-dayan-mega-executor.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct DayanCopyConfig;
// Prints the run_copy() branch of one copy kernel when GGML_DAYAN_COPY_TRACE is set.
void ggml_backend_dayan_trace_copy(const char * site, const ggml_tensor * source, const ggml_tensor * output,
                                   const DayanCopyConfig & config);

struct ggml_backend_dayan_mega_runtime {
    void * context;
    bool   enabled;
    bool   single_core;
    bool (*resolve)(void *, const void *, size_t, npu_buffer_t **, uint64_t *);
    int (*prepare_workspace)(void *, size_t, npu_buffer_t **);
    int (*launch)(void *, uint16_t, const void *, size_t, npu_buffer_t * const *);
};

struct ggml_backend_dayan_mega_result {
    int    status;
    size_t end;
    bool   launched;
    bool   borrowed_residual = false;
};

inline bool ggml_backend_dayan_mega_is_hc_ffn(uint16_t id) {
    return id == kDayanMegaQwen4HcFfnDecode || id == kDayanMegaQwen4HcFfnSum;
}

inline bool ggml_backend_dayan_mega_is_hc(uint16_t id) {
    return id == kDayanMegaQwen4HcMix || id == kDayanMegaQwen4HcCombine;
}

inline bool ggml_backend_dayan_mega_is_qwen4_linear(uint16_t id) {
    return id == kDayanMegaQwen4LinearDecode || id == kDayanMegaQwen4LinearPrefill || id == kDayanMegaQwen4LinearTail;
}

inline bool ggml_backend_dayan_mega_is_moe_ffn(uint16_t id) {
    return id == kDayanMegaMoeFfnDecode || id == kDayanMegaMoeFfnSum;
}

ggml_backend_dayan_mega_result ggml_backend_dayan_try_qwen35_mega(
    const ggml_backend_dayan_mega_runtime &            runtime,
    const std::vector<ggml_backend_dayan_graph_slot> & slots,
    size_t                                              begin,
    bool                                                after_mega);
