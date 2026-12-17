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
#include "ggml-dayan-kernels.h"

#include "ggml-dayan-common.h"
#include "ggml-dayan-attention.h"
#include "ggml-dayan-conv.h"
#include "ggml-dayan-elementwise.h"
#include "ggml-dayan-layout.h"
#include "ggml-dayan-matmul.h"
#include "ggml-dayan-ffn.h"
#include "ggml-dayan-qsa.h"
#include "ggml-dayan-memory.h"
#include "ggml-dayan-moe.h"
#include "ggml-dayan-matmul-4c.h"
#include "ggml-dayan-normalization.h"
#include "ggml-dayan-mxfp4.h"
#include "ggml-dayan-moe-ffn.h"
#include "ggml-dayan-rope.h"
#include "ggml-dayan-softmax.h"

#include <dayan_kernel.h>

#if defined(__DAYAN_DEVICE__)
#    include <dayan_sys.h>

template <typename Config>
static inline void dayan_acquire_config(const Config * config) {
    if (config != nullptr) {
        dayan_cache_invalidate(config, sizeof(*config));
    }
}
#else
template <typename Config>
static inline void dayan_acquire_config(const Config *) {
}
#endif

#if defined(__DAYAN_DEVICE__)
static inline uint32_t float_as_u32(float value) {
    union {
        float    f;
        uint32_t u;
    } bits;

    bits.f = value;
    return bits.u;
}

static inline float u32_as_float(uint32_t value) {
    union {
        float    f;
        uint32_t u;
    } bits;

    bits.u = value;
    return bits.f;
}

#    define GGML_DAYAN_NATIVE_1C_ATTENTION
#    include "ggml-dayan-flash-attention.h"
#    undef GGML_DAYAN_NATIVE_1C_ATTENTION
#    include "ggml-dayan-gated-delta-net.h"
#endif

__kernel__ void moe_ffn_decode(const DayanFfnConfig * config, const void * input, const void * input_scales,
                               const void * gate, const void * gate_scales, const void * up, const void * up_scales,
                               const void * down, const void * down_scales, const int32_t * selected, const float * weights, void * output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_detail::matmul_check(ggml_dayan_moe_ffn_detail::run(
        config, input, input_scales, gate, gate_scales, up, up_scales, down, down_scales, selected, weights, output));
}

__kernel__ void router_f32(const DayanMatmulConfig * config, const float * activation, const float * weight, float * output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_detail::run_router_f32(config, activation, weight, output);
}

__kernel__ void mul_mat_id_mxfp4(const DayanMxfp4MoeConfig * config, const void * a, const void * as,
                                const void * b, const void * bs, const void * up, const void * ups,
                                const int32_t * ids, void * output, void * scales, void * workspace) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_detail::matmul_check(
        ggml_dayan_matmul_detail::run_mul_mat_id_mxfp4(config, a, as, b, bs, up, ups, ids, output, scales, workspace));
}

__kernel__ void mul_mat_id_mxfp4_small(const DayanMxfp4MoeConfig * config, const void * a, const void * as,
                                const void * b, const void * bs, const void * up, const void * ups,
                                const int32_t * ids, void * output, void * scales, void * workspace) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_detail::matmul_check(
        ggml_dayan_matmul_detail::run_mul_mat_id_mxfp4(config, a, as, b, bs, up, ups, ids, output, scales, workspace));
}

__kernel__ void quantize_mxfp4(const DayanMxfp4Config * config, const void * input, void * output, void * scales) {
    dayan_acquire_config(config);
    ggml_dayan_mxfp4_detail::convert(config, input, output, scales);
}

__kernel__ void matmul_mxfp4_1c(const DayanMxfp4Config * config, const void * a, const void * as,
                                const void * b, const void * bs, const void * up, const void * ups,
                                void * output, void * scales) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_detail::matmul_check(ggml_dayan_mxfp4_detail::run(config, a, as, b, bs, up, ups, output, scales));
}

__kernel__ void matmul_mxfp4_4c(const DayanMxfp4Config * config, const void * a, const void * as,
                                const void * b, const void * bs, const void * up, const void * ups,
                                void * output, void * scales) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_detail::matmul_check(ggml_dayan_mxfp4_detail::run(config, a, as, b, bs, up, ups, output, scales));
}

__kernel__ void matmul_bf16_1c(const DayanMatmulConfig * config,
                               const uint16_t *          a,
                               const uint16_t *          bt,
                               float *                   output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(run_matmul<Bf16Format, 1, 1, sizeof(float), false, epilogue_identity>(config, a, bt, nullptr, output));
}

__kernel__ void matmul_inference_bf16_1c(const DayanMatmulConfig * config,
                               const uint16_t *          a,
                               const uint16_t *          bt,
                               float *                   output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(run_matmul<Bf16Format, 1, 1, sizeof(float), false, epilogue_identity, nullptr, 0, true>(config, a, bt, nullptr, output));
}

__kernel__ void matmul_fp16_1c(const DayanMatmulConfig * config,
                               const uint16_t *          a,
                               const uint16_t *          bt,
                               float *                   output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(run_matmul<Fp16Format, 1, 1, sizeof(float), false, epilogue_identity>(config, a, bt, nullptr, output));
}

__kernel__ void matmul_inference_fp16_1c(const DayanMatmulConfig * config,
                               const uint16_t *          a,
                               const uint16_t *          bt,
                               float *                   output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(run_matmul<Fp16Format, 1, 1, sizeof(float), false, epilogue_identity, nullptr, 0, true>(config, a, bt, nullptr, output));
}

__kernel__ void matmul_bf16_4c(const DayanMatmulConfig * config,
                               const uint16_t *          a,
                               const uint16_t *          bt,
                               float *                   output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_4c<ggml_dayan_matmul_detail::Bf16Format>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_inference_bf16_4c(const DayanMatmulConfig * config,
                               const uint16_t *          a,
                               const uint16_t *          bt,
                               float *                   output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_4c<ggml_dayan_matmul_detail::Bf16Format, true>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_fp16_4c(const DayanMatmulConfig * config,
                               const uint16_t *          a,
                               const uint16_t *          bt,
                               float *                   output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_4c<ggml_dayan_matmul_detail::Fp16Format>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_inference_fp16_4c(const DayanMatmulConfig * config,
                               const uint16_t *          a,
                               const uint16_t *          bt,
                               float *                   output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_4c<ggml_dayan_matmul_detail::Fp16Format, true>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_silu_bf16_1c(const DayanMatmulConfig * config,
                                    const uint16_t *          a,
                                    const uint16_t *          bt,
                                    float *                   output) {
    dayan_acquire_config(config);
    const int status = ggml_dayan_matmul_detail::run_matmul<ggml_dayan_matmul_detail::Bf16Format, 1, 1, sizeof(float), true, ggml_dayan_matmul_detail::epilogue_silu, nullptr, 0, false>(
        config, a, bt, nullptr, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_silu_bf16_4c(const DayanMatmulConfig * config,
                                    const uint16_t *          a,
                                    const uint16_t *          bt,
                                    float *                   output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_silu_4c<ggml_dayan_matmul_detail::Bf16Format>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_silu_inference_bf16_1c(const DayanMatmulConfig * config,
                                    const uint16_t *          a,
                                    const uint16_t *          bt,
                                    float *                   output) {
    dayan_acquire_config(config);
    const int status = ggml_dayan_matmul_detail::run_matmul<ggml_dayan_matmul_detail::Bf16Format, 1, 1, sizeof(float), true, ggml_dayan_matmul_detail::epilogue_silu, nullptr, 0, true>(
        config, a, bt, nullptr, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_silu_inference_bf16_4c(const DayanMatmulConfig * config,
                                    const uint16_t *          a,
                                    const uint16_t *          bt,
                                    float *                   output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_silu_4c<ggml_dayan_matmul_detail::Bf16Format, true>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_silu_fp16_1c(const DayanMatmulConfig * config,
                                    const uint16_t *          a,
                                    const uint16_t *          bt,
                                    float *                   output) {
    dayan_acquire_config(config);
    const int status = ggml_dayan_matmul_detail::run_matmul<ggml_dayan_matmul_detail::Fp16Format, 1, 1, sizeof(float), true, ggml_dayan_matmul_detail::epilogue_silu, nullptr, 0, false>(
        config, a, bt, nullptr, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_silu_fp16_4c(const DayanMatmulConfig * config,
                                    const uint16_t *          a,
                                    const uint16_t *          bt,
                                    float *                   output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_silu_4c<ggml_dayan_matmul_detail::Fp16Format>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_silu_inference_fp16_1c(const DayanMatmulConfig * config,
                                    const uint16_t *          a,
                                    const uint16_t *          bt,
                                    float *                   output) {
    dayan_acquire_config(config);
    const int status = ggml_dayan_matmul_detail::run_matmul<ggml_dayan_matmul_detail::Fp16Format, 1, 1, sizeof(float), true, ggml_dayan_matmul_detail::epilogue_silu, nullptr, 0, true>(
        config, a, bt, nullptr, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_silu_inference_fp16_4c(const DayanMatmulConfig * config,
                                    const uint16_t *          a,
                                    const uint16_t *          bt,
                                    float *                   output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_silu_4c<ggml_dayan_matmul_detail::Fp16Format, true>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_pair_bf16_1c(const DayanMatmulPairConfig * config,
                                    const uint16_t *              a,
                                    const uint16_t *              first_bt,
                                    const uint16_t *              second_bt,
                                    float *                       first,
                                    float *                       second) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    DAYAN_PARAMS_IF(!config || config->first.m != config->second.m || config->first.k != config->second.k) {
        DAYAN_PARAMS_ERROR();
    }
    MatmulPhases phases;
    matmul_check((config->first.m <= 512 ? run_matmul<Bf16Format, 1, 1, sizeof(float), false, epilogue_identity, nullptr, 0, true> : run_matmul<Bf16Format, 1, 1, sizeof(float), false, epilogue_identity>)(&config->first, a, first_bt, nullptr, first, nullptr, &phases, 64));
    matmul_check((config->second.m <= 512 ? run_matmul<Bf16Format, 1, 1, sizeof(float), false, epilogue_identity, nullptr, 0, true> : run_matmul<Bf16Format, 1, 1, sizeof(float), false, epilogue_identity>)(&config->second, a, second_bt, nullptr, second, nullptr, &phases, 64));
}

__kernel__ void matmul_pair_bf16_4c(const DayanMatmulPairConfig * config,
                                    const uint16_t *              a,
                                    const uint16_t *              first_bt,
                                    const uint16_t *              second_bt,
                                    float *                       first,
                                    float *                       second) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_pair_4c<ggml_dayan_matmul_detail::Bf16Format>(
        config, a, first_bt, second_bt, first, second);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_pair_fp16_1c(const DayanMatmulPairConfig * config,
                                    const uint16_t *              a,
                                    const uint16_t *              first_bt,
                                    const uint16_t *              second_bt,
                                    float *                       first,
                                    float *                       second) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    DAYAN_PARAMS_IF(!config || config->first.m != config->second.m || config->first.k != config->second.k) {
        DAYAN_PARAMS_ERROR();
    }
    MatmulPhases phases;
    matmul_check((config->first.m <= 512 ? run_matmul<Fp16Format, 1, 1, sizeof(float), false, epilogue_identity, nullptr, 0, true> : run_matmul<Fp16Format, 1, 1, sizeof(float), false, epilogue_identity>)(&config->first, a, first_bt, nullptr, first, nullptr, &phases, 64));
    matmul_check((config->second.m <= 512 ? run_matmul<Fp16Format, 1, 1, sizeof(float), false, epilogue_identity, nullptr, 0, true> : run_matmul<Fp16Format, 1, 1, sizeof(float), false, epilogue_identity>)(&config->second, a, second_bt, nullptr, second, nullptr, &phases, 64));
}

__kernel__ void matmul_pair_fp16_4c(const DayanMatmulPairConfig * config,
                                    const uint16_t *              a,
                                    const uint16_t *              first_bt,
                                    const uint16_t *              second_bt,
                                    float *                       first,
                                    float *                       second) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_pair_4c<ggml_dayan_matmul_detail::Fp16Format>(
        config, a, first_bt, second_bt, first, second);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_quantized_bf16_1c(const DayanMatmulConfig * config,
                                         const uint16_t *          a,
                                         const uint16_t *          bt,
                                         uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(run_matmul<Bf16Format, 1, 1, sizeof(uint16_t), true, epilogue_lowp<Bf16Format>>(config, a, bt, nullptr, output));
}

__kernel__ void matmul_quantized_inference_bf16_1c(const DayanMatmulConfig * config,
                                         const uint16_t *          a,
                                         const uint16_t *          bt,
                                         uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(run_matmul<Bf16Format, 1, 1, sizeof(uint16_t), true, epilogue_lowp<Bf16Format>, nullptr, 0, true>(config, a, bt, nullptr, output));
}

__kernel__ void matmul_quantized_fp16_1c(const DayanMatmulConfig * config,
                                         const uint16_t *          a,
                                         const uint16_t *          bt,
                                         uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(run_matmul<Fp16Format, 1, 1, sizeof(uint16_t), true, epilogue_lowp<Fp16Format>>(config, a, bt, nullptr, output));
}

__kernel__ void matmul_quantized_inference_fp16_1c(const DayanMatmulConfig * config,
                                         const uint16_t *          a,
                                         const uint16_t *          bt,
                                         uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(run_matmul<Fp16Format, 1, 1, sizeof(uint16_t), true, epilogue_lowp<Fp16Format>, nullptr, 0, true>(config, a, bt, nullptr, output));
}

__kernel__ void matmul_quantized_bf16_4c(const DayanMatmulConfig * config,
                                         const uint16_t *          a,
                                         const uint16_t *          bt,
                                         uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_quantized_4c<ggml_dayan_matmul_detail::Bf16Format>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_quantized_inference_bf16_4c(const DayanMatmulConfig * config,
                                         const uint16_t *          a,
                                         const uint16_t *          bt,
                                         uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_quantized_4c<ggml_dayan_matmul_detail::Bf16Format, true>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_quantized_fp16_4c(const DayanMatmulConfig * config,
                                         const uint16_t *          a,
                                         const uint16_t *          bt,
                                         uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_quantized_4c<ggml_dayan_matmul_detail::Fp16Format>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_quantized_inference_fp16_4c(const DayanMatmulConfig * config,
                                         const uint16_t *          a,
                                         const uint16_t *          bt,
                                         uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_quantized_4c<ggml_dayan_matmul_detail::Fp16Format, true>(
        config, a, bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_swiglu_bf16_1c(const DayanMatmulConfig * config,
                                      const uint16_t *          a,
                                      const uint16_t *          gate_bt,
                                      const uint16_t *          up_bt,
                                      uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(ggml_dayan_ffn_detail::run<Bf16Format, 1, false>(config, a, gate_bt, up_bt, output));
}

__kernel__ void matmul_swiglu_inference_bf16_1c(const DayanMatmulConfig * config,
                                      const uint16_t *          a,
                                      const uint16_t *          gate_bt,
                                      const uint16_t *          up_bt,
                                      uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(ggml_dayan_ffn_detail::run<Bf16Format, 1, false, true>(config, a, gate_bt, up_bt, output));
}

__kernel__ void matmul_swiglu_fp16_1c(const DayanMatmulConfig * config,
                                      const uint16_t *          a,
                                      const uint16_t *          gate_bt,
                                      const uint16_t *          up_bt,
                                      uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(ggml_dayan_ffn_detail::run<Fp16Format, 1, false>(config, a, gate_bt, up_bt, output));
}

__kernel__ void matmul_swiglu_inference_fp16_1c(const DayanMatmulConfig * config,
                                      const uint16_t *          a,
                                      const uint16_t *          gate_bt,
                                      const uint16_t *          up_bt,
                                      uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(ggml_dayan_ffn_detail::run<Fp16Format, 1, false, true>(config, a, gate_bt, up_bt, output));
}

__kernel__ void matmul_geglu_bf16_1c(const DayanMatmulConfig * config,
                                     const uint16_t *          a,
                                     const uint16_t *          gate_bt,
                                     const uint16_t *          up_bt,
                                     uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(ggml_dayan_ffn_detail::run<Bf16Format, 1, true>(
        config, a, gate_bt, up_bt, output));
}

__kernel__ void matmul_geglu_inference_bf16_1c(const DayanMatmulConfig * config,
                                     const uint16_t *          a,
                                     const uint16_t *          gate_bt,
                                     const uint16_t *          up_bt,
                                     uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(ggml_dayan_ffn_detail::run<Bf16Format, 1, true, true>(
        config, a, gate_bt, up_bt, output));
}

__kernel__ void matmul_geglu_fp16_1c(const DayanMatmulConfig * config,
                                     const uint16_t *          a,
                                     const uint16_t *          gate_bt,
                                     const uint16_t *          up_bt,
                                     uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(ggml_dayan_ffn_detail::run<Fp16Format, 1, true>(
        config, a, gate_bt, up_bt, output));
}

__kernel__ void matmul_geglu_inference_fp16_1c(const DayanMatmulConfig * config,
                                     const uint16_t *          a,
                                     const uint16_t *          gate_bt,
                                     const uint16_t *          up_bt,
                                     uint16_t *                output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;

    matmul_check(ggml_dayan_ffn_detail::run<Fp16Format, 1, true, true>(
        config, a, gate_bt, up_bt, output));
}

__kernel__ void matmul_swiglu_bf16_4c(const DayanMatmulConfig * config,
                                      const uint16_t *          a,
                                      const uint16_t *          gate_bt,
                                      const uint16_t *          up_bt,
                                      uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_glu_4c<ggml_dayan_matmul_detail::Bf16Format, false>(
        config, a, gate_bt, up_bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_swiglu_inference_bf16_4c(const DayanMatmulConfig * config,
                                      const uint16_t *          a,
                                      const uint16_t *          gate_bt,
                                      const uint16_t *          up_bt,
                                      uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_glu_4c<ggml_dayan_matmul_detail::Bf16Format, false, true>(
        config, a, gate_bt, up_bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_swiglu_fp16_4c(const DayanMatmulConfig * config,
                                      const uint16_t *          a,
                                      const uint16_t *          gate_bt,
                                      const uint16_t *          up_bt,
                                      uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_glu_4c<ggml_dayan_matmul_detail::Fp16Format, false>(
        config, a, gate_bt, up_bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_swiglu_inference_fp16_4c(const DayanMatmulConfig * config,
                                      const uint16_t *          a,
                                      const uint16_t *          gate_bt,
                                      const uint16_t *          up_bt,
                                      uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_glu_4c<ggml_dayan_matmul_detail::Fp16Format, false, true>(
        config, a, gate_bt, up_bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_geglu_bf16_4c(const DayanMatmulConfig * config,
                                     const uint16_t *          a,
                                     const uint16_t *          gate_bt,
                                     const uint16_t *          up_bt,
                                     uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_glu_4c<ggml_dayan_matmul_detail::Bf16Format, true>(
        config, a, gate_bt, up_bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_geglu_inference_bf16_4c(const DayanMatmulConfig * config,
                                     const uint16_t *          a,
                                     const uint16_t *          gate_bt,
                                     const uint16_t *          up_bt,
                                     uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_glu_4c<ggml_dayan_matmul_detail::Bf16Format, true, true>(
        config, a, gate_bt, up_bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_geglu_fp16_4c(const DayanMatmulConfig * config,
                                     const uint16_t *          a,
                                     const uint16_t *          gate_bt,
                                     const uint16_t *          up_bt,
                                     uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_glu_4c<ggml_dayan_matmul_detail::Fp16Format, true>(
        config, a, gate_bt, up_bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void matmul_geglu_inference_fp16_4c(const DayanMatmulConfig * config,
                                     const uint16_t *          a,
                                     const uint16_t *          gate_bt,
                                     const uint16_t *          up_bt,
                                     uint16_t *                output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_matmul_glu_4c<ggml_dayan_matmul_detail::Fp16Format, true, true>(
        config, a, gate_bt, up_bt, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void mul_mat_id_bf16_1c(const DayanMulMatIdConfig * config,
                                   const uint16_t *            activation,
                                   const uint16_t *            weight,
                                   const int32_t *             ids,
                                   float *                     output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_mul_mat_id<Bf16Format>(config, activation, weight, ids, output);
}

__kernel__ void mul_mat_id_fp16_1c(const DayanMulMatIdConfig * config,
                                   const uint16_t *            activation,
                                   const uint16_t *            weight,
                                   const int32_t *             ids,
                                   float *                     output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_mul_mat_id<Fp16Format>(config, activation, weight, ids, output);
}

__kernel__ void mul_mat_id_bf16_4c(const DayanMulMatIdConfig * config,
                                   const uint16_t *            activation,
                                   const uint16_t *            weight,
                                   const int32_t *             ids,
                                   float *                     output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_mul_mat_id_4c<ggml_dayan_matmul_detail::Bf16Format>(
        config, activation, weight, ids, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void mul_mat_id_fp16_4c(const DayanMulMatIdConfig * config,
                                   const uint16_t *            activation,
                                   const uint16_t *            weight,
                                   const int32_t *             ids,
                                   float *                     output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_mul_mat_id_4c<ggml_dayan_matmul_detail::Fp16Format>(
        config, activation, weight, ids, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void mul_mat_id_pair_bf16_1c(const DayanMulMatIdPairConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                first_weight,
                                        const uint16_t *                second_weight,
                                        const int32_t *                 ids,
                                        float *                         first_output,
                                        float *                         second_output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    DAYAN_PARAMS_IF(!config) {
        DAYAN_PARAMS_ERROR();
    }
    MatmulPhases phases;
    run_mul_mat_id<Bf16Format>(&config->first, activation, first_weight, ids, first_output, &phases);
    run_mul_mat_id<Bf16Format>(&config->second, activation, second_weight, ids, second_output, &phases);
}

__kernel__ void mul_mat_id_pair_bf16_4c(const DayanMulMatIdPairConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                first_weight,
                                        const uint16_t *                second_weight,
                                        const int32_t *                 ids,
                                        float *                         first_output,
                                        float *                         second_output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_mul_mat_id_pair_4c<ggml_dayan_matmul_detail::Bf16Format>(
        config, activation, first_weight, second_weight, ids, first_output, second_output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void mul_mat_id_pair_fp16_1c(const DayanMulMatIdPairConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                first_weight,
                                        const uint16_t *                second_weight,
                                        const int32_t *                 ids,
                                        float *                         first_output,
                                        float *                         second_output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    DAYAN_PARAMS_IF(!config) {
        DAYAN_PARAMS_ERROR();
    }
    MatmulPhases phases;
    run_mul_mat_id<Fp16Format>(&config->first, activation, first_weight, ids, first_output, &phases);
    run_mul_mat_id<Fp16Format>(&config->second, activation, second_weight, ids, second_output, &phases);
}

__kernel__ void mul_mat_id_pair_fp16_4c(const DayanMulMatIdPairConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                first_weight,
                                        const uint16_t *                second_weight,
                                        const int32_t *                 ids,
                                        float *                         first_output,
                                        float *                         second_output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_mul_mat_id_pair_4c<ggml_dayan_matmul_detail::Fp16Format>(
        config, activation, first_weight, second_weight, ids, first_output, second_output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void mul_mat_id_swiglu_bf16_1c(const DayanMulMatIdConfig * config,
                                          const uint16_t *            activation,
                                          const uint16_t *            gate_weight,
                                          const uint16_t *            up_weight,
                                          const int32_t *             ids,
                                          uint16_t *                  output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_mul_mat_id_glu<Bf16Format, false>(
        config, activation, gate_weight, up_weight, ids, output);
}

__kernel__ void mul_mat_id_swiglu_fp16_1c(const DayanMulMatIdConfig * config,
                                          const uint16_t *            activation,
                                          const uint16_t *            gate_weight,
                                          const uint16_t *            up_weight,
                                          const int32_t *             ids,
                                          uint16_t *                  output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_mul_mat_id_glu<Fp16Format, false>(
        config, activation, gate_weight, up_weight, ids, output);
}

__kernel__ void mul_mat_id_geglu_bf16_1c(const DayanMulMatIdConfig * config,
                                         const uint16_t *            activation,
                                         const uint16_t *            gate_weight,
                                         const uint16_t *            up_weight,
                                         const int32_t *             ids,
                                         uint16_t *                  output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_mul_mat_id_glu<Bf16Format, true>(
        config, activation, gate_weight, up_weight, ids, output);
}

__kernel__ void mul_mat_id_geglu_fp16_1c(const DayanMulMatIdConfig * config,
                                         const uint16_t *            activation,
                                         const uint16_t *            gate_weight,
                                         const uint16_t *            up_weight,
                                         const int32_t *             ids,
                                         uint16_t *                  output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_mul_mat_id_glu<Fp16Format, true>(
        config, activation, gate_weight, up_weight, ids, output);
}

__kernel__ void mul_mat_id_swiglu_bf16_4c(const DayanMulMatIdConfig * config,
                                          const uint16_t *            activation,
                                          const uint16_t *            gate_weight,
                                          const uint16_t *            up_weight,
                                          const int32_t *             ids,
                                          uint16_t *                  output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_mul_mat_id_glu_4c<
        ggml_dayan_matmul_detail::Bf16Format, false>(
        config, activation, gate_weight, up_weight, ids, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void mul_mat_id_swiglu_fp16_4c(const DayanMulMatIdConfig * config,
                                          const uint16_t *            activation,
                                          const uint16_t *            gate_weight,
                                          const uint16_t *            up_weight,
                                          const int32_t *             ids,
                                          uint16_t *                  output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_mul_mat_id_glu_4c<
        ggml_dayan_matmul_detail::Fp16Format, false>(
        config, activation, gate_weight, up_weight, ids, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void mul_mat_id_geglu_bf16_4c(const DayanMulMatIdConfig * config,
                                         const uint16_t *            activation,
                                         const uint16_t *            gate_weight,
                                         const uint16_t *            up_weight,
                                         const int32_t *             ids,
                                         uint16_t *                  output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_mul_mat_id_glu_4c<
        ggml_dayan_matmul_detail::Bf16Format, true>(
        config, activation, gate_weight, up_weight, ids, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void mul_mat_id_geglu_fp16_4c(const DayanMulMatIdConfig * config,
                                         const uint16_t *            activation,
                                         const uint16_t *            gate_weight,
                                         const uint16_t *            up_weight,
                                         const int32_t *             ids,
                                         uint16_t *                  output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_mul_mat_id_glu_4c<
        ggml_dayan_matmul_detail::Fp16Format, true>(
        config, activation, gate_weight, up_weight, ids, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void flash_attention_bf16_1c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    const int status = ggml_dayan_flash_attention_detail::run<ggml_dayan_matmul_detail::Bf16Format, 1>(
        config, q, k, v, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void flash_attention_fp16_1c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    using namespace ggml_dayan_flash_attention_detail;
    using ggml_dayan_matmul_detail::Fp16Format;
    const bool compact_prefill = dayan_flash_attention_use_compact_prefill(config->q_len, config->head_dim) &&
                                 dayan_uram_size() == Pipeline<64, true>::kUramBytes;
    const int status = compact_prefill ? Pipeline<64, true>::run<Fp16Format, 1>(config, q, k, v, output) :
                                         run<Fp16Format, 1>(config, q, k, v, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void flash_attention_prefill_bf16_1c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    const uint32_t * valid = nullptr;
    if (config->flags == ggml_dayan_padding::flag) {
        const auto * padded = reinterpret_cast<const DayanFlashAttentionPaddingConfig *>(config);
        dayan_acquire_config(padded);
        valid = padded->valid;
    }
    const int status = ggml_dayan_flash_attention_optimized_detail::run<ggml_dayan_matmul_detail::Bf16Format>(config, q, k, v, output, valid);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void flash_attention_prefill_fp16_1c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    const uint32_t * valid = nullptr;
    if (config->flags == ggml_dayan_padding::flag) {
        const auto * padded = reinterpret_cast<const DayanFlashAttentionPaddingConfig *>(config);
        dayan_acquire_config(padded);
        valid = padded->valid;
    }
    const int status = ggml_dayan_flash_attention_optimized_detail::run<ggml_dayan_matmul_detail::Fp16Format>(config, q, k, v, output, valid);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void flash_attention_decode_bf16_1c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    const int status = ggml_dayan_flash_decode::run<ggml_dayan_matmul_detail::Bf16Format>(config, q, k, v, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void flash_attention_decode_fp16_1c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    const int status = ggml_dayan_flash_decode::run<ggml_dayan_matmul_detail::Fp16Format>(config, q, k, v, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void flash_attention_bf16_4c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    const int status = ggml_dayan_flash_attention_detail::run<ggml_dayan_matmul_detail::Bf16Format, 4>(
        config, q, k, v, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void flash_attention_fp16_4c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    const int status = ggml_dayan_flash_attention_detail::run<ggml_dayan_matmul_detail::Fp16Format, 4>(
        config, q, k, v, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void flash_attention_decode_bf16_4c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    const int status = ggml_dayan_flash_attention_detail::run<ggml_dayan_matmul_detail::Bf16Format, 4, true>(
        config, q, k, v, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void flash_attention_decode_fp16_4c(const DayanFlashAttentionConfig * config,
                                        const uint16_t *                  q,
                                        const uint16_t *                  k,
                                        const uint16_t *                  v,
                                        float *                           output,
                                        int64_t *                         result) {
    dayan_acquire_config(config);
    DAYAN_PARAMS_IF(result == nullptr) {
        return;
    }
#if defined(ENABLE_PARAMS_CHECK)
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) { *result = -22; }
#endif
    DAYAN_PARAMS_IF(config == nullptr) {
        return;
    }

    const int status = ggml_dayan_flash_attention_detail::run<ggml_dayan_matmul_detail::Fp16Format, 4, true>(
        config, q, k, v, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
    if (dayan_task_id(DAYAN_TASK_X) == 0U && dayan_task_id(DAYAN_TASK_Y) == 0U) {
        *result = status;
    }
}

__kernel__ void gated_delta_net_chunk_f32_1c(const DayanGatedDeltaNetConfig * config,
                                             const float * q,
                                             const float * k,
                                             const float * v,
                                             const float * g,
                                             const float * beta,
                                             const float * state,
                                             float * output) {
    dayan_acquire_config(config);
    const long status = ggml_dayan_gdn_detail::run_gated_delta_net(config, q, k, v, g, beta, state, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void gated_delta_net_f32_1c(const DayanGatedDeltaNetConfig * config,
                                       const float *                    q,
                                       const float *                    k,
                                       const float *                    v,
                                       const float *                    g,
                                       const float *                    beta,
                                       const float *                    state,
                                       float *                          output) {
    dayan_acquire_config(config);
    const long status = ggml_dayan_gdn_detail::run_gated_delta_net(config, q, k, v, g, beta, state, output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_qg_bf16_1c(const DayanAttentionProjectionConfig * config,
                                   const uint16_t *                       activation,
                                   const uint16_t *                       weight,
                                   const float *                          norm,
                                   const int32_t *                        positions,
                                   uint16_t *                             qg_output,
                                   uint16_t *                             q_output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_attention_projection<Bf16Format, true>(config, activation, weight, norm, positions, qg_output, q_output);
}

__kernel__ void project_qg_fp16_1c(const DayanAttentionProjectionConfig * config,
                                   const uint16_t *                       activation,
                                   const uint16_t *                       weight,
                                   const float *                          norm,
                                   const int32_t *                        positions,
                                   uint16_t *                             qg_output,
                                   uint16_t *                             q_output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_attention_projection<Fp16Format, true>(config, activation, weight, norm, positions, qg_output, q_output);
}

__kernel__ void project_qg_bf16_4c(const DayanAttentionProjectionConfig * config,
                                   const uint16_t *                       activation,
                                   const uint16_t *                       weight,
                                   const float *                          norm,
                                   const int32_t *                        positions,
                                   uint16_t *                             qg_output,
                                   uint16_t *                             q_output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_attention_projection_4c<
        ggml_dayan_matmul_detail::Bf16Format, true>(
        config, activation, weight, norm, positions, qg_output, q_output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_qg_fp16_4c(const DayanAttentionProjectionConfig * config,
                                   const uint16_t *                       activation,
                                   const uint16_t *                       weight,
                                   const float *                          norm,
                                   const int32_t *                        positions,
                                   uint16_t *                             qg_output,
                                   uint16_t *                             q_output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_attention_projection_4c<
        ggml_dayan_matmul_detail::Fp16Format, true>(
        config, activation, weight, norm, positions, qg_output, q_output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_k_bf16_1c(const DayanAttentionProjectionConfig * config,
                                  const uint16_t *                       activation,
                                  const uint16_t *                       weight,
                                  const float *                          norm,
                                  const int32_t *                        positions,
                                  uint16_t *                             raw_output,
                                  uint16_t *                             k_output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_attention_projection<Bf16Format, false>(config, activation, weight, norm, positions, raw_output, k_output);
}

__kernel__ void project_k_fp16_1c(const DayanAttentionProjectionConfig * config,
                                  const uint16_t *                       activation,
                                  const uint16_t *                       weight,
                                  const float *                          norm,
                                  const int32_t *                        positions,
                                  uint16_t *                             raw_output,
                                  uint16_t *                             k_output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_attention_projection<Fp16Format, false>(config, activation, weight, norm, positions, raw_output, k_output);
}

__kernel__ void project_k_bf16_4c(const DayanAttentionProjectionConfig * config,
                                  const uint16_t *                       activation,
                                  const uint16_t *                       weight,
                                  const float *                          norm,
                                  const int32_t *                        positions,
                                  uint16_t *                             raw_output,
                                  uint16_t *                             k_output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_attention_projection_4c<
        ggml_dayan_matmul_detail::Bf16Format, false>(
        config, activation, weight, norm, positions, raw_output, k_output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_k_fp16_4c(const DayanAttentionProjectionConfig * config,
                                  const uint16_t *                       activation,
                                  const uint16_t *                       weight,
                                  const float *                          norm,
                                  const int32_t *                        positions,
                                  uint16_t *                             raw_output,
                                  uint16_t *                             k_output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_attention_projection_4c<
        ggml_dayan_matmul_detail::Fp16Format, false>(
        config, activation, weight, norm, positions, raw_output, k_output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_v_bf16_1c(const DayanAttentionProjectionConfig * config,
                                  const uint16_t *                       activation,
                                  const uint16_t *                       weight,
                                  uint16_t *                             raw_output,
                                  uint16_t *                             v_output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_value_projection<Bf16Format>(config, activation, weight, raw_output, v_output);
}

__kernel__ void project_v_fp16_1c(const DayanAttentionProjectionConfig * config,
                                  const uint16_t *                       activation,
                                  const uint16_t *                       weight,
                                  uint16_t *                             raw_output,
                                  uint16_t *                             v_output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_value_projection<Fp16Format>(config, activation, weight, raw_output, v_output);
}

__kernel__ void project_v_bf16_4c(const DayanAttentionProjectionConfig * config,
                                  const uint16_t *                       activation,
                                  const uint16_t *                       weight,
                                  uint16_t *                             raw_output,
                                  uint16_t *                             v_output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_value_projection_4c<ggml_dayan_matmul_detail::Bf16Format>(
        config, activation, weight, raw_output, v_output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_v_fp16_4c(const DayanAttentionProjectionConfig * config,
                                  const uint16_t *                       activation,
                                  const uint16_t *                       weight,
                                  uint16_t *                             raw_output,
                                  uint16_t *                             v_output) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_value_projection_4c<ggml_dayan_matmul_detail::Fp16Format>(
        config, activation, weight, raw_output, v_output);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_k_cache_bf16_1c(const DayanKVProjectionConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                weight,
                                        const float *                   norm,
                                        const int32_t *                 positions_indices,
                                        uint16_t *                      workspace,
                                        uint16_t *                      cache) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_k_cache_projection<Bf16Format>(config, activation, weight, norm, positions_indices, workspace, cache);
}

__kernel__ void project_k_cache_fp16_1c(const DayanKVProjectionConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                weight,
                                        const float *                   norm,
                                        const int32_t *                 positions_indices,
                                        uint16_t *                      workspace,
                                        uint16_t *                      cache) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_k_cache_projection<Fp16Format>(config, activation, weight, norm, positions_indices, workspace, cache);
}

__kernel__ void project_k_cache_bf16_4c(const DayanKVProjectionConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                weight,
                                        const float *                   norm,
                                        const int32_t *                 positions_indices,
                                        uint16_t *                      workspace,
                                        uint16_t *                      cache) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_k_cache_projection_4c<ggml_dayan_matmul_detail::Bf16Format>(
        config, activation, weight, norm, positions_indices, workspace, cache);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_k_cache_fp16_4c(const DayanKVProjectionConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                weight,
                                        const float *                   norm,
                                        const int32_t *                 positions_indices,
                                        uint16_t *                      workspace,
                                        uint16_t *                      cache) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_k_cache_projection_4c<ggml_dayan_matmul_detail::Fp16Format>(
        config, activation, weight, norm, positions_indices, workspace, cache);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_v_cache_bf16_1c(const DayanKVProjectionConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                weight,
                                        const int32_t *                 indices,
                                        uint16_t *                      workspace,
                                        uint16_t *                      cache) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_v_cache_projection<Bf16Format>(config, activation, weight, indices, workspace, cache);
}

__kernel__ void project_v_cache_fp16_1c(const DayanKVProjectionConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                weight,
                                        const int32_t *                 indices,
                                        uint16_t *                      workspace,
                                        uint16_t *                      cache) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_v_cache_projection<Fp16Format>(config, activation, weight, indices, workspace, cache);
}

__kernel__ void project_v_cache_bf16_4c(const DayanKVProjectionConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                weight,
                                        const int32_t *                 indices,
                                        uint16_t *                      workspace,
                                        uint16_t *                      cache) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_v_cache_projection_4c<ggml_dayan_matmul_detail::Bf16Format>(
        config, activation, weight, indices, workspace, cache);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_v_cache_fp16_4c(const DayanKVProjectionConfig * config,
                                        const uint16_t *                activation,
                                        const uint16_t *                weight,
                                        const int32_t *                 indices,
                                        uint16_t *                      workspace,
                                        uint16_t *                      cache) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_v_cache_projection_4c<ggml_dayan_matmul_detail::Fp16Format>(
        config, activation, weight, indices, workspace, cache);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_gated_output_bf16_1c(const DayanGatedProjectionConfig * config,
                                             const float *                      attention,
                                             const uint16_t *                   gate,
                                             const uint16_t *                   weight,
                                             float *                            output,
                                             uint16_t *                  scratch) {
    dayan_acquire_config(config);
    const int status = ggml_dayan_matmul_4c_detail::run_gated_output_projection_4c<
        ggml_dayan_matmul_detail::Bf16Format, __tx_vec_cvt_fp32_bf16<0, 0, 0>>(
        config, attention, gate, weight, output, scratch);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_gated_output_fp16_1c(const DayanGatedProjectionConfig * config,
                                             const float *                      attention,
                                             const uint16_t *                   gate,
                                             const uint16_t *                   weight,
                                             float *                            output,
                                             uint16_t *                  scratch) {
    dayan_acquire_config(config);
    const int status = ggml_dayan_matmul_4c_detail::run_gated_output_projection_4c<
        ggml_dayan_matmul_detail::Fp16Format, __tx_vec_cvt_fp32_fp16<0, 0, 0>>(
        config, attention, gate, weight, output, scratch);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_gated_output_bf16_4c(const DayanGatedProjectionConfig * config,
                                             const float *                      attention,
                                             const uint16_t *                   gate,
                                             const uint16_t *                   weight,
                                             float *                            output,
                                             uint16_t *                  scratch) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_gated_output_projection_4c<
        ggml_dayan_matmul_detail::Bf16Format, __tx_vec_cvt_fp32_bf16<0, 0, 0>>(
        config, attention, gate, weight, output, scratch);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_gated_output_fp16_4c(const DayanGatedProjectionConfig * config,
                                             const float *                      attention,
                                             const uint16_t *                   gate,
                                             const uint16_t *                   weight,
                                             float *                            output,
                                             uint16_t *                  scratch) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_gated_output_projection_4c<
        ggml_dayan_matmul_detail::Fp16Format, __tx_vec_cvt_fp32_fp16<0, 0, 0>>(
        config, attention, gate, weight, output, scratch);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_gated_output_f32_gate_bf16_1c(const DayanGatedProjectionConfig * config,
                                                      const float *                      attention,
                                                      const float *                      gate,
                                                      const uint16_t *                   weight,
                                                      float *                            output,
                                                      uint16_t *                  scratch) {
    dayan_acquire_config(config);
    const int status = ggml_dayan_matmul_4c_detail::run_gated_output_projection_f32_gate_4c<
        ggml_dayan_matmul_detail::Bf16Format>(config, attention, gate, weight, output, scratch);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_gated_output_f32_gate_bf16_4c(const DayanGatedProjectionConfig * config,
                                                      const float *                      attention,
                                                      const float *                      gate,
                                                      const uint16_t *                   weight,
                                                      float *                            output,
                                                      uint16_t *                  scratch) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_gated_output_projection_f32_gate_4c<
        ggml_dayan_matmul_detail::Bf16Format>(config, attention, gate, weight, output, scratch);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_gated_output_f32_gate_fp16_1c(const DayanGatedProjectionConfig * config,
                                                      const float *                      attention,
                                                      const float *                      gate,
                                                      const uint16_t *                   weight,
                                                      float *                            output,
                                                      uint16_t *                  scratch) {
    dayan_acquire_config(config);
    const int status = ggml_dayan_matmul_4c_detail::run_gated_output_projection_f32_gate_4c<
        ggml_dayan_matmul_detail::Fp16Format>(config, attention, gate, weight, output, scratch);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void project_gated_output_f32_gate_fp16_4c(const DayanGatedProjectionConfig * config,
                                                      const float *                      attention,
                                                      const float *                      gate,
                                                      const uint16_t *                   weight,
                                                      float *                            output,
                                                      uint16_t *                  scratch) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_4c_detail::initialize_resources();
    const int status = ggml_dayan_matmul_4c_detail::run_gated_output_projection_f32_gate_4c<
        ggml_dayan_matmul_detail::Fp16Format>(config, attention, gate, weight, output, scratch);
    DAYAN_PARAMS_IF(status < 0) {
        DAYAN_PARAMS_ERROR();
    }
}

__kernel__ void ssm_conv_f32_1c(const DayanSSMConvConfig * config,
                                const float *              input,
                                const float *              weight,
                                float *                    output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_ssm_conv(config, input, weight, output);
}

__kernel__ void ssm_conv_split_f32_1c(const DayanSSMConvConfig * config,
                                      const float *              state,
                                      const float *              weight,
                                      float *                    output,
                                      const float *              qkv,
                                      float *                    state_output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_ssm_conv(config, state, weight, output, qkv, state_output);
}

__kernel__ void residual_add_f32_1c(const DayanElementwiseConfig * config,
                                    const float *                  left,
                                    const float *                  right,
                                    float *                        output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_residual_add<Bf16Format, kDayanDataTypeF32, normalization_load_f32>(config, left, right, output);
}

__kernel__ void residual_add_bf16_1c(const DayanElementwiseConfig * config,
                                     const uint16_t *               left,
                                     const uint16_t *               right,
                                     uint16_t *                     output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_residual_add<Bf16Format, kDayanDataTypeBF16,
                     normalization_load_lowp<__tx_vec_cvt_fp32_bf16<0, 0, 0>>>(config, left, right, output);
}

__kernel__ void residual_add_fp16_1c(const DayanElementwiseConfig * config,
                                     const uint16_t *               left,
                                     const uint16_t *               right,
                                     uint16_t *                     output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_residual_add<Fp16Format, kDayanDataTypeF16,
                     normalization_load_lowp<__tx_vec_cvt_fp32_fp16<0, 0, 0>>>(config, left, right, output);
}

__kernel__ void elementwise_add_f32_1c(const DayanBinaryConfig * config,
                                       const float *             left,
                                       const float *             right,
                                       float *                   output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_binary_f32<__tx_vec_vv_fp32_add<0, 0, 16, 0>>(config, left, right, output);
}

__kernel__ void elementwise_mul_f32_1c(const DayanBinaryConfig * config,
                                       const float *             left,
                                       const float *             right,
                                       float *                   output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_binary_f32<__tx_vec_vv_fp32_mul<0, 0, 16, 0>>(config, left, right, output);
}

__kernel__ void elementwise_sub_f32_1c(const DayanBinaryConfig * config,
                                       const float *             left,
                                       const float *             right,
                                       float *                   output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_binary_f32<__tx_vec_vv_fp32_sub<0, 0, 16, 0>>(config, left, right, output);
}

__kernel__ void elementwise_div_f32_1c(const DayanBinaryConfig * config,
                                       const float *             left,
                                       const float *             right,
                                       float *                   output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_div_f32(config, left, right, output);
}

__kernel__ void scale_f32_1c(const DayanScaleConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_scale_f32(config, input, output);
}

__kernel__ void sigmoid_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<sigmoid_tile>(config, input, output);
}

__kernel__ void silu_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<silu_tile>(config, input, output);
}

__kernel__ void softplus_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<softplus_tile>(config, input, output);
}

__kernel__ void square_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<square_tile>(config, input, output);
}

__kernel__ void sqrt_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<sqrt_tile>(config, input, output);
}

__kernel__ void log_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<log_tile>(config, input, output);
}

__kernel__ void sin_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<sin_tile>(config, input, output);
}

__kernel__ void cos_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<cos_tile>(config, input, output);
}

__kernel__ void abs_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<abs_tile>(config, input, output);
}

__kernel__ void neg_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<neg_tile>(config, input, output);
}

__kernel__ void tanh_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<tanh_tile>(config, input, output);
}

__kernel__ void relu_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<relu_tile>(config, input, output);
}

__kernel__ void gelu_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<gelu_tile>(config, input, output);
}

__kernel__ void gelu_quick_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<gelu_quick_tile>(config, input, output);
}

__kernel__ void exp_f32_1c(const DayanElementwiseConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_unary_f32<exp_tile>(config, input, output);
}

__kernel__ void sum_f32_1c(const DayanReduceConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_reduce_rows_f32(config, input, output);
}

__kernel__ void sum_rows_f32_1c(const DayanReduceConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_reduce_rows_f32(config, input, output);
}

__kernel__ void mean_f32_1c(const DayanReduceConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_reduce_rows_f32(config, input, output);
}

__kernel__ void l2_norm_f32_1c(const DayanNormConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_l2_norm(config, input, output);
}

__kernel__ void get_rows_1c(const DayanRowsConfig * config, const void * source, const void * indices, void * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    const int status = run_get_rows(config, source, indices, output);
    if (status < 0) { dayan_thread_exit(status); }
}

__kernel__ void set_rows_1c(const DayanRowsConfig * config,
                            const float *           source,
                            const void *            indices,
                            void *                  destination) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_set_rows(config, source, indices, destination);
}

__kernel__ void copy_f32_1c(const DayanCopyConfig * config, const void * source, void * destination) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_copy(config, source, destination);
}

__kernel__ void repeat_1c(const DayanRepeatConfig * config, const void * source, void * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_repeat(config, source, output);
}

__kernel__ void set_1c(const DayanSetConfig * config, const void * base, const void * source, void * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_set(config, base, source, output);
}

__kernel__ void diag_f32_1c(const DayanLayoutConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_diag_f32(config, input, output);
}

__kernel__ void diag_mask_inf_f32_1c(const DayanLayoutConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_diag_mask_f32<0xff800000U>(config, input, output);
}

__kernel__ void diag_mask_zero_f32_1c(const DayanLayoutConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_diag_mask_f32<0U>(config, input, output);
}

__kernel__ void pad_f32_1c(const DayanLayoutConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_pad_f32<false>(config, input, output);
}

__kernel__ void pad_circular_f32_1c(const DayanLayoutConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_pad_f32<true>(config, input, output);
}

__kernel__ void pad_reflect_1d_f32_1c(const DayanLayoutConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_pad_reflect_1d_f32(config, input, output);
}

__kernel__ void roll_f32_1c(const DayanLayoutConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_roll_f32(config, input, output);
}

__kernel__ void add_id_f32_1c(const DayanAddIdConfig * config,
                              const float *            input,
                              const float *            bias,
                              const int32_t *          ids,
                              float *                  output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_add_id(config, input, bias, ids, output);
}

__kernel__ void argsort_f32_1c(const DayanSortConfig * config, const float * input, int32_t * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_sort<false>(config, input, output);
}

__kernel__ void qsa_score(const DayanQsaScoreConfig * config, const float * q, const float * k,
                          const float * weights, const uint16_t * mask, float * out) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_detail::run_qsa_score(config, q, k, weights, mask, out);
}

__kernel__ void qsa_mask(const DayanQsaMaskConfig * config, const void * keep, const int32_t * picks,
                         const float * score, const int32_t * blocks, const int32_t * tail, void * out) {
    dayan_acquire_config(config);
    ggml_dayan_matmul_detail::run_qsa_mask(config, keep, picks, score, blocks, tail, out);
}

__kernel__ void top_k_f32_1c(const DayanSortConfig * config, const float * input, int32_t * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_sort<true>(config, input, output);
}

__kernel__ void clamp_f32_1c(const DayanClampConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_clamp_f32(config, input, output);
}

__kernel__ void softmax_f32_1c(const DayanSoftmaxConfig * config,
                               const float *              input,
                               const void *               mask,
                               const float *              sinks,
                               float *                    output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_softmax_f32(config, input, mask, sinks, output);
}

__kernel__ void concat_1c(const DayanConcatConfig * config, const void * left, const void * right, void * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_concat(config, left, right, output);
}

__kernel__ void rope_f32_1c(const DayanRopeConfig * config,
                            const float *           input,
                            const int32_t *         positions,
                            const float *           freq_factors,
                            float *                 output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_rope_f32(config, input, positions, freq_factors, output);
}

__kernel__ void rms_norm_f32_1c(const DayanNormConfig * config, const void * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_rms_norm(config, input, output);
}

__kernel__ void norm_f32_1c(const DayanNormConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_norm(config, input, output);
}

__kernel__ void group_norm_f32_1c(const DayanGroupNormConfig * config, const float * input, float * output) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_group_norm(config, input, output);
}

__kernel__ void rms_norm_pipeline_1c(const DayanNormPipelineConfig * config,
                                     const void *                    left,
                                     const void *                    right,
                                     const float *                   scale,
                                     void *                          residual,
                                     float *                         rms,
                                     float *                         scaled,
                                     uint16_t *                      lowp) {
    dayan_acquire_config(config);
    using namespace ggml_dayan_matmul_detail;
    run_rms_norm_pipeline(config, left, right, scale, residual, rms, scaled, lowp);
}

#define DAYAN_DESC_URAM_BYTES(bytes)                                                                                \
    (((bytes) + DAYAN_URAM_ALLOCATION_GRANULE - 1U) & ~(DAYAN_URAM_ALLOCATION_GRANULE - 1U))
#define DAYAN_MATMUL_1C_DESC(kernel) \
    DAYAN_KERNEL_NAMED_RESOURCE_DESC(kernel, 3, 0, DAYAN_DESC_URAM_BYTES(MATMUL_DAYAN_1C_URAM_BYTES), 6, 1, 2, 0, 12, 0)
#define DAYAN_MATMUL_4C_DESC(kernel) \
    DAYAN_KERNEL_NAMED_RESOURCE_DESC(kernel, 3, MATMUL_DAYAN_4C_ATOMIC_BYTES, DAYAN_DESC_URAM_BYTES(MATMUL_DAYAN_4C_URAM_BYTES), 7, 1, 2, 0, 12, kDayanClusterResources)

DAYAN_MATMUL_1C_DESC(matmul_bf16_1c);
DAYAN_MATMUL_1C_DESC(matmul_inference_bf16_1c);
DAYAN_MATMUL_1C_DESC(matmul_fp16_1c);
DAYAN_MATMUL_1C_DESC(matmul_inference_fp16_1c);
DAYAN_MATMUL_4C_DESC(matmul_bf16_4c);
DAYAN_MATMUL_1C_DESC(matmul_mxfp4_1c);
DAYAN_KERNEL_NAMED_RESOURCE_DESC(moe_ffn_decode, 1, 0, DAYAN_DESC_URAM_BYTES(MATMUL_DAYAN_1C_URAM_BYTES), 2, 1, 1, 0, 4, 0);
DAYAN_KERNEL_NAMED_RESOURCE_DESC(mul_mat_id_mxfp4, 3, 0, DAYAN_DESC_URAM_BYTES(MATMUL_DAYAN_4C_URAM_BYTES), 6, 1, 2, 0, 12, 0);
DAYAN_MATMUL_1C_DESC(mul_mat_id_mxfp4_small);
DAYAN_KERNEL_NAMED_RESOURCE_DESC(matmul_mxfp4_4c, 3, MATMUL_DAYAN_4C_ATOMIC_BYTES, DAYAN_DESC_URAM_BYTES(MATMUL_DAYAN_4C_URAM_BYTES), 7, 1, 2, 0, 12, kDayanClusterResources);
DAYAN_KERNEL_TASK_DESC(quantize_mxfp4, 4, 2, 0, DAYAN_DESC_URAM_BYTES(640U * 1024U), 2, 0, 2, 0);
DAYAN_KERNEL_TASK_DESC(router_f32, 4, 2, 0, DAYAN_DESC_URAM_BYTES(512U * 1024U), 2, 2, 0, 0);
DAYAN_MATMUL_4C_DESC(matmul_inference_bf16_4c);
DAYAN_MATMUL_4C_DESC(matmul_fp16_4c);
DAYAN_MATMUL_4C_DESC(matmul_inference_fp16_4c);
DAYAN_MATMUL_1C_DESC(matmul_silu_bf16_1c);
DAYAN_MATMUL_4C_DESC(matmul_silu_bf16_4c);
DAYAN_MATMUL_1C_DESC(matmul_silu_inference_bf16_1c);
DAYAN_MATMUL_4C_DESC(matmul_silu_inference_bf16_4c);
DAYAN_MATMUL_1C_DESC(matmul_silu_fp16_1c);
DAYAN_MATMUL_4C_DESC(matmul_silu_fp16_4c);
DAYAN_MATMUL_1C_DESC(matmul_silu_inference_fp16_1c);
DAYAN_MATMUL_4C_DESC(matmul_silu_inference_fp16_4c);
DAYAN_MATMUL_1C_DESC(matmul_pair_bf16_1c);
DAYAN_MATMUL_4C_DESC(matmul_pair_bf16_4c);
DAYAN_MATMUL_1C_DESC(matmul_pair_fp16_1c);
DAYAN_MATMUL_4C_DESC(matmul_pair_fp16_4c);
DAYAN_MATMUL_1C_DESC(matmul_quantized_bf16_1c);
DAYAN_MATMUL_1C_DESC(matmul_quantized_inference_bf16_1c);
DAYAN_MATMUL_1C_DESC(matmul_quantized_fp16_1c);
DAYAN_MATMUL_1C_DESC(matmul_quantized_inference_fp16_1c);
DAYAN_MATMUL_4C_DESC(matmul_quantized_bf16_4c);
DAYAN_MATMUL_4C_DESC(matmul_quantized_inference_bf16_4c);
DAYAN_MATMUL_4C_DESC(matmul_quantized_fp16_4c);
DAYAN_MATMUL_4C_DESC(matmul_quantized_inference_fp16_4c);
DAYAN_MATMUL_1C_DESC(matmul_swiglu_bf16_1c);
DAYAN_MATMUL_1C_DESC(matmul_swiglu_inference_bf16_1c);
DAYAN_MATMUL_1C_DESC(matmul_swiglu_fp16_1c);
DAYAN_MATMUL_1C_DESC(matmul_swiglu_inference_fp16_1c);
DAYAN_MATMUL_1C_DESC(matmul_geglu_bf16_1c);
DAYAN_MATMUL_1C_DESC(matmul_geglu_inference_bf16_1c);
DAYAN_MATMUL_1C_DESC(matmul_geglu_fp16_1c);
DAYAN_MATMUL_1C_DESC(matmul_geglu_inference_fp16_1c);
DAYAN_MATMUL_4C_DESC(matmul_swiglu_bf16_4c);
DAYAN_MATMUL_4C_DESC(matmul_swiglu_inference_bf16_4c);
DAYAN_MATMUL_4C_DESC(matmul_swiglu_fp16_4c);
DAYAN_MATMUL_4C_DESC(matmul_swiglu_inference_fp16_4c);
DAYAN_MATMUL_4C_DESC(matmul_geglu_bf16_4c);
DAYAN_MATMUL_4C_DESC(matmul_geglu_inference_bf16_4c);
DAYAN_MATMUL_4C_DESC(matmul_geglu_fp16_4c);
DAYAN_MATMUL_4C_DESC(matmul_geglu_inference_fp16_4c);
DAYAN_MATMUL_1C_DESC(mul_mat_id_bf16_1c);
DAYAN_MATMUL_1C_DESC(mul_mat_id_fp16_1c);
DAYAN_MATMUL_4C_DESC(mul_mat_id_bf16_4c);
DAYAN_MATMUL_4C_DESC(mul_mat_id_fp16_4c);
DAYAN_MATMUL_1C_DESC(mul_mat_id_pair_bf16_1c);
DAYAN_MATMUL_4C_DESC(mul_mat_id_pair_bf16_4c);
DAYAN_MATMUL_1C_DESC(mul_mat_id_pair_fp16_1c);
DAYAN_MATMUL_4C_DESC(mul_mat_id_pair_fp16_4c);
DAYAN_MATMUL_1C_DESC(mul_mat_id_swiglu_bf16_1c);
DAYAN_MATMUL_1C_DESC(mul_mat_id_swiglu_fp16_1c);
DAYAN_MATMUL_1C_DESC(mul_mat_id_geglu_bf16_1c);
DAYAN_MATMUL_1C_DESC(mul_mat_id_geglu_fp16_1c);
DAYAN_MATMUL_4C_DESC(mul_mat_id_swiglu_bf16_4c);
DAYAN_MATMUL_4C_DESC(mul_mat_id_swiglu_fp16_4c);
DAYAN_MATMUL_4C_DESC(mul_mat_id_geglu_bf16_4c);
DAYAN_MATMUL_4C_DESC(mul_mat_id_geglu_fp16_4c);
DAYAN_KERNEL_RESOURCE_DESC_EX(flash_attention_bf16_1c, 1U, 6, DAYAN_KERNEL_RESOURCE_LOCKED_TASK, 0, DAYAN_DESC_URAM_BYTES(MATMUL_DAYAN_1C_URAM_BYTES),
                              6, 2, 2, 0, 26, 0);
DAYAN_KERNEL_RESOURCE_DESC_EX(flash_attention_fp16_1c, 1U, 6, DAYAN_KERNEL_RESOURCE_LOCKED_TASK, 0, DAYAN_DESC_URAM_BYTES(MATMUL_DAYAN_1C_URAM_BYTES),
                              6, 2, 2, 0, 26, 0);
#define DAYAN_TILED_PREFILL_DESC(kernel) \
    DAYAN_KERNEL_RESOURCE_DESC_EX(kernel, 1U, ggml_dayan_flash_attention_policy::kChildren, DAYAN_KERNEL_RESOURCE_LOCKED_TASK, 0, \
                                  DAYAN_DESC_URAM_BYTES(MATMUL_DAYAN_1C_URAM_BYTES), \
                                  6, ggml_dayan_flash_attention_policy::kMatContexts, 2, 0, ggml_dayan_flash_attention_policy::kLocalResources, 0)
DAYAN_TILED_PREFILL_DESC(flash_attention_prefill_bf16_1c);
DAYAN_TILED_PREFILL_DESC(flash_attention_prefill_fp16_1c);
#undef DAYAN_TILED_PREFILL_DESC

#define DAYAN_PACKED_DECODE_DESC(kernel) \
    DAYAN_KERNEL_RESOURCE_DESC_EX(kernel, 1U, ggml_dayan_flash_decode::kThreads, DAYAN_KERNEL_RESOURCE_LOCKED_TASK, 0, \
                                  DAYAN_DESC_URAM_BYTES(ggml_dayan_flash_decode::kUramBytes), \
                                  ggml_dayan_flash_decode::kLsuGroups, ggml_dayan_flash_decode::kMatGroups, \
                                  ggml_dayan_flash_decode::kVecGroups, 0, ggml_dayan_flash_decode::kResources, 0)
DAYAN_PACKED_DECODE_DESC(flash_attention_decode_bf16_1c);
DAYAN_PACKED_DECODE_DESC(flash_attention_decode_fp16_1c);
#undef DAYAN_PACKED_DECODE_DESC

DAYAN_KERNEL_RESOURCE_DESC_EX(flash_attention_bf16_4c, 1U, 6, 0, sizeof(DayanClusterState), DAYAN_DESC_URAM_BYTES(1536U * 1024U),
                              6, 2, 2, 0, 26, kDayanClusterResources);
DAYAN_KERNEL_RESOURCE_DESC_EX(flash_attention_fp16_4c, 1U, 6, 0, sizeof(DayanClusterState), DAYAN_DESC_URAM_BYTES(1536U * 1024U),
                              6, 2, 2, 0, 26, kDayanClusterResources);
DAYAN_KERNEL_RESOURCE_DESC_EX(flash_attention_decode_bf16_4c, 1U, 6, 0, sizeof(DayanClusterState), DAYAN_DESC_URAM_BYTES(1536U * 1024U),
                              6, 2, 2, 0, 26, kDayanClusterResources);
DAYAN_KERNEL_RESOURCE_DESC_EX(flash_attention_decode_fp16_4c, 1U, 6, 0, sizeof(DayanClusterState), DAYAN_DESC_URAM_BYTES(1536U * 1024U),
                              6, 2, 2, 0, 26, kDayanClusterResources);
DAYAN_KERNEL_TASK_DESC(gated_delta_net_f32_1c, 4, 2, 0,
                       DAYAN_DESC_URAM_BYTES(DAYAN_GATED_DELTA_NET_URAM_BYTES), 2, 0, 2, 0);
DAYAN_KERNEL_NAMED_RESOURCE_TASK_DESC(gated_delta_net_chunk_f32_1c, 2, 2, 0,
                                     DAYAN_DESC_URAM_BYTES(DAYAN_GATED_DELTA_NET_CHUNK_URAM_BYTES), 3, 2, 3, 0, 4, 0);
DAYAN_MATMUL_1C_DESC(project_qg_bf16_1c);
DAYAN_MATMUL_1C_DESC(project_qg_fp16_1c);
DAYAN_MATMUL_4C_DESC(project_qg_bf16_4c);
DAYAN_MATMUL_4C_DESC(project_qg_fp16_4c);
DAYAN_MATMUL_1C_DESC(project_k_bf16_1c);
DAYAN_MATMUL_1C_DESC(project_k_fp16_1c);
DAYAN_MATMUL_4C_DESC(project_k_bf16_4c);
DAYAN_MATMUL_4C_DESC(project_k_fp16_4c);
DAYAN_MATMUL_1C_DESC(project_v_bf16_1c);
DAYAN_MATMUL_1C_DESC(project_v_fp16_1c);
DAYAN_MATMUL_4C_DESC(project_v_bf16_4c);
DAYAN_MATMUL_4C_DESC(project_v_fp16_4c);
DAYAN_MATMUL_1C_DESC(project_k_cache_bf16_1c);
DAYAN_MATMUL_1C_DESC(project_k_cache_fp16_1c);
DAYAN_MATMUL_4C_DESC(project_k_cache_bf16_4c);
DAYAN_MATMUL_4C_DESC(project_k_cache_fp16_4c);
DAYAN_MATMUL_1C_DESC(project_v_cache_bf16_1c);
DAYAN_MATMUL_1C_DESC(project_v_cache_fp16_1c);
DAYAN_MATMUL_4C_DESC(project_v_cache_bf16_4c);
DAYAN_MATMUL_4C_DESC(project_v_cache_fp16_4c);
DAYAN_MATMUL_1C_DESC(project_gated_output_bf16_1c);
DAYAN_MATMUL_1C_DESC(project_gated_output_fp16_1c);
DAYAN_MATMUL_4C_DESC(project_gated_output_bf16_4c);
DAYAN_MATMUL_4C_DESC(project_gated_output_fp16_4c);
DAYAN_MATMUL_1C_DESC(project_gated_output_f32_gate_bf16_1c);
DAYAN_MATMUL_4C_DESC(project_gated_output_f32_gate_bf16_4c);
DAYAN_MATMUL_1C_DESC(project_gated_output_f32_gate_fp16_1c);
DAYAN_MATMUL_4C_DESC(project_gated_output_f32_gate_fp16_4c);
DAYAN_KERNEL_TASK_DESC(ssm_conv_f32_1c, 4, 2, 0, DAYAN_DESC_URAM_BYTES(DAYAN_SSM_CONV_TASK_URAM_BYTES),
                       4, 0, 2, 0);
DAYAN_KERNEL_TASK_DESC(ssm_conv_split_f32_1c, 4, 2, 0, DAYAN_DESC_URAM_BYTES(DAYAN_SSM_CONV_TASK_URAM_BYTES),
                       4, 0, 2, 0);
#define DAYAN_NATIVE_WORKER_DESC(kernel) \
    DAYAN_KERNEL_TASK_DESC(kernel, 4, 2, 0, DAYAN_DESC_URAM_BYTES(DAYAN_NATIVE_TASK_URAM_BYTES), 4, 0, 2, 0)
#define DAYAN_NATIVE_KERNEL_DESC(kernel) \
    DAYAN_KERNEL_TASK_DESC(kernel, 4, 0, 0, DAYAN_DESC_URAM_BYTES(DAYAN_NATIVE_TASK_URAM_BYTES), 2, 0, 1, 0)

DAYAN_NATIVE_WORKER_DESC(residual_add_f32_1c);
DAYAN_NATIVE_WORKER_DESC(residual_add_bf16_1c);
DAYAN_NATIVE_WORKER_DESC(residual_add_fp16_1c);
DAYAN_NATIVE_WORKER_DESC(elementwise_add_f32_1c);
DAYAN_NATIVE_WORKER_DESC(elementwise_mul_f32_1c);
DAYAN_NATIVE_WORKER_DESC(elementwise_sub_f32_1c);
DAYAN_NATIVE_WORKER_DESC(elementwise_div_f32_1c);
DAYAN_NATIVE_WORKER_DESC(scale_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(sigmoid_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(silu_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(softplus_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(square_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(sqrt_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(log_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(sin_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(cos_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(abs_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(neg_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(tanh_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(relu_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(gelu_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(gelu_quick_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(exp_f32_1c);
DAYAN_NATIVE_WORKER_DESC(sum_f32_1c);
DAYAN_NATIVE_WORKER_DESC(sum_rows_f32_1c);
DAYAN_NATIVE_WORKER_DESC(mean_f32_1c);
DAYAN_NATIVE_WORKER_DESC(l2_norm_f32_1c);
DAYAN_KERNEL_TASK_DESC(get_rows_1c, 4, 2, 0, DAYAN_DESC_URAM_BYTES(DAYAN_GET_ROWS_URAM_BYTES), 4, 0, 2, 0);
DAYAN_NATIVE_WORKER_DESC(set_rows_1c);
DAYAN_NATIVE_WORKER_DESC(copy_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(repeat_1c);
DAYAN_NATIVE_KERNEL_DESC(set_1c);
DAYAN_NATIVE_KERNEL_DESC(diag_f32_1c);
DAYAN_NATIVE_WORKER_DESC(diag_mask_inf_f32_1c);
DAYAN_NATIVE_WORKER_DESC(diag_mask_zero_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(pad_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(pad_circular_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(pad_reflect_1d_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(roll_f32_1c);
DAYAN_NATIVE_WORKER_DESC(add_id_f32_1c);
DAYAN_NATIVE_WORKER_DESC(clamp_f32_1c);
DAYAN_NATIVE_WORKER_DESC(softmax_f32_1c);
DAYAN_NATIVE_KERNEL_DESC(concat_1c);
DAYAN_NATIVE_WORKER_DESC(rope_f32_1c);
DAYAN_NATIVE_WORKER_DESC(group_norm_f32_1c);
DAYAN_KERNEL_TASK_DESC(rms_norm_f32_1c, 4, 2, 0, DAYAN_DESC_URAM_BYTES(DAYAN_NORM_TASK_URAM_BYTES), 4, 0, 2, 0);
DAYAN_KERNEL_TASK_DESC(norm_f32_1c, 4, 2, 0, DAYAN_DESC_URAM_BYTES(DAYAN_NORM_TASK_URAM_BYTES), 4, 0, 2, 0);
DAYAN_KERNEL_TASK_DESC(rms_norm_pipeline_1c, 4, 2, 0, DAYAN_DESC_URAM_BYTES(DAYAN_NORM_TASK_URAM_BYTES), 4, 0, 2, 0);

#undef DAYAN_NATIVE_KERNEL_DESC
#undef DAYAN_NATIVE_WORKER_DESC

DAYAN_KERNEL_TASK_DESC(argsort_f32_1c, 4, 2, 0, DAYAN_DESC_URAM_BYTES(DAYAN_SORT_TASK_URAM_BYTES), 4, 0, 2, 0);
DAYAN_KERNEL_TASK_DESC(qsa_score, 4, 0, 0, DAYAN_DESC_URAM_BYTES(kDayanQsaScoreUram), 2, 0, 1, 0);
DAYAN_KERNEL_TASK_DESC(qsa_mask, 4, 0, 0, DAYAN_DESC_URAM_BYTES(kDayanQsaMaskUram), 2, 0, 0, 0);
DAYAN_KERNEL_TASK_DESC(top_k_f32_1c, 4, 2, 0, DAYAN_DESC_URAM_BYTES(DAYAN_SORT_TASK_URAM_BYTES), 4, 0, 2, 0);

#undef DAYAN_MATMUL_4C_DESC
#undef DAYAN_MATMUL_1C_DESC
#undef DAYAN_DESC_URAM_BYTES
