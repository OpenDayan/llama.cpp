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
// Included with MEGA_GRAPH_BEGIN, MEGA_STEP, and MEGA_GRAPH_END defined.
#define MEGA_FFN_FUSED
#define MEGA_MXFP4
MEGA_GRAPH_BEGIN(Qwen35DenseMxfp4LinearFfn, kDayanMegaQwen35DenseMxfp4LinearFfn, false, true)
#include "linear.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
MEGA_GRAPH_BEGIN(Qwen35DenseMxfp4FullFfn, kDayanMegaQwen35DenseMxfp4FullFfn, false, false)
#include "full.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_MXFP4

#define MEGA_GDN_Z_GATE
MEGA_GRAPH_BEGIN(Qwen35DenseBf16LinearGdnFfn, kDayanMegaQwen35DenseBf16LinearGdnFfn, false, true)
#include "linear.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_GDN_Z_GATE
MEGA_GRAPH_BEGIN(Qwen35DenseBf16LinearFfn, kDayanMegaQwen35DenseBf16LinearFfn, false, true)
#include "linear.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
MEGA_GRAPH_BEGIN(Qwen35DenseBf16FullFfn, kDayanMegaQwen35DenseBf16FullFfn, false, false)
#include "full.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
#define MEGA_GDN_Z_GATE
MEGA_GRAPH_BEGIN(Qwen35MoeLinearGdnFfn, kDayanMegaQwen35MoeLinearGdnFfn, true, true)
#include "linear.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_GDN_Z_GATE
MEGA_GRAPH_BEGIN(Qwen35MoeLinearFfn, kDayanMegaQwen35MoeLinearFfn, true, true)
#include "linear.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
MEGA_GRAPH_BEGIN(Qwen35MoeFullFfn, kDayanMegaQwen35MoeFullFfn, true, false)
#include "full.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_FFN_FUSED

#define MEGA_MXFP4
MEGA_GRAPH_BEGIN(Qwen35DenseMxfp4Linear, kDayanMegaQwen35DenseMxfp4Linear, false, true)
#include "linear.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
MEGA_GRAPH_BEGIN(Qwen35DenseMxfp4Full, kDayanMegaQwen35DenseMxfp4Full, false, false)
#include "full.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_MXFP4

MEGA_GRAPH_BEGIN(Qwen35DenseBf16Linear, kDayanMegaQwen35DenseBf16Linear, false, true)
#include "linear.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
MEGA_GRAPH_BEGIN(Qwen35DenseBf16Full, kDayanMegaQwen35DenseBf16Full, false, false)
#include "full.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
// Prefill MoE layers with the weighted sum in one step.  Tried before the two graphs below,
// which keep the separate multiply and additions as the fallback.
#define MEGA_MOE_SUM
MEGA_GRAPH_BEGIN(Qwen35MoeLinearSum, kDayanMegaQwen35MoeLinearSum, true, true)
#include "linear.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
MEGA_GRAPH_BEGIN(Qwen35MoeFullSum, kDayanMegaQwen35MoeFullSum, true, false)
#include "full.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_MOE_SUM
MEGA_GRAPH_BEGIN(Qwen35MoeLinear, kDayanMegaQwen35MoeLinear, true, true)
#include "linear.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
MEGA_GRAPH_BEGIN(Qwen35MoeFull, kDayanMegaQwen35MoeFull, true, false)
#include "full.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()

// Qwen2 layers (BF16, single core).  Decode tries the fused FFN first; prefill, and decode with
// GGML_DAYAN_FUSED_FFN=0, take the second graph.  GGML_DAYAN_QWEN2_MEGA=0 disables both.
#define MEGA_FFN_FUSED
MEGA_GRAPH_BEGIN(Qwen2DenseBf16Ffn, kDayanMegaQwen2DenseBf16Ffn, false, false)
#include "qwen2.inc"
MEGA_GRAPH_END()
#undef MEGA_FFN_FUSED
MEGA_GRAPH_BEGIN(Qwen2DenseBf16, kDayanMegaQwen2DenseBf16, false, false)
#include "qwen2.inc"
MEGA_GRAPH_END()

// Cache views use a gather and copy only when recurrent cells move.
#define MEGA_FFN_FUSED
#define MEGA_RS_MOVE
MEGA_GRAPH_BEGIN(Qwen35MoeLinearMoveFfn, kDayanMegaQwen35MoeLinearMoveFfn, true, true)
#include "linear.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_RS_MOVE
#define MEGA_RS_IN_PLACE
MEGA_GRAPH_BEGIN(Qwen35MoeLinearInPlaceFfn, kDayanMegaQwen35MoeLinearInPlaceFfn, true, true)
#include "linear.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_RS_IN_PLACE
#define MEGA_CROP
MEGA_GRAPH_BEGIN(Qwen35MoeFullCropFfn, kDayanMegaQwen35MoeFullCropFfn, true, false)
#include "full.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_CROP
#undef MEGA_FFN_FUSED
#define MEGA_MOE_SUM
#define MEGA_RS_MOVE
MEGA_GRAPH_BEGIN(Qwen35MoeLinearMoveSum, kDayanMegaQwen35MoeLinearMoveSum, true, true)
#include "linear.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_RS_MOVE
#define MEGA_RS_IN_PLACE
MEGA_GRAPH_BEGIN(Qwen35MoeLinearInPlaceSum, kDayanMegaQwen35MoeLinearInPlaceSum, true, true)
#include "linear.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_RS_IN_PLACE
#define MEGA_CROP
MEGA_GRAPH_BEGIN(Qwen35MoeFullCropSum, kDayanMegaQwen35MoeFullCropSum, true, false)
#include "full.inc"
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_CROP
#undef MEGA_MOE_SUM

#define MEGA_MXFP4
#define MEGA_FFN_FUSED
#define MEGA_CROP
MEGA_GRAPH_BEGIN(Qwen35DenseMxfp4FullCropFfn, kDayanMegaQwen35DenseMxfp4FullCropFfn, false, false)
#include "full.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_CROP
#define MEGA_RS_MOVE
MEGA_GRAPH_BEGIN(Qwen35DenseMxfp4LinearMoveFfn, kDayanMegaQwen35DenseMxfp4LinearMoveFfn, false, true)
#include "linear.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_RS_MOVE
#define MEGA_RS_IN_PLACE
MEGA_GRAPH_BEGIN(Qwen35DenseMxfp4LinearInPlaceFfn, kDayanMegaQwen35DenseMxfp4LinearInPlaceFfn, false, true)
#include "linear.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_RS_IN_PLACE
#undef MEGA_FFN_FUSED
#define MEGA_RS_MOVE
MEGA_GRAPH_BEGIN(Qwen35DenseMxfp4LinearMove, kDayanMegaQwen35DenseMxfp4LinearMove, false, true)
#include "linear.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_RS_MOVE
#define MEGA_RS_IN_PLACE
MEGA_GRAPH_BEGIN(Qwen35DenseMxfp4LinearInPlace, kDayanMegaQwen35DenseMxfp4LinearInPlace, false, true)
#include "linear.inc"
#include "dense-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_RS_IN_PLACE
#undef MEGA_MXFP4

// HC supplies the mixed input and applies the residual outside the MoE block.
#define MEGA_MOE_FFN_ONLY
#define MEGA_FFN_FUSED
MEGA_GRAPH_BEGIN(MoeFfnDecode, kDayanMegaMoeFfnDecode, true, false)
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_FFN_FUSED
#define MEGA_MOE_SUM
MEGA_GRAPH_BEGIN(MoeFfnSum, kDayanMegaMoeFfnSum, true, false)
#include "moe-ffn.inc"
MEGA_GRAPH_END()
#undef MEGA_MOE_SUM
#undef MEGA_MOE_FFN_ONLY

#include "qwen4.inc"
