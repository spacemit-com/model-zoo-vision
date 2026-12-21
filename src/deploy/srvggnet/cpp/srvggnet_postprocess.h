/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef SRVGGNET_POSTPROCESS_H
#define SRVGGNET_POSTPROCESS_H

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace vision_deploy {
namespace detail {

inline void srvggnet_float_to_u8_scalar(const float* src, uint8_t* dst, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (!(src[i] > 0.0F)) {
            dst[i] = 0;
            continue;
        }
        const float scaled = std::min(src[i], 1.0F) * 255.0F;
        const int integral = static_cast<int>(scaled);
        const float fraction = scaled - static_cast<float>(integral);
        // Round ties to even as in the original pipeline.
        dst[i] = static_cast<uint8_t>(integral + (fraction > 0.5F || (fraction == 0.5F && (integral & 1))));
    }
}

inline void srvggnet_float_to_u8(const float* src, uint8_t* dst, size_t count) {
#if defined(__riscv_vector)
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m4(count);
        auto values = __riscv_vle32_v_f32m4(src, vl);
        // Clamp, including NaN -> 0, then keep the reference float32 scale and rounding.
        values = __riscv_vfmax_vf_f32m4(values, 0.0F, vl);
        values = __riscv_vfmin_vf_f32m4(values, 1.0F, vl);
        values = __riscv_vfmul_vf_f32m4(values, 255.0F, vl);
        const auto rounded = __riscv_vfncvt_xu_f_w_u16m2_rm(values, __RISCV_FRM_RNE, vl);
        const auto pixels = __riscv_vncvt_x_x_w_u8m1(rounded, vl);
        __riscv_vse8_v_u8m1(dst, pixels, vl);
        src += vl;
        dst += vl;
        count -= vl;
    }
#else
    srvggnet_float_to_u8_scalar(src, dst, count);
#endif
}

}  // namespace detail
}  // namespace vision_deploy

#endif  // SRVGGNET_POSTPROCESS_H
