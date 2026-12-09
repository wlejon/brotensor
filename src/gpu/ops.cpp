#include "ops.h"

namespace brotensor::gpu {

void fill_vtable(detail::OpsVTable& v) {
    fill_vtable_elementwise(v);
    fill_vtable_norm(v);
    fill_vtable_reduce(v);
    fill_vtable_delta(v);
    fill_vtable_moe(v);
    fill_vtable_loss(v);
    fill_vtable_copy(v);
    fill_vtable_rope(v);
    fill_vtable_misc(v);
    fill_vtable_sampling(v);
    fill_vtable_gnorm(v);
    fill_vtable_spatial(v);
    fill_vtable_lstm(v);
    fill_vtable_linear(v);
    fill_vtable_attention_dense(v);
    fill_vtable_attention_bwd(v);
    fill_vtable_attention_flash(v);
    fill_vtable_attention_flash_bwd(v);
    fill_vtable_diffusion(v);
    fill_vtable_conv(v);
    fill_vtable_vision(v);
    fill_vtable_quant(v);
    fill_vtable_audio(v);
    fill_vtable_spectral(v);
    fill_vtable_filtered_lrelu(v);
    fill_vtable_resblock(v);
}

}  // namespace brotensor::gpu
