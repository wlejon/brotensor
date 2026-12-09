#pragma once

// Internal helpers shared across the Metal backend translation units.
// NOT installed; not part of the public API.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <brotensor/tensor.h>

// The custom-kernel surface — device(), queue(), new_command_buffer(),
// pool_lookup[_offset](), buffer_for(), buffer_offset_for(), set_tensor(),
// compile_pipeline() — is the public, installed half of this header. The
// declarations below are the internal-only remainder (pool mutation,
// compile-pipeline archive flushing, the cuda_* lifecycle hooks).
#include <brotensor/metal_interop.h>

#include "mtl_profile.h"   // compute_encoder / blit_encoder: every op's pass

#include <cstddef>

namespace brotensor {

// ─── Metal backend runtime (internal) ──────────────────────────────────────
//
// The public runtime surface (init / sync / DeviceScope) lives in
// <brotensor/runtime.h> and src/init.cpp. These are the Metal backend's own
// private lifecycle hooks, kept under the historical `cuda_*` names for
// source continuity with the op .mm files. Declared here (not in any public
// header) so the op TUs can call cuda_init() lazily.
void  cuda_init();
void  cuda_sync();
void  cuda_set_stream(void* stream);
void* cuda_current_stream();
void  cuda_stream_sync(void* stream);
void  cuda_check_throw(int err, const char* expr_text,
                       const char* file, int line);

} // namespace brotensor

namespace brotensor::metal_impl {

// Pool mutation. The pool maps (data_ptr → MTLBuffer); device(), queue(),
// new_command_buffer(), pool_lookup[_offset]() and the buffer_for /
// set_tensor helpers are declared in <brotensor/metal_interop.h>. These two
// mutators stay internal — only tensor.mm's AllocVTable touches the pool.
void  pool_register(void* data_ptr, id<MTLBuffer> buf);
void  pool_release(void* data_ptr);

// The pooled buffer a raw device-pointer operand (a mask, indices, offsets)
// lives in, with its byte offset in `ofs`. A null `p` is "no operand": nil,
// offset 0. A non-null `p` no pooled buffer contains — a host pointer, or one
// from another backend or already freed — throws "brotensor: <op>: <name> is
// not a Metal device pointer" rather than leaving the op to bind some other
// buffer in its place.
id<MTLBuffer> pool_require(const void* p, NSUInteger& ofs,
                           const char* op, const char* name);

// Flush any newly compiled compute pipelines to the on-disk MTLBinaryArchive.
void flush_pipeline_archive();

} // namespace brotensor::metal_impl
