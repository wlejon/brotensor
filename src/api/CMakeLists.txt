set(BROTENSOR_API_NATIVE_SOURCES
    api.cpp
    native_tensor_core.cpp
    native_tensor_ops.cpp
    native_tensor_nn.cpp
    native_tensor_attention.cpp
    native_tensor_safetensors.cpp
    native_tensor_batched.cpp
    native_tensor_attn2.cpp
    native_tensor_audio.cpp
    native_tensor_audio_b.cpp
    native_tensor_conv.cpp
    native_tensor_int8.cpp
    native_tensor_misc.cpp
    native_tensor_extra.cpp
    native_tensor_extra_nn.cpp
    native_tensor_extra_conv.cpp
    native_tensor_gguf.cpp
    native_tensor_ops_ext.cpp
)

if(TARGET bronze::runtime_shared AND TARGET brotensor)
    set(BROTENSOR_API_COMPILED_JS ON PARENT_SCOPE)
endif()

add_library(brotensor_api STATIC
    ${BROTENSOR_API_NATIVE_SOURCES}
)

target_include_directories(brotensor_api PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)

target_link_libraries(brotensor_api PUBLIC
    brotensor
    bronze::runtime_shared
)
