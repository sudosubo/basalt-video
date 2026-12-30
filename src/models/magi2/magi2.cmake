# src/models/magi2/magi2.cmake - MAGI-2 DiT model adapter, CUDA kernels, and tests.

add_library(basalt_streaming STATIC
    src/streaming/cyclic_streamer.cpp
    src/streaming/tier_planner.cpp
)
target_include_directories(basalt_streaming PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(basalt_streaming PUBLIC platform warnings ${_gpu_runtime_target})


add_library(basalt_diffusion STATIC
    src/diffusion/lora_manager.cpp
    src/diffusion/euler_sampler.cpp
)
target_include_directories(basalt_diffusion PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(basalt_diffusion PUBLIC core platform cublas_library warnings ${_gpu_runtime_target})

add_library(magi2_kernels STATIC
    src/models/magi2/mhl_moe.cu
    src/models/magi2/mhc_ops.cu
    src/models/magi2/rope_ops.cu
    src/models/magi2/gqa_sink_attn.cu
)
target_include_directories(magi2_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(magi2_kernels PUBLIC prefill_fp4 kernels platform warnings ${_gpu_runtime_target})

add_library(model_magi2 STATIC
    src/models/magi2/adapter.cpp
    src/models/magi2/blas_ops.cpp
    src/models/magi2/dit_blocks.cpp
    src/models/magi2/magi2_engine.cpp
)
target_include_directories(model_magi2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(model_magi2 PUBLIC
    model
    basalt_streaming
    basalt_diffusion
    magi2_kernels
    prefill_fp4
    kernels
    core
    cublas_library
    ${_gpu_runtime_target}
)


add_executable(basalt-magi2
    tools/magi2_cli.cpp
)
target_include_directories(basalt-magi2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(basalt-magi2 PRIVATE model_magi2 basalt_diffusion basalt_streaming platform ${_gpu_runtime_target})

if(BUILD_TESTING)
    add_executable(magi2_scaffold_test
        tests/magi2/magi2_scaffold_test.cpp
    )
    target_include_directories(magi2_scaffold_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(magi2_scaffold_test PRIVATE model_magi2 basalt_streaming ${_gpu_runtime_target})
    basalt_cpu_test(NAME magi2_scaffold COMMAND magi2_scaffold_test)

    add_executable(test_streaming_bench
        tests/magi2/test_streaming_bench.cpp
    )
    target_include_directories(test_streaming_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
    target_link_libraries(test_streaming_bench PRIVATE basalt_streaming model_file platform ${_gpu_runtime_target})
    basalt_gpu_test(NAME magi2_streaming_bench COMMAND test_streaming_bench)

    add_executable(test_layer2_moe_parity
        tests/magi2/test_layer2_moe_parity.cpp
    )
    target_include_directories(test_layer2_moe_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
    target_link_libraries(test_layer2_moe_parity PRIVATE model_magi2 basalt_streaming model_file platform ${_gpu_runtime_target})
    basalt_gpu_test(NAME magi2_layer2_moe_parity COMMAND test_layer2_moe_parity)

    add_executable(test_dit_blocks_parity
        tests/magi2/test_dit_blocks_parity.cpp
    )
    target_include_directories(test_dit_blocks_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
    target_link_libraries(test_dit_blocks_parity PRIVATE model_magi2 basalt_streaming model_file platform ${_gpu_runtime_target})
    basalt_gpu_test(NAME magi2_dit_ops_parity COMMAND test_dit_blocks_parity)

    add_executable(test_lora_tier_parity
        tests/magi2/test_lora_tier_parity.cpp
    )
    target_include_directories(test_lora_tier_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
    target_link_libraries(test_lora_tier_parity PRIVATE basalt_diffusion basalt_streaming model_magi2 platform ${_gpu_runtime_target})
    basalt_gpu_test(NAME magi2_lora_tier_parity COMMAND test_lora_tier_parity)

    add_executable(test_euler_40layer_parity
        tests/magi2/test_euler_40layer_parity.cpp
    )
    target_include_directories(test_euler_40layer_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_euler_40layer_parity PRIVATE basalt_diffusion ${_gpu_runtime_target})
    basalt_cpu_test(NAME magi2_euler_40layer_parity COMMAND test_euler_40layer_parity)

    add_executable(test_batch_fbc_parity
        tests/magi2/test_batch_fbc_parity.cpp
    )
    target_include_directories(test_batch_fbc_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
    target_link_libraries(test_batch_fbc_parity PRIVATE model_magi2 basalt_diffusion basalt_streaming model_file platform ${_gpu_runtime_target})
    basalt_gpu_test(NAME magi2_batch_fbc_parity COMMAND test_batch_fbc_parity)
endif()
