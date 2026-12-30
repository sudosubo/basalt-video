# src/models/magi2/magi2.cmake - MAGI-2 DiT model adapter, CUDA MHL-MoE kernels, and tests.

add_library(basalt_streaming STATIC
    src/streaming/cyclic_streamer.cpp
)
target_include_directories(basalt_streaming PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(basalt_streaming PUBLIC platform warnings ${_gpu_runtime_target})

add_library(magi2_kernels STATIC
    src/models/magi2/mhl_moe.cu
)
target_include_directories(magi2_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(magi2_kernels PUBLIC prefill_fp4 kernels warnings ${_gpu_runtime_target})

add_library(model_magi2 STATIC
    src/models/magi2/adapter.cpp
)
target_include_directories(model_magi2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model_magi2 PUBLIC
    model
    basalt_streaming
    magi2_kernels
    prefill_fp4
    kernels
    core
    ${_gpu_runtime_target}
)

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
endif()
