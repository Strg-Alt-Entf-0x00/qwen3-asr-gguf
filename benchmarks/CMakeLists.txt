add_executable(benchmark_qwen3_asr
    benchmark_audio_wav.cpp
    benchmark_qwen3_asr.cpp
)
target_include_directories(benchmark_qwen3_asr PRIVATE
    "${PROJECT_SOURCE_DIR}/src/core"
)
target_link_libraries(benchmark_qwen3_asr PRIVATE qwen3_asr_core)
target_compile_features(benchmark_qwen3_asr PRIVATE cxx_std_20)
target_compile_definitions(benchmark_qwen3_asr PRIVATE
    qwen3_asr=qwen3_asr_core
    QWEN3_ASR_BENCHMARK_BACKEND="${QWEN3_ASR_BACKEND}"
    QWEN3_ASR_BENCHMARK_VERSION="${PROJECT_VERSION}"
)

if(MSVC)
    target_compile_options(benchmark_qwen3_asr PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(benchmark_qwen3_asr PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(WIN32)
    foreach(_runtime_target IN ITEMS qwen3_asr ggml ggml-base ggml-cpu ggml-cuda ggml-vulkan)
        if(TARGET "${_runtime_target}")
            add_custom_command(TARGET benchmark_qwen3_asr POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:${_runtime_target}>"
                    "$<TARGET_FILE_DIR:benchmark_qwen3_asr>"
                VERBATIM
            )
        endif()
    endforeach()
endif()

if(BUILD_TESTING)
    add_test(NAME benchmark_qwen3_asr_help COMMAND benchmark_qwen3_asr --help)
endif()
