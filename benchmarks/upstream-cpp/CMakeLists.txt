cmake_minimum_required(VERSION 3.21)
project(qwen3_asr_upstream_benchmark LANGUAGES C CXX)

set(QWEN3_ASR_CPP_SOURCE_DIR "" CACHE PATH "Pinned qwen3-asr.cpp source directory")
if(NOT EXISTS "${QWEN3_ASR_CPP_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "Set QWEN3_ASR_CPP_SOURCE_DIR to the fetched pinned qwen3-asr.cpp checkout.")
endif()

set(QWEN3_ASR_TEST OFF CACHE BOOL "" FORCE)
set(QWEN3_ASR_TIMING OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

execute_process(
    COMMAND git -C "${QWEN3_ASR_CPP_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE QWEN3_ASR_CPP_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
execute_process(
    COMMAND git -C "${QWEN3_ASR_CPP_SOURCE_DIR}/ggml" rev-parse HEAD
    OUTPUT_VARIABLE QWEN3_ASR_CPP_GGML_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)

if(GGML_CUDA)
    set(QWEN3_ASR_CPP_BACKEND "CUDA")
elseif(GGML_VULKAN)
    set(QWEN3_ASR_CPP_BACKEND "VULKAN")
else()
    set(QWEN3_ASR_CPP_BACKEND "CPU")
endif()

add_subdirectory("${QWEN3_ASR_CPP_SOURCE_DIR}" upstream)

add_executable(benchmark_qwen3_asr_upstream benchmark_qwen3_asr_upstream.cpp)
target_link_libraries(benchmark_qwen3_asr_upstream PRIVATE qwen3-asr)
target_compile_features(benchmark_qwen3_asr_upstream PRIVATE cxx_std_20)
target_compile_definitions(benchmark_qwen3_asr_upstream PRIVATE
    QWEN3_ASR_CPP_COMMIT="${QWEN3_ASR_CPP_COMMIT}"
    QWEN3_ASR_CPP_GGML_COMMIT="${QWEN3_ASR_CPP_GGML_COMMIT}"
    QWEN3_ASR_CPP_BACKEND="${QWEN3_ASR_CPP_BACKEND}"
)

if(WIN32)
    foreach(_runtime_target IN ITEMS qwen3-asr ggml ggml-base ggml-cpu ggml-cuda ggml-vulkan)
        if(TARGET "${_runtime_target}")
            add_custom_command(TARGET benchmark_qwen3_asr_upstream POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:${_runtime_target}>"
                    "$<TARGET_FILE_DIR:benchmark_qwen3_asr_upstream>"
                VERBATIM
            )
        endif()
    endforeach()
endif()

if(MSVC)
    target_compile_options(benchmark_qwen3_asr_upstream PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(benchmark_qwen3_asr_upstream PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
    add_test(
        NAME benchmark_qwen3_asr_upstream_help
        COMMAND benchmark_qwen3_asr_upstream --help
    )
endif()
