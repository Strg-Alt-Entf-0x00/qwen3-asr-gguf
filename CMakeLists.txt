cmake_minimum_required(VERSION 3.21)

project(qwen3-asr-gguf VERSION 0.1.0 LANGUAGES C CXX)

include(FetchContent)
include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

if(POLICY CMP0207)
    cmake_policy(SET CMP0207 NEW)
endif()
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(QWEN3_ASR_BUILD_TESTS "Build the offline API test" ON)
option(QWEN3_ASR_BUILD_BENCHMARK_TOOLS "Build private benchmark tools" OFF)
option(QWEN3_ASR_NATIVE_CPU "Optimize CPU kernels for the build host; resulting binaries may not be portable" OFF)
set(QWEN3_ASR_BACKEND "CPU" CACHE STRING "GGML backend to build (CPU, CUDA, or VULKAN)")
set_property(CACHE QWEN3_ASR_BACKEND PROPERTY STRINGS CPU CUDA VULKAN)
string(TOUPPER "${QWEN3_ASR_BACKEND}" QWEN3_ASR_BACKEND)
if(NOT QWEN3_ASR_BACKEND MATCHES "^(CPU|CUDA|VULKAN)$")
    message(FATAL_ERROR
        "QWEN3_ASR_BACKEND must be CPU, CUDA, or VULKAN; got '${QWEN3_ASR_BACKEND}'")
endif()
if(QWEN3_ASR_NATIVE_CPU AND NOT QWEN3_ASR_BACKEND STREQUAL "CPU")
    message(FATAL_ERROR "QWEN3_ASR_NATIVE_CPU can only be used with the CPU backend")
endif()

set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_SERVER OFF CACHE BOOL "" FORCE)
if(QWEN3_ASR_NATIVE_CPU)
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
else()
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_AVX2 ON CACHE BOOL "" FORCE)
    set(GGML_AVX512 OFF CACHE BOOL "" FORCE)
endif()
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(QWEN3_ASR_GGML_VERSION "1.3.0")
if(QWEN3_ASR_BACKEND STREQUAL "CUDA")
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
elseif(QWEN3_ASR_BACKEND STREQUAL "VULKAN")
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
endif()

FetchContent_Declare(
    ggml_v1_3_0
    GIT_REPOSITORY https://github.com/ggml-org/ggml.git
    GIT_TAG 1b7fc2e968acd728a254926a97e673ce375e0942
    GIT_SHALLOW FALSE
)
FetchContent_MakeAvailable(ggml_v1_3_0)
get_target_property(_qwen3_asr_ggml_public_headers ggml PUBLIC_HEADER)
list(TRANSFORM _qwen3_asr_ggml_public_headers
    PREPEND "${ggml_v1_3_0_SOURCE_DIR}/")
set_target_properties(ggml PROPERTIES
    PUBLIC_HEADER "${_qwen3_asr_ggml_public_headers}")

FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42F6E95CAD6EC532FD372391373363B62A14AF6D771056DBFC86160E6DFFF7AA
)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(nlohmann_json)

add_library(qwen3_asr_core STATIC
    src/core/audio_encoder.cpp
    src/core/audio_injection.cpp
    src/core/forced_aligner.cpp
    src/core/gguf_loader.cpp
    src/core/mel_spectrogram.cpp
    src/core/qwen3_asr.cpp
    src/core/text_decoder.cpp
)
target_include_directories(qwen3_asr_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
)
target_include_directories(qwen3_asr_core SYSTEM
    PUBLIC
        "${ggml_v1_3_0_SOURCE_DIR}/include"
    PRIVATE
        "${ggml_v1_3_0_SOURCE_DIR}/src"
)
target_compile_definitions(qwen3_asr_core PRIVATE
    qwen3_asr=qwen3_asr_core
    QWEN3ASR_EXPORTS
)
target_link_libraries(qwen3_asr_core PUBLIC ggml Threads::Threads)
target_compile_features(qwen3_asr_core PUBLIC cxx_std_20)
if(NOT MSVC)
    target_compile_options(qwen3_asr_core PRIVATE -Wall -Wextra)
endif()

add_library(qwen3_asr SHARED
    src/qwen3_asr.cpp
    src/converter/safetensors_file.cpp
    src/converter/safetensors_index.cpp
    src/converter/model_converter.cpp
)
add_library(qwen3::asr ALIAS qwen3_asr)
target_include_directories(qwen3_asr
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(qwen3_asr PRIVATE qwen3_asr_core nlohmann_json::nlohmann_json)
target_compile_definitions(qwen3_asr PRIVATE QWEN3ASR_EXPORTS)
target_compile_features(qwen3_asr PUBLIC cxx_std_20)
set_target_properties(qwen3_asr PROPERTIES
    EXPORT_NAME asr
    VERSION "${PROJECT_VERSION}"
    SOVERSION "${PROJECT_VERSION_MAJOR}"
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

if(QWEN3_ASR_BUILD_BENCHMARK_TOOLS)
    add_executable(qwen3_asr_benchmark_consumer
        .tools-py/qwen3_asr_benchmark/native/benchmark_consumer.cpp
        .tools-py/qwen3_asr_benchmark/native/audio_wav.cpp
    )
    target_include_directories(qwen3_asr_benchmark_consumer PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/.tools-py/qwen3_asr_benchmark/native"
    )
    target_link_libraries(qwen3_asr_benchmark_consumer PRIVATE qwen3_asr)
    target_compile_features(qwen3_asr_benchmark_consumer PRIVATE cxx_std_20)
    target_compile_definitions(qwen3_asr_benchmark_consumer PRIVATE
        QWEN3_ASR_BENCHMARK_BACKEND=\"${QWEN3_ASR_BACKEND}\"
        QWEN3_ASR_BENCHMARK_VERSION=\"${PROJECT_VERSION}\"
    )
    if(MSVC)
        target_compile_options(qwen3_asr_benchmark_consumer PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(qwen3_asr_benchmark_consumer PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()
if(MSVC)
    target_compile_options(qwen3_asr PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
else()
    target_compile_options(qwen3_asr PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(qwen3_asr_convert tools/qwen3_asr_convert.cpp)
target_link_libraries(qwen3_asr_convert PRIVATE qwen3::asr)
target_compile_features(qwen3_asr_convert PRIVATE cxx_std_20)
if(APPLE)
    set_target_properties(qwen3_asr PROPERTIES INSTALL_RPATH "@loader_path")
    set_target_properties(qwen3_asr_convert PROPERTIES INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(UNIX)
    set_target_properties(qwen3_asr PROPERTIES INSTALL_RPATH "$ORIGIN")
    set_target_properties(qwen3_asr_convert PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()
install(TARGETS qwen3_asr_convert
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    COMPONENT qwen3_asr)

if(QWEN3_ASR_BUILD_TESTS AND BUILD_TESTING)
    add_executable(qwen3_asr_api_test tests/api_test.cpp)
    target_link_libraries(qwen3_asr_api_test PRIVATE qwen3::asr)
    if(WIN32)
        add_custom_command(TARGET qwen3_asr_api_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml>"
                "$<TARGET_FILE_DIR:qwen3_asr_api_test>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml-base>"
                "$<TARGET_FILE_DIR:qwen3_asr_api_test>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml-cpu>"
                "$<TARGET_FILE_DIR:qwen3_asr_api_test>"
            VERBATIM)
        if(TARGET ggml-cuda)
            add_custom_command(TARGET qwen3_asr_api_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:ggml-cuda>"
                    "$<TARGET_FILE_DIR:qwen3_asr_api_test>"
                VERBATIM)
        endif()
        if(TARGET ggml-vulkan)
            add_custom_command(TARGET qwen3_asr_api_test POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "$<TARGET_FILE:ggml-vulkan>"
                    "$<TARGET_FILE_DIR:qwen3_asr_api_test>"
                VERBATIM)
        endif()
    endif()
    add_test(NAME qwen3_asr_api_test COMMAND qwen3_asr_api_test)

    add_executable(qwen3_asr_safetensors_test tests/safetensors_file_test.cpp
        src/converter/safetensors_file.cpp
        src/converter/safetensors_index.cpp)
    target_include_directories(qwen3_asr_safetensors_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(qwen3_asr_safetensors_test PRIVATE nlohmann_json::nlohmann_json)
    target_compile_features(qwen3_asr_safetensors_test PRIVATE cxx_std_20)
    add_test(NAME qwen3_asr_safetensors_test COMMAND qwen3_asr_safetensors_test)

    add_executable(qwen3_asr_converter_test tests/converter_test.cpp)
    target_link_libraries(qwen3_asr_converter_test PRIVATE qwen3::asr ggml)
    target_compile_features(qwen3_asr_converter_test PRIVATE cxx_std_20)
    if(WIN32)
        add_custom_command(TARGET qwen3_asr_converter_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:qwen3_asr>"
                "$<TARGET_FILE_DIR:qwen3_asr_converter_test>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml>"
                "$<TARGET_FILE_DIR:qwen3_asr_converter_test>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml-base>"
                "$<TARGET_FILE_DIR:qwen3_asr_converter_test>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml-cpu>"
                "$<TARGET_FILE_DIR:qwen3_asr_converter_test>"
            VERBATIM)
    endif()
    add_test(NAME qwen3_asr_converter_test COMMAND qwen3_asr_converter_test)

    add_executable(qwen3_asr_math_and_runtime_test tests/math_and_runtime_test.cpp)
    target_link_libraries(qwen3_asr_math_and_runtime_test PRIVATE qwen3::asr qwen3_asr_core ggml)
    target_compile_features(qwen3_asr_math_and_runtime_test PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(qwen3_asr_math_and_runtime_test PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(qwen3_asr_math_and_runtime_test PRIVATE -Wall -Wextra)
    endif()
    if(WIN32)
        add_custom_command(TARGET qwen3_asr_math_and_runtime_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:qwen3_asr>"
                "$<TARGET_FILE_DIR:qwen3_asr_math_and_runtime_test>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml>"
                "$<TARGET_FILE_DIR:qwen3_asr_math_and_runtime_test>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml-base>"
                "$<TARGET_FILE_DIR:qwen3_asr_math_and_runtime_test>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:ggml-cpu>"
                "$<TARGET_FILE_DIR:qwen3_asr_math_and_runtime_test>"
            VERBATIM)
    endif()
    add_test(NAME qwen3_asr_math_and_runtime_test COMMAND qwen3_asr_math_and_runtime_test)
endif()

set(QWEN3_ASR_RUNTIME_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}")
if(WIN32)
    set(QWEN3_ASR_RUNTIME_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}")
    set(_qwen3_asr_install_runtime_dependency_set
        RUNTIME_DEPENDENCY_SET qwen3_asr_runtime_dependencies)
endif()

install(TARGETS qwen3_asr
    EXPORT qwen3_asr_targets
    ${_qwen3_asr_install_runtime_dependency_set}
    COMPONENT qwen3_asr
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(TARGETS ggml ggml-base ggml-cpu
    ${_qwen3_asr_install_runtime_dependency_set}
    COMPONENT qwen3_asr
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    PUBLIC_HEADER DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
if(TARGET ggml-cuda)
    install(TARGETS ggml-cuda
        ${_qwen3_asr_install_runtime_dependency_set}
        COMPONENT qwen3_asr
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
if(TARGET ggml-vulkan)
    install(TARGETS ggml-vulkan
        ${_qwen3_asr_install_runtime_dependency_set}
        COMPONENT qwen3_asr
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
install(DIRECTORY include/qwen3_asr DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    COMPONENT qwen3_asr)
install(EXPORT qwen3_asr_targets
    FILE qwen3_asr_targets.cmake
    NAMESPACE qwen3::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/qwen3_asr"
    COMPONENT qwen3_asr)
configure_package_config_file(
    cmake/qwen3_asr-config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/qwen3_asr-config.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/qwen3_asr")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/qwen3_asr-config-version.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/qwen3_asr-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/qwen3_asr-config-version.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/qwen3_asr"
    COMPONENT qwen3_asr)
install(FILES README.md THIRD_PARTY_NOTICES.md LICENSE
    DESTINATION "${CMAKE_INSTALL_DATADIR}/qwen3-asr"
    COMPONENT qwen3_asr)

set(_qwen3_asr_runtime_dependency_directories)
if(QWEN3_ASR_BACKEND STREQUAL "CUDA" AND WIN32)
    list(APPEND _qwen3_asr_runtime_dependency_directories
        "${CUDAToolkit_BIN_DIR}/x64")
    get_filename_component(_qwen3_asr_cuda_root "${CUDAToolkit_BIN_DIR}/.." ABSOLUTE)
    if(NOT EXISTS "${_qwen3_asr_cuda_root}/EULA.txt")
        message(FATAL_ERROR "The CUDA Toolkit EULA.txt is missing from ${_qwen3_asr_cuda_root}.")
    endif()
    install(FILES "${_qwen3_asr_cuda_root}/EULA.txt"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/qwen3-asr/third-party"
        RENAME NVIDIA-CUDA-EULA.txt
        COMPONENT qwen3_asr)
endif()

if(WIN32)
    if(_qwen3_asr_runtime_dependency_directories)
        install(RUNTIME_DEPENDENCY_SET qwen3_asr_runtime_dependencies
            PRE_EXCLUDE_REGEXES "api-ms-.*" "ext-ms-.*"
            POST_EXCLUDE_REGEXES ".*[Ss]ystem32/.*\\.dll"
            DIRECTORIES ${_qwen3_asr_runtime_dependency_directories}
            DESTINATION "${QWEN3_ASR_RUNTIME_INSTALL_DIR}"
            COMPONENT qwen3_asr)
    else()
        install(RUNTIME_DEPENDENCY_SET qwen3_asr_runtime_dependencies
            PRE_EXCLUDE_REGEXES "api-ms-.*" "ext-ms-.*"
            POST_EXCLUDE_REGEXES ".*[Ss]ystem32/.*\\.dll"
            DESTINATION "${QWEN3_ASR_RUNTIME_INSTALL_DIR}"
            COMPONENT qwen3_asr)
    endif()
endif()
