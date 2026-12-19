add_executable(qwen3_asr_api_test api_test.cpp)
target_link_libraries(qwen3_asr_api_test PRIVATE qwen3::asr)
qwen3_asr_copy_runtime_dependencies(qwen3_asr_api_test)
add_test(NAME qwen3_asr_api_test COMMAND qwen3_asr_api_test)

add_executable(qwen3_asr_safetensors_test
    safetensors_file_test.cpp
    "${PROJECT_SOURCE_DIR}/src/converter/safetensors_file.cpp"
    "${PROJECT_SOURCE_DIR}/src/converter/safetensors_index.cpp"
)
target_include_directories(qwen3_asr_safetensors_test PRIVATE
    "${PROJECT_SOURCE_DIR}/src"
)
target_link_libraries(qwen3_asr_safetensors_test PRIVATE nlohmann_json::nlohmann_json)
target_compile_features(qwen3_asr_safetensors_test PRIVATE cxx_std_20)
add_test(NAME qwen3_asr_safetensors_test COMMAND qwen3_asr_safetensors_test)

add_executable(qwen3_asr_converter_test converter_test.cpp)
target_link_libraries(qwen3_asr_converter_test PRIVATE qwen3::asr ggml)
target_compile_features(qwen3_asr_converter_test PRIVATE cxx_std_20)
qwen3_asr_copy_runtime_dependencies(qwen3_asr_converter_test)
add_test(NAME qwen3_asr_converter_test COMMAND qwen3_asr_converter_test)

add_executable(qwen3_asr_math_and_runtime_test math_and_runtime_test.cpp)
target_link_libraries(qwen3_asr_math_and_runtime_test
    PRIVATE qwen3::asr qwen3_asr_core ggml
)
target_compile_features(qwen3_asr_math_and_runtime_test PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(qwen3_asr_math_and_runtime_test PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(qwen3_asr_math_and_runtime_test PRIVATE -Wall -Wextra)
endif()
qwen3_asr_copy_runtime_dependencies(qwen3_asr_math_and_runtime_test)
add_test(NAME qwen3_asr_math_and_runtime_test COMMAND qwen3_asr_math_and_runtime_test)
