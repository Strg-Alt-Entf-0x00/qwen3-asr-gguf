foreach(_required_input IN ITEMS
    QWEN3_ASR_REFERENCE_MODEL
    QWEN3_ASR_REFERENCE_AUDIO
    QWEN3_ASR_REFERENCE_TRANSCRIPT
)
    if(NOT DEFINED ${_required_input} OR
        "${${_required_input}}" STREQUAL "" OR
        NOT EXISTS "${${_required_input}}")
        message(FATAL_ERROR
            "${_required_input} must point to an existing file when "
            "QWEN3_ASR_BUILD_REFERENCE_TESTS is enabled")
    endif()
endforeach()

add_executable(qwen3_asr_japanese_reference_test
    japanese_golden_transcript_test.cpp
    "${PROJECT_SOURCE_DIR}/benchmarks/benchmark_audio_wav.cpp"
)
target_include_directories(qwen3_asr_japanese_reference_test PRIVATE
    "${PROJECT_SOURCE_DIR}/benchmarks"
)
target_link_libraries(qwen3_asr_japanese_reference_test PRIVATE qwen3::asr)
target_compile_features(qwen3_asr_japanese_reference_test PRIVATE cxx_std_20)
qwen3_asr_copy_runtime_dependencies(qwen3_asr_japanese_reference_test)

add_test(NAME qwen3_asr_japanese_reference_test
    COMMAND qwen3_asr_japanese_reference_test
        "${QWEN3_ASR_REFERENCE_MODEL}"
        "${QWEN3_ASR_REFERENCE_AUDIO}"
        "${QWEN3_ASR_REFERENCE_TRANSCRIPT}"
)
