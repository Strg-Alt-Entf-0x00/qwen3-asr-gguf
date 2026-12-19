cmake_minimum_required(VERSION 3.21)

project(qwen3_asr_package_consumer LANGUAGES CXX)

include(CTest)
find_package(qwen3_asr CONFIG REQUIRED)

set(QWEN3_ASR_TEST_AUDIO "" CACHE FILEPATH "Optional English 16 kHz mono WAV for model integration testing")
set(QWEN3_ASR_TEST_TRANSCRIPT "" CACHE STRING "Reference transcript for the optional model integration test")
set(QWEN3_ASR_TEST_MAX_WER "0.20" CACHE STRING "Maximum WER for the optional model integration test")

add_executable(qwen3_asr_package_consumer main.cpp)
target_link_libraries(qwen3_asr_package_consumer PRIVATE qwen3::asr)

if(WIN32)
    add_custom_command(TARGET qwen3_asr_package_consumer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${qwen3_asr_RUNTIME_LIBRARY_DIR}"
            "$<TARGET_FILE_DIR:qwen3_asr_package_consumer>"
        VERBATIM
    )
endif()

if(BUILD_TESTING AND (QWEN3_ASR_TEST_AUDIO OR QWEN3_ASR_TEST_TRANSCRIPT))
    if(NOT QWEN3_ASR_TEST_MODEL)
        message(FATAL_ERROR "QWEN3_ASR_TEST_MODEL is required for model integration testing")
    endif()
    if(NOT QWEN3_ASR_TEST_AUDIO OR NOT EXISTS "${QWEN3_ASR_TEST_AUDIO}")
        message(FATAL_ERROR "QWEN3_ASR_TEST_AUDIO must name an existing WAV file")
    endif()
    if("${QWEN3_ASR_TEST_TRANSCRIPT}" STREQUAL "")
        message(FATAL_ERROR "QWEN3_ASR_TEST_TRANSCRIPT is required for model integration testing")
    endif()

    get_filename_component(_qwen3_asr_project_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
    add_executable(qwen3_asr_model_integration_test
        "${_qwen3_asr_project_root}/tests/integration/model_integration_test.cpp")
    target_link_libraries(qwen3_asr_model_integration_test PRIVATE qwen3::asr)

    if(WIN32)
        add_custom_command(TARGET qwen3_asr_model_integration_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${qwen3_asr_RUNTIME_LIBRARY_DIR}"
                "$<TARGET_FILE_DIR:qwen3_asr_model_integration_test>"
            VERBATIM
        )
    endif()
endif()

if(BUILD_TESTING)
    add_test(NAME qwen3_asr_package_consumer COMMAND qwen3_asr_package_consumer)
    if(QWEN3_ASR_TEST_MODEL OR QWEN3_ASR_TEST_ALIGNER_MODEL)
        set(_qwen3_asr_test_environment)
    endif()
    if(QWEN3_ASR_TEST_MODEL)
        list(APPEND _qwen3_asr_test_environment
            "QWEN3_ASR_TEST_MODEL=${QWEN3_ASR_TEST_MODEL}")
    endif()
    if(QWEN3_ASR_TEST_ALIGNER_MODEL)
        list(APPEND _qwen3_asr_test_environment
            "QWEN3_ASR_TEST_ALIGNER_MODEL=${QWEN3_ASR_TEST_ALIGNER_MODEL}")
    endif()
    if(_qwen3_asr_test_environment)
        set_tests_properties(qwen3_asr_package_consumer PROPERTIES
            ENVIRONMENT "${_qwen3_asr_test_environment}")
    endif()
    if(TARGET qwen3_asr_model_integration_test)
        if(QWEN3_ASR_TEST_ALIGNER_MODEL)
            add_test(NAME qwen3_asr_model_integration_test
                COMMAND qwen3_asr_model_integration_test
                    "${QWEN3_ASR_TEST_MODEL}"
                    "${QWEN3_ASR_TEST_ALIGNER_MODEL}"
                    "${QWEN3_ASR_TEST_AUDIO}"
                    "${QWEN3_ASR_TEST_TRANSCRIPT}"
                    "${QWEN3_ASR_TEST_MAX_WER}")
        else()
            add_test(NAME qwen3_asr_model_integration_test
                COMMAND qwen3_asr_model_integration_test
                    "${QWEN3_ASR_TEST_MODEL}"
                    "${QWEN3_ASR_TEST_AUDIO}"
                    "${QWEN3_ASR_TEST_TRANSCRIPT}"
                    "${QWEN3_ASR_TEST_MAX_WER}")
        endif()
        set_tests_properties(qwen3_asr_model_integration_test PROPERTIES TIMEOUT 900)
    endif()
endif()
