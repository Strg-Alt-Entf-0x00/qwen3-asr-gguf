function(qwen3_asr_copy_runtime_dependencies target_name)
    if(WIN32)
        foreach(_runtime_target IN ITEMS qwen3_asr ggml ggml-base ggml-cpu ggml-cuda ggml-vulkan)
            if(TARGET "${_runtime_target}")
                add_custom_command(TARGET ${target_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "$<TARGET_FILE:${_runtime_target}>"
                        "$<TARGET_FILE_DIR:${target_name}>"
                    VERBATIM
                )
            endif()
        endforeach()
    endif()
endfunction()

add_subdirectory(unit)

if(QWEN3_ASR_BUILD_REFERENCE_TESTS)
    add_subdirectory(reference)
endif()
