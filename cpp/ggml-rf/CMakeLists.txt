ggml_add_backend_library(ggml-rf
    ggml-rf.cpp
)

target_include_directories(ggml-rf PRIVATE .)

if (WIN32)
    target_link_libraries(ggml-rf PRIVATE wlanapi ole32)
endif()
