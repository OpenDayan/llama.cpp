set(TARGET llama-dayan-trace)
add_executable(${TARGET} dayan-trace.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

add_executable(llama-dayan-moe-bench moe-bench.cpp)
target_include_directories(llama-dayan-moe-bench PRIVATE "${CMAKE_SOURCE_DIR}/vendor")
target_link_libraries(llama-dayan-moe-bench PRIVATE llama ggml)
target_compile_features(llama-dayan-moe-bench PRIVATE cxx_std_17)

set(DAYAN_TOOLS ${TARGET} llama-dayan-moe-bench)

if (NOT GGML_BACKEND_DL)
    add_executable(llama-dayan-operator-bench operator-bench.cpp)
    target_include_directories(llama-dayan-operator-bench PRIVATE
        "${CMAKE_SOURCE_DIR}/ggml/src/ggml-dayan"
        "${DAYAN_INCLUDE_DIR}"
        "${CMAKE_SOURCE_DIR}/vendor")
    target_link_libraries(llama-dayan-operator-bench PRIVATE ggml-dayan ggml)
    target_compile_features(llama-dayan-operator-bench PRIVATE cxx_std_17)
    list(APPEND DAYAN_TOOLS llama-dayan-operator-bench)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    add_executable(llama-dayan-layer-bench layer-bench.cpp)
    target_include_directories(llama-dayan-layer-bench PRIVATE
        "${CMAKE_SOURCE_DIR}/vendor"
        "${CMAKE_SOURCE_DIR}/ggml/src/ggml-dayan")
    target_link_libraries(llama-dayan-layer-bench PRIVATE llama ggml)
    target_compile_features(llama-dayan-layer-bench PRIVATE cxx_std_17)
    list(APPEND DAYAN_TOOLS llama-dayan-layer-bench)
endif()

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${DAYAN_TOOLS} RUNTIME)
endif()
