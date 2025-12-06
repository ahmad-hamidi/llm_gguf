cmake_minimum_required(VERSION 3.22.1)

project(llama_android)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Tambahkan sub-project llama.cpp (folder yang kamu copy tadi)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp
        ${CMAKE_CURRENT_BINARY_DIR}/llama_build)

# Library JNI kita
add_library(
        llama_android
        SHARED
        llama_jni.cpp
)

# Header path supaya `#include "llama.h"` ketemu
target_include_directories(
        llama_android
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/include
        ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/ggml/include
)

# Library log Android
find_library(
        log-lib
        log
)

# Link ke target dari llama.cpp
# (di versi terbaru biasanya ada target: common, llama, ggml)
target_link_libraries(
        llama_android
        PRIVATE
        llama
        ggml
        ${log-lib}
)
