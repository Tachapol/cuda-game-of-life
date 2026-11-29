cmake_minimum_required(VERSION 3.18)
project(cpe393_cuda_game_of_life LANGUAGES CXX)

option(ENABLE_CUDA "Build CUDA GPU executable (life_gpu)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(life_common STATIC
    src/common/grid.cpp
    src/common/cli.cpp
    src/common/benchmark.cpp
)
target_include_directories(life_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(life_common PRIVATE -Wall -Wextra -Wpedantic)

add_executable(life_cpu
    src/cpu/life_cpu.cpp
    src/cpu/main_cpu.cpp
)
target_link_libraries(life_cpu PRIVATE life_common)
target_compile_options(life_cpu PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()
add_executable(life_cpu_tests
    src/cpu/life_cpu.cpp
    tests/test_cpu.cpp
)
target_link_libraries(life_cpu_tests PRIVATE life_common)
target_compile_options(life_cpu_tests PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME life_cpu_tests COMMAND life_cpu_tests ${CMAKE_CURRENT_SOURCE_DIR}/data)

if(ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89)
    endif()
    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
        find_program(COMPAT_CUDA_GXX NAMES g++-12 g++-11)
        if(COMPAT_CUDA_GXX)
            set(CMAKE_CUDA_HOST_COMPILER "${COMPAT_CUDA_GXX}")
        endif()
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    add_executable(life_gpu
        src/cuda/life_kernels.cu
        src/cuda/main_gpu.cu
    )
    target_include_directories(life_gpu BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/shim)
    target_link_libraries(life_gpu PRIVATE life_common)
    target_compile_options(life_gpu PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
        $<$<COMPILE_LANGUAGE:CUDA>:--allow-unsupported-compiler>
    )
endif()
