cmake_minimum_required(VERSION 3.12)

project(SpecularHighlightRemoval LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 本机 OpenCV 预编译包位置；也可通过 -DOpenCV_DIR=... 覆盖
if(NOT DEFINED OpenCV_DIR AND EXISTS "D:/Code/3rdparty/opencv/build/OpenCVConfig.cmake")
    set(OpenCV_DIR "D:/Code/3rdparty/opencv/build")
endif()

find_package(OpenCV REQUIRED)

# 核心算法库：同时供主程序和调参工具使用
add_library(SpecularHighlightRemovalCore STATIC
    src/SpecularHighlightRemoval/SpecularHighlightRemoval.cpp
    src/SpecularHighlightRemoval/HighlightRefinement.cpp
)
target_include_directories(SpecularHighlightRemovalCore PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(SpecularHighlightRemovalCore PUBLIC ${OpenCV_LIBS})

# 主程序：命令行解析、图像读写和窗口显示
add_executable(SpecularHighlightRemoval main.cpp)
target_link_libraries(SpecularHighlightRemoval PRIVATE SpecularHighlightRemovalCore)

# 调参工具：导出不同参数下的结果用于对比
add_executable(TuneHighlights tests/tune.cpp)
target_link_libraries(TuneHighlights PRIVATE SpecularHighlightRemovalCore)

# GPU/CPU 性能对比工具
# nvcc 无法读取企业透明加密的源码，这里用 git 导出一份明文副本供 nvcc 编译
set(CUDA_PLAIN_DIR "${CMAKE_BINARY_DIR}/cuda_plain/SpecularHighlightRemoval")
file(MAKE_DIRECTORY "${CUDA_PLAIN_DIR}")
foreach(cuda_name Clustering.cu ColorProcessing.cu)
    execute_process(
        COMMAND git -C "${CMAKE_SOURCE_DIR}" show "HEAD:src/SpecularHighlightRemoval/${cuda_name}"
        OUTPUT_FILE "${CUDA_PLAIN_DIR}/${cuda_name}"
    )
endforeach()
foreach(cuda_name Clustering.h ColorProcessing.h)
    execute_process(
        COMMAND git -C "${CMAKE_SOURCE_DIR}" show "HEAD:include/SpecularHighlightRemoval/${cuda_name}"
        OUTPUT_FILE "${CUDA_PLAIN_DIR}/${cuda_name}"
    )
endforeach()

add_executable(BenchmarkCUDA
    tests/benchmark.cpp
    tests/benchmark_cuda.cu
    "${CUDA_PLAIN_DIR}/Clustering.cu"
    "${CUDA_PLAIN_DIR}/ColorProcessing.cu"
)
target_include_directories(BenchmarkCUDA BEFORE PRIVATE "${CMAKE_BINARY_DIR}/cuda_plain")
target_link_libraries(BenchmarkCUDA PRIVATE SpecularHighlightRemovalCore cudart)
set_target_properties(BenchmarkCUDA PROPERTIES CUDA_ARCHITECTURES "86")

# 把示例图片和 OpenCV 运行库复制到可执行文件旁边
file(GLOB OPENCV_RUNTIME_DLLS "${OpenCV_DIR}/x64/*/bin/*.dll")
list(FILTER OPENCV_RUNTIME_DLLS EXCLUDE REGEX "d\\.dll$")

function(copy_runtime_files target)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/sample.bmp"
                "$<TARGET_FILE_DIR:${target}>/sample.bmp"
    )
    if(OPENCV_RUNTIME_DLLS)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${OPENCV_RUNTIME_DLLS}
                    "$<TARGET_FILE_DIR:${target}>"
        )
    endif()
endfunction()

copy_runtime_files(SpecularHighlightRemoval)
copy_runtime_files(TuneHighlights)
copy_runtime_files(BenchmarkCUDA)
