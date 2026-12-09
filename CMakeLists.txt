cmake_minimum_required(VERSION 3.12)

project(SpecularHighlightRemoval LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 本机 OpenCV 预编译包位置；也可通过 -DOpenCV_DIR=... 覆盖
if(NOT DEFINED OpenCV_DIR AND EXISTS "D:/Code/3rdparty/opencv/build/OpenCVConfig.cmake")
    set(OpenCV_DIR "D:/Code/3rdparty/opencv/build")
endif()

find_package(OpenCV REQUIRED)

set(SOURCES
    main.cpp
    src/SpecularHighlightRemoval/SpecularHighlightRemoval.cpp
)

add_executable(SpecularHighlightRemoval ${SOURCES})

target_include_directories(SpecularHighlightRemoval PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(SpecularHighlightRemoval PRIVATE ${OpenCV_LIBS})

# 调参工具：导出不同参数下的结果用于对比
add_executable(TuneHighlights
    tools/tune.cpp
    src/SpecularHighlightRemoval/SpecularHighlightRemoval.cpp
)
target_include_directories(TuneHighlights PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(TuneHighlights PRIVATE ${OpenCV_LIBS})

add_custom_command(TARGET TuneHighlights POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/sample.bmp"
            "$<TARGET_FILE_DIR:TuneHighlights>/sample.bmp"
)

# 把示例图片放到可执行文件旁边，方便直接运行
add_custom_command(TARGET SpecularHighlightRemoval POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/sample.bmp"
            "$<TARGET_FILE_DIR:SpecularHighlightRemoval>/sample.bmp"
)

# 复制 OpenCV 动态库，避免运行时手动配置 PATH
file(GLOB OPENCV_RUNTIME_DLLS "${OpenCV_DIR}/x64/*/bin/*.dll")
list(FILTER OPENCV_RUNTIME_DLLS EXCLUDE REGEX "d\\.dll$")
if(OPENCV_RUNTIME_DLLS)
    add_custom_command(TARGET SpecularHighlightRemoval POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${OPENCV_RUNTIME_DLLS}
                "$<TARGET_FILE_DIR:SpecularHighlightRemoval>"
    )
    add_custom_command(TARGET TuneHighlights POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${OPENCV_RUNTIME_DLLS}
                "$<TARGET_FILE_DIR:TuneHighlights>"
    )
endif()
