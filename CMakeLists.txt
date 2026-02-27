cmake_minimum_required(VERSION 3.16)
project(OriginInfer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 查找 OpenCV
find_package(OpenCV REQUIRED)

# 添加 include 目录到头文件搜索路径
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/src)

# 添加库源文件（不包括 main.cpp）
file(GLOB_RECURSE LIB_SOURCES 
    "src/tensor/*.cpp"
    "src/layer/*.cpp"
    "src/runtime/*.cpp"
)

# 创建静态库
add_library(${PROJECT_NAME}_lib ${LIB_SOURCES})

# 创建可执行文件
add_executable(${PROJECT_NAME} src/main.cpp)

# 使用 whole-archive 强制链接所有符号（让宏注册生效）
if(UNIX AND NOT APPLE)
    target_link_libraries(${PROJECT_NAME} 
        -Wl,--whole-archive ${PROJECT_NAME}_lib -Wl,--no-whole-archive)
elseif(APPLE)
    target_link_libraries(${PROJECT_NAME} 
        -Wl,-force_load ${PROJECT_NAME}_lib)
else()
    target_link_libraries(${PROJECT_NAME} ${PROJECT_NAME}_lib)
endif()

target_link_libraries(${PROJECT_NAME} ${OpenCV_LIBS})
