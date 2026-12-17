cmake_minimum_required(VERSION 3.14)
project(vocalfolds_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(vfcli main.cpp)
target_compile_options(vfcli PRIVATE -O2 -Wall)

enable_testing()
add_executable(vf_test test_engine.cpp)
target_compile_options(vf_test PRIVATE -O2 -Wall)
add_test(NAME engine COMMAND vf_test)
