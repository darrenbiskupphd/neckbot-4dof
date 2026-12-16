cmake_minimum_required(VERSION 3.16)
project(neckbot LANGUAGES CXX)

add_executable(neckbot src/main.cpp src/socketcan.cpp)
target_compile_features(neckbot PRIVATE cxx_std_20)
target_compile_options(neckbot PRIVATE -Wall -Wextra -Wpedantic)
