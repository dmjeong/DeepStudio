cmake_minimum_required(VERSION 3.16)
project(DeepStudioWpfDeploymentSmoke LANGUAGES CXX)

get_filename_component(STUDIO_ROOT "../../.." ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
add_subdirectory("${STUDIO_ROOT}/example/cpp/nlohmann" json)
add_subdirectory("${STUDIO_ROOT}/cpp" runtime)
