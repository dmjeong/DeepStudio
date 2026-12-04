# ═══════════════════════════════════════════════════════
#  Vision C++ 추론 엔진 - CMake 빌드 설정
# ═══════════════════════════════════════════════════════
#
#  빌드 방법:
#    mkdir build && cd build
#    cmake .. -DCMAKE_BUILD_TYPE=Release
#    make -j$(nproc)
#
#  의존성:
#    - OpenCV 4.x: sudo apt install libopencv-dev
#    - ONNX Runtime: example/cpp/prepare_onnxruntime_sdk.py로 설치 후 ONNXRUNTIME_ROOT 설정
#
#  Windows (Visual Studio):
#    cmake .. -G "Visual Studio 17 2022" -A x64
#    cmake --build . --config Release
#
# ═══════════════════════════════════════════════════════

cmake_minimum_required(VERSION 3.14)
option(VISION_BUILD_DEMO "Build the optional highgui desktop demo" ON)
option(VISION_WITH_OPENVINO "Enable OpenVINO classification and semantic segmentation on CPU or GPU" OFF)

project(VisionInference
    VERSION 5.7
    DESCRIPTION "Vision ONNX Runtime CPU 추론 엔진"
    LANGUAGES CXX
)

# C++17 필수 (std::filesystem 사용)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── 빌드 타입 기본값: Release ─────────────────────────
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "빌드 타입" FORCE)
endif()

# Release 최적화 플래그
# Toolchain Release defaults apply (MSVC /O2, GCC/Clang -O3).

# Install with apt install nlohmann-json3-dev or vcpkg install nlohmann-json:x64-windows.
if(NOT TARGET nlohmann_json::nlohmann_json)
    find_package(nlohmann_json 3.2.0 CONFIG REQUIRED)
endif()

# ── OpenCV 찾기 ──────────────────────────────────────
set(VISION_OPENCV_COMPONENTS core imgproc imgcodecs)
if(VISION_BUILD_DEMO)
    list(APPEND VISION_OPENCV_COMPONENTS highgui)
endif()
find_package(OpenCV REQUIRED COMPONENTS ${VISION_OPENCV_COMPONENTS})
find_package(Threads REQUIRED)
if(VISION_WITH_OPENVINO)
    find_package(OpenVINO REQUIRED COMPONENTS Runtime)
endif()
message(STATUS "OpenCV 버전: ${OpenCV_VERSION}")
message(STATUS "OpenCV 라이브러리: ${OpenCV_LIBS}")

# ── ONNX Runtime 찾기 ────────────────────────────────
# 방법 1: ONNXRUNTIME_ROOT 환경변수 또는 CMake 변수
# 방법 2: 시스템 경로에서 자동 탐색
if(NOT DEFINED ONNXRUNTIME_ROOT)
    # 기본 경로 후보
    set(ONNXRUNTIME_SEARCH_PATHS
        "/usr/local"
        "/opt/onnxruntime"
        "$ENV{HOME}/onnxruntime"
        "C:/onnxruntime"
        "$ENV{ONNXRUNTIME_ROOT}"
    )
    foreach(search_path ${ONNXRUNTIME_SEARCH_PATHS})
        if(EXISTS "${search_path}/include/onnxruntime_cxx_api.h")
            set(ONNXRUNTIME_ROOT "${search_path}")
            break()
        endif()
        if(EXISTS "${search_path}/include/onnxruntime/core/session/onnxruntime_cxx_api.h")
            set(ONNXRUNTIME_ROOT "${search_path}")
            break()
        endif()
    endforeach()
endif()

if(DEFINED ONNXRUNTIME_ROOT)
    message(STATUS "ONNX Runtime 경로: ${ONNXRUNTIME_ROOT}")
    # A new SDK selection must also replace cached headers/import libraries.
    # Otherwise Windows can compile against the old SDK and copy the new DLL.
    unset(ONNXRUNTIME_INCLUDE_DIR CACHE)
    unset(ONNXRUNTIME_LIB CACHE)
    # 헤더 경로 탐색
    find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        PATHS
            "${ONNXRUNTIME_ROOT}/include"
            "${ONNXRUNTIME_ROOT}/include/onnxruntime"
            "${ONNXRUNTIME_ROOT}/include/onnxruntime/core/session"
        NO_DEFAULT_PATH
    )
    # 라이브러리 탐색
    find_library(ONNXRUNTIME_LIB
        NAMES onnxruntime
        PATHS
            "${ONNXRUNTIME_ROOT}/lib"
            "${ONNXRUNTIME_ROOT}/lib64"
        NO_DEFAULT_PATH
    )
else()
    # 시스템 경로에서 탐색
    find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        PATH_SUFFIXES onnxruntime/core/session
    )
    find_library(ONNXRUNTIME_LIB NAMES onnxruntime)
endif()

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR
        "ONNX Runtime을 찾을 수 없습니다!\n"
        "해결 방법:\n"
        "  1. SDK 준비: example/cpp/prepare_onnxruntime_sdk.py (Microsoft.ML.OnnxRuntime 1.29.0)\n"
        "  2. cmake 실행 시 경로 지정:\n"
        "     cmake .. -DONNXRUNTIME_ROOT=/path/to/onnxruntime\n"
        "  3. 또는 환경변수 설정:\n"
        "     export ONNXRUNTIME_ROOT=/path/to/onnxruntime"
    )
endif()

message(STATUS "ONNX Runtime 헤더: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime 라이브러리: ${ONNXRUNTIME_LIB}")

if(MSVC AND MSVC_VERSION LESS 1920)
    include("${CMAKE_CURRENT_SOURCE_DIR}/include/ort_vs2017.cmake")
    dvs_ort_vs2017_headers("${ONNXRUNTIME_INCLUDE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ort-v141-include")
    set(ONNXRUNTIME_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/ort-v141-include")
endif()

# ── 정적 라이브러리 빌드 (다른 프로젝트에서 사용 가능) ──
add_library(vision_inference STATIC
    src/vision_inference.cpp
    src/sam2_inference.cpp
    src/classification_worker.cpp
    include/classification_worker.h
    include/sam2_inference.h
    include/vision_inference.h
)
set_target_properties(vision_inference PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(vision_inference PUBLIC cxx_std_17)
if(MSVC)
    if(MSVC_VERSION LESS 1916)
        message(FATAL_ERROR "Use Visual Studio 2017 15.9 (v141 14.16) or newer")
    endif()
    target_compile_options(vision_inference PUBLIC /utf-8 /Zc:__cplusplus /Zc:noexceptTypes)
endif()

target_include_directories(vision_inference PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(vision_inference PUBLIC
    nlohmann_json::nlohmann_json
    Threads::Threads
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
)

if(WIN32)
    target_link_libraries(vision_inference PUBLIC bcrypt)
else()
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    target_link_libraries(vision_inference PUBLIC OpenSSL::Crypto)
endif()

# Stable C ABI for C# and other languages. The C++17 implementation remains
# the owner of ONNX Runtime/OpenCV objects; callers only see opaque handles.
add_library(vision_runtime SHARED src/vision_runtime_c.cpp)
target_compile_features(vision_runtime PUBLIC cxx_std_17)
target_compile_definitions(vision_runtime PRIVATE VISION_RUNTIME_BUILD=1)
target_include_directories(vision_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIR}
)
target_link_libraries(vision_runtime PRIVATE vision_inference)

if(VISION_WITH_OPENVINO)
    target_compile_definitions(vision_inference PUBLIC VISION_WITH_OPENVINO=1)
    target_link_libraries(vision_inference PUBLIC openvino::runtime)
endif()

add_executable(efficientnet_cpu_benchmark src/efficientnet_cpu_benchmark.cpp)
target_link_libraries(efficientnet_cpu_benchmark PRIVATE vision_inference)
add_executable(efficientnet_background_demo src/efficientnet_background_demo.cpp)
target_link_libraries(efficientnet_background_demo PRIVATE vision_inference)
if(VISION_BUILD_DEMO)
    add_executable(vision_demo src/main.cpp)
    target_link_libraries(vision_demo PRIVATE vision_inference)
    install(TARGETS vision_demo DESTINATION bin)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../example/cpp/native_patches/main.cpp")
    add_executable(native_patch_example ../example/cpp/native_patches/main.cpp)
    target_link_libraries(native_patch_example PRIVATE vision_inference)
    install(TARGETS native_patch_example DESTINATION bin)
endif()
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../example/cpp/dense_models/main.cpp")
    add_executable(dense_model_example ../example/cpp/dense_models/main.cpp)
    target_link_libraries(dense_model_example PRIVATE vision_inference)
endif()
install(TARGETS efficientnet_cpu_benchmark efficientnet_background_demo DESTINATION bin)

# ── 설치 설정 ────────────────────────────────────────
install(TARGETS vision_inference DESTINATION lib)
install(TARGETS vision_runtime DESTINATION bin)
install(FILES include/model_package.h include/model_crypto.h include/classification_worker.h include/sam2_inference.h include/vision_inference.h include/vision_runtime_c.h include/opencv_preprocess.h DESTINATION include)

# ── 빌드 정보 출력 ───────────────────────────────────
message(STATUS "")
message(STATUS "═══════════════════════════════════════")
message(STATUS "  Vision 추론 엔진 빌드 설정")
message(STATUS "═══════════════════════════════════════")
message(STATUS "  빌드 타입  : ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ 표준   : C++${CMAKE_CXX_STANDARD}")
message(STATUS "  OpenCV     : ${OpenCV_VERSION}")
message(STATUS "  ONNX Runtime: ${ONNXRUNTIME_LIB}")
message(STATUS "═══════════════════════════════════════")

include(CTest)
if(BUILD_TESTING)
    add_executable(onnx_tensor_probe tests/onnx_tensor_probe.cpp)
    target_link_libraries(onnx_tensor_probe PRIVATE vision_inference)
    add_executable(whole_region_preprocess_test tests/whole_region_preprocess_test.cpp)
    target_include_directories(whole_region_preprocess_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(whole_region_preprocess_test PRIVATE ${OpenCV_LIBS})
    add_test(NAME whole_region_preprocess_contract COMMAND whole_region_preprocess_test)
    add_executable(preprocess_probe tests/preprocess_probe.cpp)
    target_include_directories(preprocess_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(preprocess_probe PRIVATE ${OpenCV_LIBS})
    # 분할 판정 기준·판정 영역 계약의 Python 일치 테스트용 (tests/test_cpp_segment_rules.py, SEGMENT_PROBE)
    add_executable(segment_probe tests/segment_probe.cpp)
    target_link_libraries(segment_probe PRIVATE vision_inference)
    add_executable(anomaly_probe tests/anomaly_probe.cpp)
    target_link_libraries(anomaly_probe PRIVATE vision_inference)
    add_executable(detect_probe tests/detect_probe.cpp)
    target_link_libraries(detect_probe PRIVATE vision_inference)
    add_executable(classify_probe tests/classify_probe.cpp)
    target_link_libraries(classify_probe PRIVATE vision_inference)
    add_executable(classification_worker_test tests/classification_worker_test.cpp)
    target_link_libraries(classification_worker_test PRIVATE vision_inference)
    add_test(NAME classification_worker_contract COMMAND classification_worker_test "${CMAKE_BINARY_DIR}/test-models")
    set_tests_properties(classification_worker_contract PROPERTIES TIMEOUT 30)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME generate_deployment_fixtures COMMAND "${Python3_EXECUTABLE}"
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/make_models.py" "${CMAKE_BINARY_DIR}/test-models")
    set_tests_properties(generate_deployment_fixtures PROPERTIES FIXTURES_SETUP deployment_models)
    set_tests_properties(classification_worker_contract PROPERTIES FIXTURES_REQUIRED deployment_models)
    add_executable(classification_concurrency_test tests/classification_concurrency_test.cpp)
    target_link_libraries(classification_concurrency_test PRIVATE vision_inference)
    add_test(NAME classification_concurrency_contract COMMAND classification_concurrency_test "${CMAKE_BINARY_DIR}/test-models")
    set_tests_properties(classification_concurrency_contract PROPERTIES FIXTURES_REQUIRED deployment_models TIMEOUT 30)
    add_executable(deployment_smoke tests/deployment_smoke.cpp)
    target_link_libraries(deployment_smoke PRIVATE vision_inference)
    add_test(NAME deployment_contracts COMMAND deployment_smoke "${CMAKE_BINARY_DIR}/test-models")
    set_tests_properties(deployment_contracts PROPERTIES FIXTURES_REQUIRED deployment_models)
    add_executable(encrypted_benchmark tests/encrypted_benchmark.cpp)
    target_link_libraries(encrypted_benchmark PRIVATE vision_inference)
    add_executable(encrypted_contracts tests/encrypted_contracts.cpp)
    target_link_libraries(encrypted_contracts PRIVATE vision_runtime vision_inference)
    add_test(NAME encrypted_contracts COMMAND encrypted_contracts "${CMAKE_BINARY_DIR}/test-models")
    set_tests_properties(encrypted_contracts PROPERTIES FIXTURES_REQUIRED deployment_models)
    add_executable(c_api_contracts tests/c_api_contracts.cpp)
    target_link_libraries(c_api_contracts PRIVATE vision_runtime ${OpenCV_LIBS})
    add_test(NAME c_api_contracts COMMAND c_api_contracts "${CMAKE_BINARY_DIR}/test-models")
    set_tests_properties(c_api_contracts PROPERTIES FIXTURES_REQUIRED deployment_models)
    # Opt-in real DINOv2 weights; regular CI remains offline and lightweight.
    set(VISION_DINOV2_FIXTURES "" CACHE PATH "DINOv2 real-weight smoke fixture directory")
    if(VISION_DINOV2_FIXTURES)
        add_executable(dinov2_deployment tests/dinov2_deployment.cpp)
        target_link_libraries(dinov2_deployment PRIVATE vision_runtime vision_inference)
        add_test(NAME dinov2_deployment COMMAND dinov2_deployment "${VISION_DINOV2_FIXTURES}")
    endif()
endif()

# Windows searches the EXE directory and System32 before PATH. Stage the exact
# SDK DLL beside every executable/shared library, as the public examples do;
# a PATH-only setup can silently load Windows' incompatible onnxruntime.dll.
if(WIN32)
    get_filename_component(_vision_ort_lib_dir "${ONNXRUNTIME_LIB}" DIRECTORY)
    unset(VISION_ORT_DLL CACHE)
    find_file(VISION_ORT_DLL NAMES onnxruntime.dll
        PATHS "${_vision_ort_lib_dir}" "${_vision_ort_lib_dir}/../bin"
              "${ONNXRUNTIME_ROOT}/lib" "${ONNXRUNTIME_ROOT}/bin"
        NO_DEFAULT_PATH)
    if(NOT VISION_ORT_DLL)
        message(FATAL_ERROR "Matching onnxruntime.dll not found beside the selected ONNX Runtime SDK library.")
    endif()

    # All native binaries share their configuration directory. Deploy once
    # before linking: per-target POST_BUILD copies race with parallel copies
    # and vcpkg's app-local dependency reader (Windows denies open DLL writes).
    set(_vision_runtime_dir "${CMAKE_CURRENT_BINARY_DIR}")
    if(CMAKE_CONFIGURATION_TYPES)
        string(APPEND _vision_runtime_dir "/$<CONFIG>")
    endif()
    set(_vision_runtime_files "${VISION_ORT_DLL}")
    foreach(_opencv_target IN LISTS OpenCV_LIBS)
        if(TARGET ${_opencv_target})
            get_target_property(_opencv_type ${_opencv_target} TYPE)
            if(_opencv_type STREQUAL "SHARED_LIBRARY")
                list(APPEND _vision_runtime_files "$<TARGET_FILE:${_opencv_target}>")
            endif()
        endif()
    endforeach()
    add_custom_target(vision_runtime_dlls
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_vision_runtime_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_vision_runtime_files} "${_vision_runtime_dir}"
        VERBATIM)
    get_property(_vision_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_target IN LISTS _vision_targets)
        get_target_property(_type ${_target} TYPE)
        if(_type STREQUAL "EXECUTABLE" OR _type STREQUAL "SHARED_LIBRARY")
            set_target_properties(${_target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_vision_runtime_dir}")
            foreach(_config IN LISTS CMAKE_CONFIGURATION_TYPES)
                string(TOUPPER "${_config}" _config_upper)
                set_target_properties(${_target} PROPERTIES
                    "RUNTIME_OUTPUT_DIRECTORY_${_config_upper}" "${_vision_runtime_dir}")
            endforeach()
            add_dependencies(${_target} vision_runtime_dlls)
        endif()
    endforeach()
endif()
