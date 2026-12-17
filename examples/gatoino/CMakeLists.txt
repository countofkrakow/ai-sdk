# Desktop simulator (gatoino-sim) for Windows and Linux.
#
# The device build stays in the Makefile (it needs the board SDK). This file
# only builds the simulator, which needs a C++17 compiler and OpenCV 4
# (core, imgproc, imgcodecs, highgui).
#
#   Windows:  windows\build-sim.ps1 does everything, OpenCV included.
#   Linux:    cmake -B build && cmake --build build   (or just `make sim`)

cmake_minimum_required(VERSION 3.16)
project(gatoino_sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(Threads REQUIRED)

# Everything under src/ except the device-only parts (entry point, hat
# drivers, NPU detector) and other frontends (src/web/, the browser build),
# so new shared sources build here without edits.
file(GLOB_RECURSE GATOINO_SIM_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
list(FILTER GATOINO_SIM_SOURCES EXCLUDE REGEX
     "/src/(main\\.cpp|hw/.*|web/.*|vision/npu_detector\\.cpp|vision/yolov5_[^/]*\\.cpp)$")
if(NOT WIN32)
    list(FILTER GATOINO_SIM_SOURCES EXCLUDE REGEX "_win32\\.cpp$")
endif()

add_executable(gatoino-sim ${GATOINO_SIM_SOURCES})
target_include_directories(gatoino-sim PRIVATE src)
target_link_libraries(gatoino-sim PRIVATE ${OpenCV_LIBS} Threads::Threads)

if(MSVC)
    # A static OpenCV (what windows\build-sim.ps1 builds) uses the static C
    # runtime, so the .exe needs no Visual C++ redistributable. Turn this off
    # to link against a prebuilt shared OpenCV instead.
    if(OpenCV_SHARED)
        set(_gatoino_static_crt OFF)
    else()
        set(_gatoino_static_crt ON)
    endif()
    option(GATOINO_STATIC_CRT "Link the MSVC runtime statically" ${_gatoino_static_crt})
    if(GATOINO_STATIC_CRT)
        set_property(TARGET gatoino-sim PROPERTY
                     MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endif()
    target_compile_definitions(gatoino-sim PRIVATE
        _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS NOMINMAX _USE_MATH_DEFINES)
    target_compile_options(gatoino-sim PRIVATE /utf-8 /W3 /permissive- /MP)
else()
    target_compile_options(gatoino-sim PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

install(TARGETS gatoino-sim RUNTIME DESTINATION .)
