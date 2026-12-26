# Tests of the C++ code without Python, so that sanitizers can watch it:
#     cmake -S QEPG -B build/native -DSCALERQEC_SANITIZE=address,undefined
#     cmake --build build/native --parallel
#     ctest --test-dir build/native --output-on-failure
cmake_minimum_required(VERSION 3.16)
project(scalerqec_native_tests LANGUAGES CXX)
enable_testing()
find_package(Threads REQUIRED)
set(SCALERQEC_SANITIZE "OFF" CACHE STRING "OFF, ON (address,undefined), or what follows -fsanitize=, such as thread")
if(SCALERQEC_SANITIZE STREQUAL "ON")
    set(SCALERQEC_SANITIZE "address,undefined")
endif()

file(GLOB core CONFIGURE_DEPENDS src/*.cpp)
add_executable(qepg_core_tests tests/core_tests.cpp ${core})
target_include_directories(qepg_core_tests PRIVATE src)
add_test(NAME qepg_core_tests COMMAND qepg_core_tests)

# The engine without its Python bindings.
file(GLOB engine CONFIGURE_DEPENDS engine/*.cpp)
list(FILTER engine EXCLUDE REGEX "/(module|py_[a-z]+)\\.cpp$")
add_executable(engine_tests tests/engine_tests.cpp ${engine})
target_include_directories(engine_tests PRIVATE engine)
file(GLOB circuits CONFIGURE_DEPENDS ../stimprograms/small/*)
add_test(NAME engine_tests COMMAND engine_tests ${circuits})

foreach(test qepg_core_tests engine_tests)
    target_compile_features(${test} PRIVATE cxx_std_20)
    target_link_libraries(${test} PRIVATE Threads::Threads)
    if(MSVC)
        target_compile_options(${test} PRIVATE /W3 /EHsc)
    else()
        target_compile_options(${test} PRIVATE -Wall -Wextra)
    endif()
    if(SCALERQEC_SANITIZE AND MSVC)
        target_compile_options(${test} PRIVATE /fsanitize=address)
    elseif(SCALERQEC_SANITIZE)
        # Without -fno-sanitize-recover, undefined behaviour is only printed and the test passes.
        target_compile_options(${test} PRIVATE -fsanitize=${SCALERQEC_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
        target_link_options(${test} PRIVATE -fsanitize=${SCALERQEC_SANITIZE})
    endif()
endforeach()
