add_library(catan_infer src/mlp.cpp src/sample.cpp src/tilenet.cpp src/graphnet.cpp
            src/graph_blas.cpp)
target_include_directories(catan_infer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(catan_infer PUBLIC catan::encode)
target_compile_options(catan_infer PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_library(catan::infer ALIAS catan_infer)

# GraphNet's BLAS backend: Apple's Accelerate (cblas_sgemm on the AMX units). Elsewhere only the
# portable kernels are built (GraphNet::blas_available() is false). Clang only: Accelerate's
# headers do not compile with GCC.
option(CATAN_USE_ACCELERATE "GraphNet: use Accelerate's BLAS on Apple platforms" ON)
if(APPLE AND CATAN_USE_ACCELERATE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    find_library(CATAN_ACCELERATE Accelerate)
    if(CATAN_ACCELERATE)
        target_link_libraries(catan_infer PRIVATE ${CATAN_ACCELERATE})
        set_source_files_properties(src/graph_blas.cpp PROPERTIES COMPILE_DEFINITIONS
                                    "CATAN_HAVE_ACCELERATE;ACCELERATE_NEW_LAPACK")
    endif()
endif()

# GraphNet tools: graphnet_eval (inputs file -> outputs file, for the Python parity test) and
# graphnet_bench (throughput by batch size and thread count).
add_executable(graphnet_eval tools/graphnet_eval.cpp)
target_link_libraries(graphnet_eval PRIVATE catan::infer)
target_compile_options(graphnet_eval PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(graphnet_bench tools/graphnet_bench.cpp)
target_include_directories(graphnet_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_link_libraries(graphnet_bench PRIVATE catan::infer)
target_compile_options(graphnet_bench PRIVATE -Wall -Wextra -Wpedantic -Werror)
