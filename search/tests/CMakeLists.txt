add_executable(test_search test_search.cpp)
# mlp_testing.h: random nets in the weights-file format, shared with infer/tests.
target_include_directories(test_search PRIVATE ${PROJECT_SOURCE_DIR}/infer/tests)
target_link_libraries(test_search PRIVATE catan::search catan_test_support Catch2::Catch2WithMain)
target_compile_options(test_search PRIVATE -Wall -Wextra -Wpedantic -Werror)
catch_discover_tests(test_search)
