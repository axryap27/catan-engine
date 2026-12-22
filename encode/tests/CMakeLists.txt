add_executable(test_encode test_encode.cpp)
target_link_libraries(test_encode PRIVATE catan::encode catan_test_support Catch2::Catch2WithMain)
target_compile_options(test_encode PRIVATE -Wall -Wextra -Wpedantic -Werror)
catch_discover_tests(test_encode)

# The graph encoder; eval's greedy bot plays the test games, so boards get developed.
add_executable(test_graph_encode test_graph_encode.cpp)
target_link_libraries(test_graph_encode PRIVATE catan::encode catan::eval catan_test_support
                      Catch2::Catch2WithMain)
target_compile_options(test_graph_encode PRIVATE -Wall -Wextra -Wpedantic -Werror)
catch_discover_tests(test_graph_encode)
