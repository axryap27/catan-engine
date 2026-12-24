add_executable(test_rollout test_rollout.cpp)
# mlp_testing.h: the weights-file writer and random nets, shared with infer/tests.
target_include_directories(test_rollout PRIVATE ${PROJECT_SOURCE_DIR}/infer/tests)
target_link_libraries(test_rollout PRIVATE catan::selfplay Catch2::Catch2WithMain)
target_compile_options(test_rollout PRIVATE -Wall -Wextra -Wpedantic -Werror)
catch_discover_tests(test_rollout)

add_executable(test_expert test_expert.cpp)
target_include_directories(test_expert PRIVATE ${PROJECT_SOURCE_DIR}/infer/tests)
target_link_libraries(test_expert PRIVATE catan::selfplay Catch2::Catch2WithMain)
target_compile_options(test_expert PRIVATE -Wall -Wextra -Wpedantic -Werror)
catch_discover_tests(test_expert)

add_executable(test_batch_rollout test_batch_rollout.cpp)
# graph_testing.h, mlp_testing.h: random networks, shared with infer/tests.
target_include_directories(test_batch_rollout PRIVATE ${PROJECT_SOURCE_DIR}/infer/tests)
target_link_libraries(test_batch_rollout PRIVATE catan::selfplay Catch2::Catch2WithMain)
target_compile_options(test_batch_rollout PRIVATE -Wall -Wextra -Wpedantic -Werror)
catch_discover_tests(test_batch_rollout)

add_executable(test_az test_az.cpp)
# graph_testing.h: random GraphNets, shared with infer/tests.
target_include_directories(test_az PRIVATE ${PROJECT_SOURCE_DIR}/infer/tests)
target_link_libraries(test_az PRIVATE catan::selfplay Catch2::Catch2WithMain)
target_compile_options(test_az PRIVATE -Wall -Wextra -Wpedantic -Werror)
catch_discover_tests(test_az)

add_executable(test_playout test_playout.cpp)
# graph_testing.h: random GraphNets, shared with infer/tests.
target_include_directories(test_playout PRIVATE ${PROJECT_SOURCE_DIR}/infer/tests)
target_link_libraries(test_playout PRIVATE catan::selfplay Catch2::Catch2WithMain)
target_compile_options(test_playout PRIVATE -Wall -Wextra -Wpedantic -Werror)
catch_discover_tests(test_playout)

add_executable(test_move_check test_move_check.cpp)
# graph_testing.h: random GraphNets, shared with infer/tests.
target_include_directories(test_move_check PRIVATE ${PROJECT_SOURCE_DIR}/infer/tests)
target_link_libraries(test_move_check PRIVATE catan::selfplay Catch2::Catch2WithMain)
target_compile_options(test_move_check PRIVATE -Wall -Wextra -Wpedantic -Werror)
catch_discover_tests(test_move_check)
