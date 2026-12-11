find_package(Threads REQUIRED)

add_library(catan_eval src/random_policy.cpp src/greedy.cpp src/match.cpp)
target_include_directories(catan_eval PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# belief: play_game tracks every seat's belief for the policies that read it.
target_link_libraries(catan_eval PUBLIC catan::core catan::belief PRIVATE Threads::Threads)
target_compile_options(catan_eval PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_library(catan::eval ALIAS catan_eval)
