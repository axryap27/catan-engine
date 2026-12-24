add_library(catan_search src/search.cpp src/opening.cpp src/players.cpp)
target_include_directories(catan_search PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# eval: the Policy interface the players implement, and the greedy bot (an opponent model and a
# rollout policy).
target_link_libraries(catan_search PUBLIC catan::evaluator catan::infer catan::belief catan::encode
                      catan::eval)
target_compile_options(catan_search PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_library(catan::search ALIAS catan_search)
