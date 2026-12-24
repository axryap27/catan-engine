find_package(Threads REQUIRED)

add_library(catan_selfplay src/rollout.cpp src/expert.cpp src/batch_rollout.cpp src/az.cpp
            src/served_evaluator.cpp src/playout.cpp src/move_check.cpp)
target_include_directories(catan_selfplay PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# search: the expert-iteration games (expert.h) are played by search.
target_link_libraries(catan_selfplay PUBLIC catan::evaluator catan::infer catan::encode catan::eval catan::search
                      PRIVATE Threads::Threads)
target_compile_options(catan_selfplay PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_library(catan::selfplay ALIAS catan_selfplay)
