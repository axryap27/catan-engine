# PositionEvaluator (evaluator.h): one interface over the networks and their encoders, for
# search and self-play.
add_library(catan_evaluator src/evaluator.cpp)
target_include_directories(catan_evaluator PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(catan_evaluator PUBLIC catan::infer catan::encode)
target_compile_options(catan_evaluator PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_library(catan::evaluator ALIAS catan_evaluator)
