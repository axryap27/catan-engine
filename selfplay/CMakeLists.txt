find_package(Threads REQUIRED)

add_library(catan_selfplay src/rollout.cpp)
target_include_directories(catan_selfplay PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(catan_selfplay PUBLIC catan::infer catan::encode catan::eval
                      PRIVATE Threads::Threads)
target_compile_options(catan_selfplay PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_library(catan::selfplay ALIAS catan_selfplay)
