CC = clang
CFLAGS = -Wall -Wextra -Wpedantic -std=c11 -fsanitize=address
INCLUDES = -Iarena/include -Iautodiff/include -Inetwork/include -Ioptimizer/include -Itensor/include -Iactivation/include

# The source files for the library
SRC = arena/arena.c autodiff/autodiff.c network/network.c optimizer/optimizer.c tensor/tensor.c activation/activation.c

# The target for the tests
test: 
	$(CC) $(CFLAGS) $(INCLUDES) $(SRC) tests/test_main.c tests/test_arena.c tests/test_tensor.c tests/test_activation.c tests/test_network.c tests/test_demo.c -o run_tests -lm

# The target for your main program
main:
	$(CC) $(CFLAGS) $(INCLUDES) $(SRC) main.c -o main -lm
