# -O2 is faster runtime, longer compile time
# ar is the archiver, the standard tool for creating static libraries
# rcs = ar flags: replace, create, write a symbol table
CC = clang
CFLAGS = -Wall -Wextra -Wpedantic -std=c11 -fsanitize=address -O2
AR = ar
ARFLAGS = rcs

INCLUDES = -Iarena/include -Iautodiff/include -Inetwork/include -Ioptimizer/include -Itensor/include -Iactivation/include

LIB_NAME = libtinynn.a

# The source files for the library
LIB_SRC = arena/arena.c autodiff/autodiff.c network/network.c optimizer/optimizer.c tensor/tensor.c activation/activation.c

LIB_OBJ = $(LIB_SRC:.c=.o)

# Build the library
lib: $(LIB_NAME)

$(LIB_NAME): $(LIB_OBJ)
	$(AR) $(ARFLAGS) $(LIB_NAME) $(LIB_OBJ)
	@echo "Built $@"

# Compile each .c to .o
# $< first dependency
# $@ the current target file (.o file)
# -c compile only, don't link
%.o: %.c
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

clean:
	rm -f $(LIB_OBJ) $(LIB_NAME)
	rm -f main run_tests

# Build the driver, depends on library and main.c
# Compiles main.c, links against libtinynn.a
# -lm is needed because the lib uses exp, log, sqrt -> they are in libm
main: $(LIB_NAME) main.c
	$(CC) $(CFLAGS) $(INCLUDES) main.c $(LIB_NAME) -o main -lm

# Build all the test files, link against the library
test: $(LIB_NAME) tests/test_main.c tests/test_arena.c tests/test_tensor.c \
      tests/test_activation.c tests/test_network.c tests/test_demo.c
	$(CC) $(CFLAGS) $(INCLUDES) tests/test_main.c tests/test_arena.c \
	tests/test_tensor.c tests/test_activation.c tests/test_network.c \
	tests/test_demo.c $(LIB_NAME) -o run_tests -lm

# These targets are not files. They always run.
.PHONY: lib main test clean
