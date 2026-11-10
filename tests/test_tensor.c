#include "tensor.h"
#include <assert.h>
#include <stdio.h>

void test_tensor(void) {
  printf("  Testing tensor matmul...\n");

  Arena *arena = arena_init(1024);
  Tensor *A = tensor_create(arena, 2, 3);
  Tensor *B = tensor_create(arena, 3, 2);

  tensor_fill(A, 2.0);
  tensor_fill(B, 3.0);

  Tensor *C = tensor_matmul(arena, A, B);

  // Assert that the math is correct (2*3.0 + 2*3.0 + 2*3.0 = 18.0)
  assert(C->data[0] == 18.0);

  arena_free(arena); // Clean up!
}
