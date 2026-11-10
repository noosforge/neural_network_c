#include <stdio.h>

void test_arena(void);
void test_tensor(void);

int main(void) {
  printf("Running tests...\n");

  test_arena();
  printf("  Arena tests passed.\n");

  test_tensor();
  printf("  Tensor tests passed.\n");

  printf("All tests passed!\n");
  return 0;
}
