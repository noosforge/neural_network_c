#include "arena.h"
#include <assert.h>

void test_arena(void) {
  // Simple test to prove the arena works
  Arena *a = arena_init(128);
  assert(a != NULL);
  assert(a->capacity == 128);
  assert(a->offset == 0);

  int *ptr = arena_malloc(a, sizeof(int));
  assert(ptr != NULL);
  assert(a->offset == sizeof(int));

  arena_free(a);
}
