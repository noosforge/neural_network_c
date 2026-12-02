#include "activation.h"
#include "tensor.h"
#include <assert.h>
#include <math.h>

void test_softmax(void) {
    Arena *a = arena_init(1024);
    Tensor *t = tensor_create(a, 1, 3); // 1 row, 3 columns (a vector)

    t->data[0] = 1.0;
    t->data[1] = 2.0;
    t->data[2] = 3.0;

    Tensor *res = tensor_softmax(a, t);

    // The sum of probabilities should be 1.0
    float total = res->data[0] + res->data[1] + res->data[2];
    assert(fabs(total - 1.0) < 0.0001); // fabs is absolute value for floats

    arena_free(a);
}

void test_activation(void) { test_softmax(); }
