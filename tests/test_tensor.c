#include "activation.h"
#include "arena.h"
#include "tensor.h"
#include <assert.h>

void test_matmul(void) {
    Arena *arena = arena_init(1024);
    Tensor *A = tensor_create(arena, 2, 3);
    Tensor *B = tensor_create(arena, 3, 2);

    tensor_fill(A, 2.0f);
    tensor_fill(B, 3.0f);

    Tensor *C = tensor_matmul(arena, A, B);

    // Each entry if (2 * 3) * 3 =  18
    assert(C->data[0] == 18.0f);
    assert(C->data[1] == 18.0f);
    assert(C->data[2] == 18.0f);
    assert(C->data[3] == 18.0f);

    arena_free(arena);
}

void test_matmul_nonconstant(void) {
    Arena *arena = arena_init(1024);

    // A = 2x3
    // [1, 2, 3]
    // [4, 5, 6]
    Tensor *A = tensor_create(arena, 2, 3);
    A->data[0] = 1.0f;
    A->data[1] = 2.0f;
    A->data[2] = 3.0f;
    A->data[3] = 4.0f;
    A->data[4] = 5.0f;
    A->data[5] = 6.0f;

    // B = 3x2
    // [7,  8]
    // [9, 10]
    // [11, 12]
    Tensor *B = tensor_create(arena, 3, 2);
    B->data[0] = 7.0f;
    B->data[1] = 8.0f;
    B->data[2] = 9.0f;
    B->data[3] = 10.0f;
    B->data[4] = 11.0f;
    B->data[5] = 12.0f;

    Tensor *C = tensor_matmul(arena, A, B);

    // C = 2x2
    // [58,  64]
    // [139, 154]
    assert(C->shape[0] == 2);
    assert(C->shape[1] == 2);

    assert(C->data[0] == 58.0f);
    assert(C->data[1] == 64.0f);
    assert(C->data[2] == 139.0f);
    assert(C->data[3] == 154.0f);

    arena_free(arena);
}

void test_add_bias_nonconstant(void) {
    Arena *arena = arena_init(1024);

    // tensor = 2x3
    // [1, 2, 3]
    // [4, 5, 6]
    Tensor *t = tensor_create(arena, 2, 3);
    t->data[0] = 1.0f;
    t->data[1] = 2.0f;
    t->data[2] = 3.0f;
    t->data[3] = 4.0f;
    t->data[4] = 5.0f;
    t->data[5] = 6.0f;

    // bias = 1x3
    // [10, 20, 30]
    Tensor *bias = tensor_create(arena, 1, 3);
    bias->data[0] = 10.0f;
    bias->data[1] = 20.0f;
    bias->data[2] = 30.0f;

    tensor_add_bias(t, bias);

    // Expected:
    // [11, 22, 33]
    // [14, 25, 36]
    assert(t->data[0] == 11.0f);
    assert(t->data[1] == 22.0f);
    assert(t->data[2] == 33.0f);
    assert(t->data[3] == 14.0f);
    assert(t->data[4] == 25.0f);
    assert(t->data[5] == 36.0f);

    arena_free(arena);
}

void test_relu_nonconstant(void) {
    Arena *arena = arena_init(1024);

    Tensor *t = tensor_create(arena, 1, 4);
    t->data[0] = -2.0f;
    t->data[1] = 3.0f;
    t->data[2] = -1.0f;
    t->data[3] = 4.0f;

    Tensor *res = tensor_relu(arena, t);

    assert(res->data[0] == 0.0f);
    assert(res->data[1] == 3.0f);
    assert(res->data[2] == 0.0f);
    assert(res->data[3] == 4.0f);

    // Ensure the original is unchanged
    assert(t->data[0] == -2.0f);
    assert(t->data[1] == 3.0f);
    assert(t->data[2] == -1.0f);
    assert(t->data[3] == 4.0f);

    arena_free(arena);
}

void test_transpose(void) {
    /*
     * [1, 2, 3]
     * [4, 5, 6]
     *
     * [1, 4]
     * [2, 5]
     * [3, 6]
     */

    Arena *arena = arena_init(1024);
    Tensor *A = tensor_create(arena, 2, 3);

    for (int i = 0; i < A->size; i++) {
        A->data[i] = (float)(i + 1);
    }

    Tensor *T = tensor_transpose(arena, A);

    assert(T->shape[0] == 3);
    assert(T->shape[1] == 2);

    assert(T->data[0] == 1.0f);
    assert(T->data[1] == 4.0f);
    assert(T->data[2] == 2.0f);
    assert(T->data[3] == 5.0f);
    assert(T->data[4] == 3.0f);
    assert(T->data[5] == 6.0f);

    arena_free(arena);
}

void test_tensor_copy(void) {
    Arena *arena = arena_init(1024);
    Tensor *A = tensor_create(arena, 1, 3);

    A->data[0] = 0.1f;
    A->data[1] = 0.3f;
    A->data[2] = 0.7f;

    Tensor *B = tensor_copy(arena, A);

    // Check that the values match
    assert(A->data[0] == B->data[0]);
    assert(A->data[1] == B->data[1]);
    assert(A->data[2] == B->data[2]);

    // Check that they are different
    assert(A != B);
    assert(A->data != B->data);

    // Changing B should not affect A;
    B->data[0] = 99.0f;
    assert(A->data[0] == 0.1f);

    arena_free(arena);
}

void test_tensor(void) {
    test_matmul();
    test_matmul_nonconstant();
    test_add_bias_nonconstant();
    test_relu_nonconstant();
    test_transpose();
    test_tensor_copy();
}
