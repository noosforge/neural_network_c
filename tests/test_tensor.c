#include "arena.h"
#include "tensor.h"
#include <assert.h>
#include <stdio.h>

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
    test_transpose();
    test_tensor_copy();
}
