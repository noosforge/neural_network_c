#ifndef TENSOR_H
#define TENSOR_H

#include "arena.h"

typedef struct {
    float *data;
    int *shape;
    int ndim;
    int size;
} Tensor;

Tensor *tensor_create(Arena *arena, int rows, int cols);

void tensor_fill(Tensor *tensor, float value);

void tensor_random(Tensor *tensor, float min_val, float max_val);

void tensor_xavier(Tensor *tensor, int n_in);

void tensor_zero(Tensor *tensor);

void tensor_print(Tensor *tensor);

Tensor *tensor_matmul(Arena *arena, Tensor *A, Tensor *B);

void tensor_add_bias(Tensor *tensor, Tensor *bias);

Tensor *tensor_copy(Arena *arena, Tensor *input);

Tensor *tensor_transpose(Arena *arena, Tensor *tensor);

#endif // !TENSOR_H
