#ifndef ACTIVATION_H
#define ACTIVATION_H

#include "tensor.h"

Tensor *tensor_relu(Arena *arena, Tensor *input);
Tensor *tensor_softmax(Arena *arena, Tensor *input);

#endif // !_ACTIVATION_H
