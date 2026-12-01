#ifndef AUTODIFF_H
#define AUTODIFF_H

#include "tensor.h"

float tensor_cross_entropy(Tensor *probs, int target_index);

void tensor_softmax_cross_entropy_grad(Tensor *probs, int target_index, Tensor *grad);

#endif // !AUTODIFF_H
