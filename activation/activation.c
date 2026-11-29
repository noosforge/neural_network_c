#include "arena.h"
#include "tensor.h"
#include <math.h>

Tensor *tensor_relu(Arena *arena, Tensor *input) {
    Tensor *output = tensor_create(arena, input->shape[0], input->shape[1]);
    for (int i = 0; i < input->size; i++) {
        output->data[i] = (output->data[i] > 0) ? input->data[i] : 0.0f;
    }
    return output;
}

Tensor *tensor_softmax(Arena *arena, Tensor *input) {
    Tensor *output = tensor_create(arena, input->shape[0], input->shape[1]);
    // get the max value
    float max_val = input->data[0];
    for (int i = 0; i < input->size; i++) {
        if (input->data[i] > max_val) {
            max_val = input->data[i];
        }
    }

    // get the sum after converting all the values in tensor(input) into e^x
    float sum = 0.0;
    for (int i = 0; i < output->size; i++) {
        output->data[i] = exp(input->data[i] - max_val); // this is to avoid overflow.
        sum += output->data[i];
    }

    // divide each value in the tensor with new data, with sum
    for (int i = 0; i < output->size; i++) {
        output->data[i] /= sum;
    }

    return output;
}

void tensor_relu_backward(Tensor *grad, Tensor *forward_input) {
    // if input <= 0 its 0, else input
    for (int i = 0; i < grad->size; i++) {
        if (forward_input->data[i] <= 0) {
            forward_input->data[i] = 0;
        }
    }
}
