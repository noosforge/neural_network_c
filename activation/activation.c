#include "tensor.h"
#include <math.h>

void tensor_relu(Tensor *tensor) {
  for (int i = 0; i < tensor->size; i++) {
    if (tensor->data[i] < 0) {
      tensor->data[i] = 0;
    }
  }
}

void tensor_softmax(Tensor *tensor) {
  // get the max value
  float max_val = tensor->data[0];
  for (int i = 0; i < tensor->size; i++) {
    if (tensor->data[i] > max_val) {
      max_val = tensor->data[i];
    }
  }

  // get the sum after converting all the values in tensor into e^x
  float sum = 0.0;
  for (int i = 0; i < tensor->size; i++) {
    tensor->data[i] =
        exp(tensor->data[i] - max_val); // this is to avoid overflow.
    sum += tensor->data[i];
  }

  // divide each value in the tensor with new data, with sum
  for (int i = 0; i < tensor->size; i++) {
    tensor->data[i] /= sum;
  }
}

void tensor_relu_backward(Tensor *grad, Tensor *forward_input) {
  // if input <= 0 its 0, else input
  for (int i = 0; i < grad->size; i++) {
    if (forward_input->data[i] <= 0) {
      forward_input->data[i] = 0;
    }
  }
}
