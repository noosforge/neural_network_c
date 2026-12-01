#ifndef OPTIMIZER
#define OPTIMIZER

#include "network.h"
#include "tensor.h"

// w_new = w_old - alpha * dL/dw
void tensor_sgd_update(Tensor *param, Tensor *grad, float learning_rate);

void network_update(Tensor *weights_hidden, Tensor *bias_hidden, Tensor *weights_output,
                    Tensor *bias_output, NetworkGradients *gradients, float learning_rate);

#endif // !OPTIMIZER
