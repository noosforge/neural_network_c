#ifndef OPTIMIZER
#define OPTIMIZER

#include "network.h"
#include "tensor.h"

// w_new = w_old - alpha * dL/dw
void tensor_sgd_update(Tensor *param, Tensor *grad, float learning_rate);

void network_update(Network *net, NetworkGradients *gradients, float learning_rate);

#endif // !OPTIMIZER
