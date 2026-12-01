#include "optimizer.h"
#include "network.h"
#include "tensor.h"

/*SGD -> Stochastic Gradient Descent
 *  w_new = w_old - alpha * dL/dw
 */
void tensor_sgd_update(Tensor *param, Tensor *grad, float learning_rate) {
    for (int i = 0; i < param->size; i++) {
        param->data[i] -= learning_rate * grad->data[i];
    }
}

/*Apply the SGD to all the four trainable parameters in place.
 *  Weights hidden:  W1new = W1old - alpha * G_W1
    Bias hidden:     b1new = b1old - alpha * G_b1
    Weights output:  W2new = W2old - alpha * G_W2
    Bias output:     b2new = b2old - alpha * G_b2
*/

void network_update(Tensor *weights_hidden, Tensor *bias_hidden, Tensor *weights_output,
                    Tensor *bias_output, NetworkGradients *gradients, float learning_rate) {

    tensor_sgd_update(weights_hidden, gradients->grad_weights_hidden, learning_rate);
    tensor_sgd_update(bias_hidden, gradients->grad_bias_hidden, learning_rate);
    tensor_sgd_update(weights_output, gradients->grad_weights_output, learning_rate);
    tensor_sgd_update(bias_output, gradients->grad_bias_output, learning_rate);
}
