#ifndef NETWORK_H
#define NETWORK_H

#include "tensor.h"

/*
    We have two trainable layers:
        INPUT  ->  (WEIGHTS_1, BIAS_1)  ->  ReLU  ->
        (WEIGHTS_2, BIAS_2)  ->  SOFTMAX  -> PREDICTION

    first layer get hidden_features
    second layer uses those features to make predictions
*/

/*
 * FORWARD-PROPAGATION CACHE
 * we calcluate intermediate values. Some of them will be needed later for
 * backpropagation, we store them in a struct to cache them.
 */

typedef struct {
    Tensor *hidden_logits; // Z_1 = (X * W_1) + B_1
    Tensor *hidden_output; // A_1 = ReLU(Z_1)
    Tensor *output_logits; // Z_2 = (A_1 * W_2) + B_2
    Tensor *predictions;   // P = Softmax(Z_2)
    float loss;            // L = Cross_Entropy
} NetworkCache;

/*
 * GRADIENTS => our network has 4 variables, we need their gradients to update
 * them. Update is taken care of by the optimizer.
 */
typedef struct {
    Tensor *grad_weights_hidden;
    Tensor *grad_bias_hidden;
    Tensor *grad_weights_output;
    Tensor *grad_bias_output;
} NetworkGradients;

NetworkCache network_forward(Arena *arena, Tensor *input, Tensor *weights_hidden,
                             Tensor *bias_hidden, Tensor *weights_output, Tensor *bias_output,
                             int target_index);

NetworkGradients network_backward(Arena *arena, Tensor *input, Tensor *weights_output,
                                  NetworkCache *forward_cache, int target_index);

#endif // !NETWORK_H
