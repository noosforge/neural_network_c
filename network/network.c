#include "network.h"
#include "activation.h"
#include "arena.h"
#include "autodiff.h"
#include "optimizer.h"
#include "tensor.h"
#include <stdlib.h>

/*
    We have two trainable layers:
        INPUT  ->  (WEIGHTS_1, BIAS_1)  ->  ReLU  ->
        (WEIGHTS_2, BIAS_2)  ->  SOFTMAX  -> PREDICTION

    first layer get hidden_features
    second layer uses those features to make predictions
*/

Network *network_create(Arena *param_arena, int D, int H, int C) {
    Network *net = arena_malloc(param_arena, sizeof(Network));
    net->D = D;
    net->H = H;
    net->C = C;

    net->weights_hidden = tensor_create(param_arena, D, H);
    net->bias_hidden = tensor_create(param_arena, 1, H);
    net->weights_output = tensor_create(param_arena, H, C);
    net->bias_output = tensor_create(param_arena, 1, C);

    return net;
}

NetworkCache network_forward(Arena *scratch_arena, Network *net, Tensor *input, int target_index) {

    NetworkCache forward_cache = {0};

    // First Linear transformation
    // Z_1 = (X * W_1) + B_1
    forward_cache.hidden_logits = tensor_matmul(scratch_arena, input, net->weights_hidden);
    // Add the bais
    tensor_add_bias(forward_cache.hidden_logits, net->bias_hidden);

    // A_1 = ReLU(Z_1) -> introduces non-linearity
    // ReLU = max(0, x)
    forward_cache.hidden_output = tensor_relu(scratch_arena, forward_cache.hidden_logits);

    // Second Linear transformation
    // Z_2 = (A_1 * W_2) + B_2
    forward_cache.output_logits =
        tensor_matmul(scratch_arena, forward_cache.hidden_output, net->weights_output);
    // Add the second bias
    tensor_add_bias(forward_cache.output_logits, net->bias_output);

    // Apply SOFTMAX -> coverts logits to probabilities. Sum to 1.
    // largest_probability is our predicted class.
    forward_cache.predictions = tensor_softmax(scratch_arena, forward_cache.output_logits);

    // Calculate the Cross_Entropy_Loss => compare the predictions against the correct class
    // e.g predictions = [0.1, 0.7, 0.2] and the correct class is 1:
    // LOSS = -log(P_correct) => -log(0.7) for the correct class the loss is small.
    // NB: Ti is one hot vector so the sum just collapses to -log(P_correct)
    forward_cache.loss = tensor_cross_entropy(forward_cache.predictions, target_index);

    return forward_cache;
}

NetworkGradients network_backward(Arena *scratch_arena, Network *net, Tensor *input,
                                  NetworkCache *forward_cache, int target_index) {

    NetworkGradients gradients = {0};

    // Step 1: Gz2 = P - T
    // This is the gradient of the loss with respect to z2
    //
    // Its proved by combining:
    //   - dL/dP_i = -T_i / P_i         (loss derivative)
    //   - dP_i/dZ2_k = P_i(δ_ik - P_k) (softmax Jacobian)
    //  Result is:
    //   dL/dZ2_k = P_k - T_k
    Tensor *grad_output_logits =
        tensor_create(scratch_arena, 1, forward_cache->predictions->shape[1]); // (1 * C)
    tensor_softmax_cross_entropy_grad(forward_cache->predictions, target_index, grad_output_logits);

    // Step 2: G_W2= A^T * G2
    // Proved from dL/d(W2)_ab = (A1)_a * (G2)_b
    // A^T = (H * 1)
    // G2 = (1 * C)
    // Result is (H * C)
    // Transpose is needed so the shapes match
    Tensor *hidden_output_transposed =
        tensor_transpose(scratch_arena, forward_cache->hidden_logits);
    gradients.grad_weights_output =
        tensor_matmul(scratch_arena, hidden_output_transposed, grad_output_logits);

    // Step 3: G_b2 = Gz2
    // Proved from chain rule where, dZ2/db2 = 1
    //  Just a copy
    gradients.grad_bias_output = tensor_copy(scratch_arena, grad_output_logits);

    // Step 4: G_A1 = G2 * W2^T
    // Proved from dL/d(A1)_k = sum_j G2_j * (W2)_kj
    //   G2   is (1 x C)
    //   W2^T is (C x H)
    //   Result is (1 x H) = shape of A1
    Tensor *weights_output_transposed = tensor_transpose(scratch_arena, net->weights_output);
    Tensor *grad_hidden_output =
        tensor_matmul(scratch_arena, grad_output_logits, weights_output_transposed);

    // STEP 5: G_Z1 = G_A1 ⊙ ReLU'(Z1)
    // A1 = ReLU(Z1), applied element wise
    //    The chain rule gives a sum over j, but because ReLU is
    //    element-wise, d(A1)_j/d(Z1)_k = 0 whenever j ≠ k.
    // So the sum collapses to one term:
    //   dL/d(Z1)_k = dL/d(A1)_k * ReLU'((Z1)_k)
    //
    // That is element-wise multiplication:
    //   if Z1 > 0 -> passes through
    //   if Z1 ≤ 0 -> gradient is killed
    Tensor *grad_hidden_logits =
        tensor_relu_backward(scratch_arena, grad_hidden_output, forward_cache->hidden_logits);

    // Step 6: G_W1 = X^T * G_Z1
    // Same pattern as Step 2. Proof:
    //   dL/d(W1)_ab = X_a * (G_Z1)_b
    //   X^T    is (D x 1)
    //   G_Z1   is (1 x H)
    //   Result is (D x H) = shape of W1
    Tensor *input_transponsed = tensor_transpose(scratch_arena, input);
    gradients.grad_weights_hidden =
        tensor_matmul(scratch_arena, input_transponsed, grad_hidden_logits);

    // Step 7: G_b1 = G_Z1
    // Same pattern as Step 3.
    // dZ1/db1 = 1, so:
    // dL/db1 = dL/dZ1
    gradients.grad_bias_hidden = tensor_copy(scratch_arena, grad_hidden_logits);

    return gradients;
}
