#include "arena.h"
#include "network.h"
#include "optimizer.h"
#include "tensor.h"
#include <assert.h>
#include <math.h>

static void assert_shape(Tensor *tensor, int shape_0, int shape_1) {
    assert(tensor->shape[0] == shape_0);
    assert(tensor->shape[1] == shape_1);
}

static void assert_tensor_finite(Tensor *t) {
    for (int i = 0; i < t->size; i++) {
        assert(!isnan(t->data[i]));
        assert(!isinf(t->data[i]));
    }
}

void test_network_forward(void) {
    /*Create
     * z1 = hidden_logits = (hidden) (1*H) = (1*D)(D*H) + (1*H)
     * A1 = hidden_ouput  =          (1*H)
     * z2 = output_logits = (output) (1*C) = (1*H)(H*C) + (1*C)
     * P = predictions               (1*C)
     * L = Loss
     */

    Arena *arena = arena_init(1024);

    int D = 3;
    int H = 4;
    int C = 2;

    Tensor *weights_hidden = tensor_create(arena, D, H);
    Tensor *bias_hidden = tensor_create(arena, 1, H);
    Tensor *weights_output = tensor_create(arena, H, C);
    Tensor *bias_output = tensor_create(arena, 1, C);

    tensor_fill(weights_hidden, 0.1f);
    tensor_zero(bias_hidden);
    tensor_fill(weights_output, 0.2f);
    tensor_zero(bias_output);

    // create the input
    Tensor *input = tensor_create(arena, 1, D);
    input->data[0] = 1.0f;
    input->data[1] = 2.0f;
    input->data[2] = 3.0f;

    int target_index = 1;

    NetworkCache forward_cache = network_forward(arena, input, weights_hidden, bias_hidden,
                                                 weights_output, bias_output, target_index);

    // check the shapes
    // Z1
    assert_shape(forward_cache.hidden_logits, 1, H);
    // A1
    assert_shape(forward_cache.hidden_output, 1, H);
    // Z2
    assert_shape(forward_cache.output_logits, 1, C);
    // P
    assert_shape(forward_cache.predictions, 1, C);

    // check that loss is finite
    assert(!isnan(forward_cache.loss));
    assert(!isinf(forward_cache.loss));
    assert(forward_cache.loss >= 0.0f);

    // check that predictions sum to 1
    float sum = 0.0f;
    for (int i = 0; i < forward_cache.predictions->size; i++) {
        sum += forward_cache.predictions->data[i];
    }
    // floating point values are not always exact, we use an epsilon, 0.0001f = 1e-4 = 10^(-4)
    assert((sum - 1.0f) < 1e-4);

    // check that all predictions are positive.
    for (int i = 0; i < forward_cache.predictions->size; i++) {
        assert(forward_cache.predictions->data[i] > 0.0f);
    }

    arena_free(arena);
}

void test_network_backward(void) {
    Arena *arena = arena_init(1024);

    int D = 3;
    int H = 4;
    int C = 2;

    Tensor *weights_hidden = tensor_create(arena, D, H);
    Tensor *bias_hidden = tensor_create(arena, 1, H);
    Tensor *weights_output = tensor_create(arena, H, C);
    Tensor *bias_output = tensor_create(arena, 1, C);

    tensor_fill(weights_hidden, 0.1f);
    tensor_zero(bias_hidden);
    tensor_fill(weights_output, 0.2f);
    tensor_zero(bias_output);

    // create the input
    Tensor *input = tensor_create(arena, 1, D);
    input->data[0] = 1.0f;
    input->data[1] = 2.0f;
    input->data[2] = 3.0f;

    int target_index = 1;

    // Forward Propagation
    NetworkCache forward_cache = network_forward(arena, input, weights_hidden, bias_hidden,
                                                 weights_output, bias_output, target_index);

    /* Backward Propagation => computes the gradients
     *  From:
     *    Gz2 = P - T
     *    Gz1 = G_A1 ⊙ ReLU'(Z1)
     *
     *  G_W1 = X^T* G_Z1     = Should match W1 = (D * H)
     *  G_b1 = G_Z1          = Should match b1 = (1 * H)
     *  G_W2 = A1^T * G_Z2   = Should match W2 = (H * C)
     *  G_b2 = G_Z2          = Should match b2 = (1 * C)
     */
    NetworkGradients gradients =
        network_backward(arena, input, weights_output, &forward_cache, target_index);

    // check the graients shape
    assert_shape(gradients.grad_weights_hidden, D, H);
    assert_shape(gradients.grad_bias_hidden, 1, H);
    assert_shape(gradients.grad_weights_output, H, C);
    assert_shape(gradients.grad_bias_output, 1, C);

    // check that all the gradients are finite
    assert_tensor_finite(gradients.grad_weights_hidden);
    assert_tensor_finite(gradients.grad_bias_hidden);
    assert_tensor_finite(gradients.grad_weights_output);
    assert_tensor_finite(gradients.grad_bias_output);

    arena_free(arena);
}

void test_network_update(void) {
    Arena *arena = arena_init(1024);

    int D = 3;
    int H = 4;
    int C = 2;

    Tensor *weights_hidden = tensor_create(arena, D, H);
    Tensor *bias_hidden = tensor_create(arena, 1, H);
    Tensor *weights_output = tensor_create(arena, H, C);
    Tensor *bias_output = tensor_create(arena, 1, C);

    tensor_fill(weights_hidden, 0.1f);
    tensor_zero(bias_hidden);
    tensor_fill(weights_output, 0.2f);
    tensor_zero(bias_output);

    // create the input
    Tensor *input = tensor_create(arena, 1, D);
    input->data[0] = 1.0f;
    input->data[1] = 2.0f;
    input->data[2] = 3.0f;

    int target_index = 1;

    // Save the original values to compare later.
    float original_w1 = weights_hidden->data[0];
    float original_w2 = weights_output->data[0];

    // Forward Propagation
    NetworkCache forward_cache = network_forward(arena, input, weights_hidden, bias_hidden,
                                                 weights_output, bias_output, target_index);

    // Backward Propagation
    NetworkGradients gradients =
        network_backward(arena, input, weights_output, &forward_cache, target_index);

    // Update the weights
    network_update(weights_hidden, bias_hidden, weights_output, bias_output, &gradients, 0.01f);

    assert(weights_hidden->data[0] != original_w1);
    assert(weights_output->data[0] != original_w2);

    // check that all the gradients are finite
    assert_tensor_finite(gradients.grad_weights_hidden);
    assert_tensor_finite(gradients.grad_bias_hidden);
    assert_tensor_finite(gradients.grad_weights_output);
    assert_tensor_finite(gradients.grad_bias_output);

    arena_free(arena);
}
