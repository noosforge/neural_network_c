#include "arena.h"
#include "network.h"
#include "optimizer.h"
#include "tensor.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// For details check tests/test_demo.c
int main(void) {
    srand((unsigned int)time(NULL));

    // Holds the weight and the biases. Never resets
    Arena *param_arena = arena_init(1024 * 1024);
    // Holds the cache and gradients, larger, often resets
    Arena *scratch_arena = arena_init(1024 * 1024 * 10);

    // network
    int D = 3;
    int H = 4;
    int C = 2;

    Network *net = network_create(param_arena, D, H, C);

    tensor_xavier(net->weights_hidden, D);
    tensor_xavier(net->weights_output, H);

    tensor_zero(net->bias_hidden);
    tensor_zero(net->bias_output);

    Tensor *input = tensor_create(param_arena, 1, D);
    input->data[0] = 1.0f;
    input->data[1] = 2.0f;
    input->data[2] = 3.0f;

    // used in "Cross-entropy_Loss" to check how close the prediction is to the
    // truth
    int target_index = 1;

    // Training Loop
    int epochs = 1000;
    float learining_rate = 0.01f;

    for (int epoch = 0; epoch < epochs; epoch++) {
        // Forward Propagation
        NetworkCache forward_cache = network_forward(scratch_arena, net, input, target_index);

        // BackPropagation
        NetworkGradients gradients =
            network_backward(scratch_arena, net, input, &forward_cache, target_index);

        network_update(net, &gradients, learining_rate);

        // print Loss every 100 epoch
        if (epoch % 100 == 0) {
            printf("\nEpoch: %d, Loss: %f\n", epoch, forward_cache.loss);
            tensor_print(forward_cache.predictions);
        }

        arena_reset(scratch_arena);
    }

    arena_free(scratch_arena);
    arena_free(param_arena);

    return 0;
}
