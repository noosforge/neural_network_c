#include "arena.h"
#include "network.h"
#include "optimizer.h"
#include "tensor.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(void) {

    /*Define the network architecture
     * we have two trainable layers
     * first -> learns the hidden features
     * second -> takes hidden features and turns them into predictions
     *
     * NB: ReLU and Softmax are operations not layers
     *
     * let:
     *    D => number of inputs features (size, bedrooms, color)
     *    H => number of hidden neurons (
     *            each has its own weight,
     *            each can look at a diffrent pattern e.g, if H = 4;
     *            is it (old), (used), (big), (cheap)
     *    )
     *    C => number of outputs (
     *            the number of choices the NN has to make. e.g
     *            C = 2 => (Yes or No) is this cat or dog?
     *            C = 50,000 (words in a dictionary)
     *          C is the number of the final ouput that will be passed into the
     *          "Softmax" and turned into probabilities
     *          e.g if C=2; P = [Pgood, Pbad], P = [80%, 20%] or [34%, 66%]
     *    )
     *
     * shapes: => E.g House:
     *    input(D=3)       :   1house * 3 features = (1 * 3)
     *    hidden_layer(H=4): (
     *          input * neurons(4) = (1*3) * (3*4) = (1 * 4)
     *          its (3*4) because each a (input_row * neuron_col)
     *          (col in nearon matrix repsents a single neuron)
     *    )
     *    ouput_layer(C=2):  (1*4) * (4*2) = (1 * 2)
     *                        then passed into "Softmax" for probabilities.
     *
     *    bias: (Has a single row, and the col matches its respective matrix
     *           cols.)
     *
     *     D(3)        = (1 * D) -> inputs
     *     H(4)        = (D * H) -> used for first layer
     *     bias_first  = (1 * H)
     *     C(2)        = (1 * C) -> used for second layer
     *     bias_second = (1 * C)
     *        Softmax
     *
     * FLow: it's two layers
     *           (1*3) * (3*4)    (1*4) * (4*2)
     *  input => hidden_layer  => output_layer  ==> Softmax
     *  (1*3) =>    (1*4)      => (1*2)
     *
     *
     */

    // for random weights generation
    srand((unsigned int)time(NULL));

    // Holds the weight and the biases. Never resets
    Arena *param_arena = arena_init(1024 * 1024);
    // Holds the cache and gradients, larger, often resets
    Arena *scratch_arena = arena_init(1024 * 1024 * 10);

    // the network
    int D = 3;
    int H = 4;
    int C = 2;

    // create the 4-network parameters
    // first layer
    Tensor *weights_hidden = tensor_create(param_arena, D, H);
    Tensor *bias_hidden = tensor_create(param_arena, 1, H);

    // second layer
    Tensor *weights_output = tensor_create(param_arena, H, C);
    Tensor *bias_output = tensor_create(param_arena, 1, C);

    // initialize the parameters
    // For now use small exmaple values: Later implement random initialization.

    // For the first layer its 0.1 and second is 0.2, that is to avoid the
    // symmetry problem. In a robust NN, to avoid symmetry we use random values
    // for intialization to produce different values as the layers updates its
    // states. If all the vaues are the same, then every layer will produce the
    // same ouput, same gradient.

    // tensor_fill(weights_hidden, 0.1f);
    // tensor_fill(weights_output, 0.2f);

    // tensor_random(weights_hidden, -0.1f, 0.1f);
    // tensor_random(weights_output, -0.1f, 0.1f);

    tensor_xavier(weights_hidden, D);
    tensor_xavier(weights_output, H);

    tensor_zero(bias_hidden);
    tensor_zero(bias_output);

    // create the input, D = 3
    Tensor *input = tensor_create(param_arena, 1, D);
    input->data[0] = 1.0f;
    input->data[1] = 2.0f;
    input->data[2] = 3.0f;

    // target_index for the class:
    // C=2, meaning C=[Bad,Good] if target_index = 1, Good is the correct answer
    // used in "Cross-entropy_Loss" to check how close the prediction is to the
    // truth
    int target_index = 1;

    // Training Loop
    int epochs = 1000;
    float learining_rate = 0.01f;

    for (int epoch = 0; epoch < epochs; epoch++) {
        // Forward Propagation
        NetworkCache forward_cache =
            network_forward(scratch_arena, input, weights_hidden, bias_hidden, weights_output,
                            bias_output, target_index);
        // BackPropagation
        NetworkGradients gradients =
            network_backward(scratch_arena, input, weights_output, &forward_cache, target_index);

        network_update(weights_hidden, bias_hidden, weights_output, bias_output, &gradients,
                       learining_rate);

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
