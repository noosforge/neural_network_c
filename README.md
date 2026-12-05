# Neural Network in C

A from-scratch implementation of a two-layer neural network in pure C11.

No external libraries beyond the C standard library. No machine-learning
frameworks. The goal is to derive, implement, and test every part of the
network: the mathematics, the data structures, and the training loop.

## What This Is

This is a learning project. The aim is to understand neural networks
from the ground up by building one in C.

The mathematical foundations are
worked through from first principles, and each module is tested
independently.

The initial network:

-   Has **two trainable layers**: one hidden layer and one output layer.
-   Uses **ReLU** as the hidden-layer activation function.
-   Uses **Softmax** to produce output probabilities.
-   Uses **Cross-Entropy** as the loss function.
-   Trains with **Stochastic Gradient Descent (SGD)**.
-   Uses a custom **arena allocator** for memory management.

Each layer has its own weights and biases. These parameters are created
and initialized before training. During training, the forward pass uses
them, the backward pass calculates their gradients, and the optimizer
updates their values. The parameters are not recreated on every pass.

## Architecture

The network is configurable. Define:

-   `D` = number of input features
-   `H` = number of hidden neurons
-   `C` = number of output classes

### Forward pass

For one training example:

``` text
Input:             X       (1 x D)
                       |
                       v
Hidden linear:     Z1 = X * W1 + b1
                   W1: (D x H)
                   b1: (1 x H)
                       |
                       v
Activation:        A1 = ReLU(Z1)
                       |
                       v
Output linear:     Z2 = A1 * W2 + b2
                   W2: (H x C)
                   b2: (1 x C)
                       |
                       v
Softmax:           P = softmax(Z2)
                       |
                       v
Cross-Entropy:     L = -log(P_correct)
```

### Backward pass

The backward pass calculates gradients for all four trainable parameter
tensors:

``` text
G_Z2 = P - T

G_W2 = A1^T * G_Z2
G_b2 = G_Z2

G_A1 = G_Z2 * W2^T
G_Z1 = G_A1 ⊙ ReLU'(Z1)

G_W1 = X^T * G_Z1
G_b1 = G_Z1
```

Here:

-   `P` is the vector of predicted class probabilities.
-   `T` is the one-hot target vector representing the correct class.
-   `⊙` means element-wise multiplication.
-   `G_Z1` and `G_Z2` are the gradients with respect to the hidden and
    output pre-activation values.

For a single example, the bias gradients are the corresponding
pre-activation gradients. When batch training is added, bias gradients
will be summed across examples (and averaged if the chosen loss
reduction requires it).

## Training Overview

The parameters are created once before training:

``` text
W1, b1, W2, b2
```

Each training step follows this sequence:

1.  **Forward pass:** use the existing parameters to calculate
    predictions and loss.
2.  **Backward pass:** calculate gradients for `W1`, `b1`, `W2`, and
    `b2`.
3.  **Optimizer step:** update the existing parameters using their
    gradients.
4.  Repeat for the next training example or batch.

For SGD, the updates are:

``` text
W1 = W1 - learning_rate * G_W1
b1 = b1 - learning_rate * G_b1

W2 = W2 - learning_rate * G_W2
b2 = b2 - learning_rate * G_b2
```

The parameters remain allocated throughout training. Their numerical
values change; they are not recreated.

## Project Structure

The intended project layout is:

``` text
neural_network_c/
├── arena/       Arena allocator
├── tensor/      Tensor structure and operations
├── activation/  ReLU and Softmax
├── autodiff/    Loss and gradient-related functions
├── network/     Network forward and backward passes
├── optimizer/   SGD updates
├── tests/       Unit tests for each module
├── main.c       Training driver
└── Makefile     Build and test commands
```

The exact file layout may evolve as the implementation grows.

## Building

``` bash
make main     # Build the training driver
make test     # Build the test runner
```

## Running

``` bash
./main        # Run the training program
./run_tests   # Run all tests
```

Adjust these commands if the executable names or Makefile targets differ
in the current implementation.

## Testing

The project includes tests for:

-   **Arena:** allocation, reset, and out-of-memory behaviour.
-   **Tensor:** creation, filling, random initialization, matrix
    multiplication, transpose, and copying.
-   **Activation:** ReLU and Softmax.
-   **Network:** forward propagation, backward propagation, and
    parameter updates.

Tests should be run locally before changes are committed. GitHub Actions
can be added to run the test suite automatically on every push.

## The Math

The mathematics behind the implementation is derived from first
principles. The notes and proofs cover:

-   The limit definition of the derivative.
-   The chain rule, including the `Δy / Δy` reasoning.
-   The transpose identity: `(AB)^T = B^T A^T`.
-   The number `e`, from compound interest to its infinite series.
-   Softmax and Cross-Entropy derivatives.
-   The full backward pass.
-   The SGD update rule.

### Learning notes

-   [Math Notes (HTML)](https://noosforge.github.io/neural_network_c/proofs/) --- derivations and
    explanations, if this file is included in the repository.
-   [Handwritten Proofs](https://drive.google.com/) --- replace this
    placeholder with the actual shared Google Drive link.

## Design Notes

See [`NOTES.md`](./NOTES.md) for design decisions and implementation
rationale, including:

-   Why `D`, `H`, and `C` determine the network dimensions.
-   The shape of every tensor.
-   Why identical initial weights create a symmetry problem.
-   Why random weight initialization is needed.
-   Weight-initialization methods such as He and Xavier.
-   The arena-memory strategy, including the distinction between
    long-lived parameter memory and temporary scratch memory.

## What's Next

- [ ] Add batch training.
- [ ] Generalize the network to support more layers.
- [ ] Build a Pong neural network using imitation learning.
- [ ] Build a Flappy Bird neural network using imitation learning.
- [ ] Build a Snake neural network (imitation or reinforcement).
- [ ] Explore additional optimizers, including Momentum and Adam.
- [ ] Add saving and loading for model parameters.

## License

MIT
