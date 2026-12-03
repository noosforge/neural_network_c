# Neural Network in C — Project Notes

## 1. Project at a Glance

The goal is to build a small neural network from scratch in C.

We are starting with two trainable layers:

- A hidden layer
- An output layer

The network takes input data, transforms it, produces predictions, calculates how wrong those predictions are, and adjusts its parameters to improve.

### Architecture

```text
                 NEURAL NETWORK

       INPUT
         |
         v
    +----------+
    |  X       |
    +----------+
         |
         v
    +----------------+
    | Hidden Layer   |
    | X * W1 + b1    |
    +----------------+
         |
         v
    +----------------+
    | ReLU           |
    | max(0, value)  |
    +----------------+
         |
         v
    +----------------+
    | Output Layer   |
    | A1 * W2 + b2   |
    +----------------+
         |
         v
    +----------------+
    | Softmax        |
    +----------------+
         |
         v
    +----------------+
    | Prediction     |
    | Cross-Entropy  |
    +----------------+
         |
         v
       LOSS
```

The network has four trainable parameter tensors:

```text
W1     b1       W2     b2
 |      |        |      |
 v      v        v      v
Hidden layer   Output layer
```

Each layer has its own weights and biases.

**Important:** These parameters are created and initialized before training. They are reused and updated during training. We do not recreate them on every forward pass.

---

## 2. Understanding the Dimensions

We use three important dimensions:

| Symbol | Meaning |
|---|---|
| D | Number of input features |
| H | Number of hidden neurons |
| C | Number of output classes |

For example:

- 4 input features
- 3 hidden neurons
- 2 output classes

Then:

```text
D = 4
H = 3
C = 2
```

### Tensor shapes

For a batch containing B examples:

| Tensor | Shape | Meaning |
|---|---|---|
| X | B × D | Input data |
| W1 | D × H | Hidden layer weights |
| b1 | 1 × H | Hidden layer biases |
| Z1 | B × H | Hidden layer before activation |
| A1 | B × H | Hidden layer after ReLU |
| W2 | H × C | Output layer weights |
| b2 | 1 × C | Output layer biases |
| Z2 | B × C | Output logits |
| P | B × C | Predicted probabilities |

### Why these dimensions?

Matrix multiplication follows this rule:

```text
             Shared dimension
                   |
                   v
       (B × D) * (D × H) = (B × H)
```

The inside dimensions must match.

For the first layer:

```text
X  *  W1
B×D  D×H
      |
      v
    B×H
```

For the second layer:

```text
A1 * W2
B×H  H×C
      |
      v
    B×C
```

The output has one probability for each class.

### What happens to the bias?

The bias has shape `1 × H` or `1 × C`.

It is added to every row of the corresponding matrix.

Example:

```text
Matrix:

[ 1  2  3 ]
[ 4  5  6 ]

Bias:

[ 10  20  30 ]

Result:

[ 11  22  33 ]
[ 14  25  36 ]
```

The same bias vector is added to every example in the batch.

---

## 3. Why D, H and C Matter

These dimensions describe the structure of the network.

### D — Input features

This is determined by the data.

For example, if each example has:

```text
height
weight
age
```

Then:

```text
D = 3
```

### H — Hidden neurons

This is a design choice.

A hidden layer with too few neurons might not have enough capacity to learn the patterns in the data.

A larger hidden layer has more parameters and computational cost. It may also overfit.

### C — Output classes

This is determined by the task.

For example:

```text
Cat
Dog
Bird
```

Then:

```text
C = 3
```

---

## 4. The Lifecycle of Parameters

This is one of the most important ideas in the project.

We create the parameters once.

```text
             INITIALIZATION
                    |
                    v
             Create W1, b1
             Create W2, b2
                    |
                    v
              FORWARD PASS
                    |
                    v
               Calculate
             predictions/loss
                    |
                    v
              BACKWARD PASS
                    |
                    v
             Calculate gradients
                    |
                    v
                OPTIMIZER
                    |
                    v
             Update W1, b1
             Update W2, b2
                    |
                    v
              NEXT ITERATION
                    |
                    +-----------> Forward pass again
```

The parameters remain the same allocated tensors.

Only their numerical values change.

For simple gradient descent:

```text
W1 = W1 - learning_rate * dW1
b1 = b1 - learning_rate * db1

W2 = W2 - learning_rate * dW2
b2 = b2 - learning_rate * db2
```

The optimizer changes the values stored in the existing tensors.

It does not create new weights.

---

## 5. Why We Need Random Initialization

Imagine two hidden neurons.

Suppose both have exactly the same incoming weights and biases:

```text
             INPUT
             /   \
            /     \
           v       v
       Neuron 1  Neuron 2

       Same W     Same W
       Same b     Same b
```

They receive the same input and perform the same calculation.

Therefore, they produce the same output.

During backpropagation, they also receive identical gradients and remain identical when updated in the same way.

This means they are effectively doing the same job.

We call this the **symmetry problem**.

### The solution

Initialize weights with different random values.

```text
             INPUT
             /   \
            /     \
           v       v
       Neuron 1  Neuron 2

       Random W  Random W
       Different Different
```

Now the neurons can learn different features.

Biases are commonly initialized to zero.

Random initialization is not about making the network unpredictable. It is about allowing neurons to begin with different parameter values.

---

## 6. Weight Initialization Methods

The scale of initial weights matters.

If weights are too large, values can grow excessively through layers. If they are too small, signals and gradients can become tiny.

Initialization methods attempt to choose a useful scale.

Let:

- `n_in` = number of incoming connections
- `n_out` = number of outgoing connections

### Xavier / Glorot uniform

Commonly associated with sigmoid or tanh-like activations.

```text
W ~ Uniform(
    -sqrt(6 / (n_in + n_out)),
     sqrt(6 / (n_in + n_out))
)
```

### LeCun uniform

Often associated with SELU and related activation choices.

```text
W ~ Uniform(
    -sqrt(3 / n_in),
     sqrt(3 / n_in)
)
```

### He / Kaiming normal

Commonly used with ReLU.

```text
W ~ Normal(
    mean = 0,
    variance = 2 / n_in
)
```

The standard deviation is:

```text
sqrt(2 / n_in)
```

**Important distinction:**

Variance and standard deviation are not the same thing.

```text
variance = 2 / n_in

standard deviation = sqrt(2 / n_in)
```

For our ReLU hidden layer, He initialization is a sensible starting point.

These methods are useful heuristics, not guarantees. Initialization still needs to be tested with the actual network and data.

---

## 7. Memory Architecture — Two Arenas

Our implementation uses two different memory lifetimes.

### Parameter arena

Stores values that must survive throughout training.

```text
PARAMETER ARENA
+------------------+
| W1               |
+------------------+
| b1               |
+------------------+
| W2               |
+------------------+
| b2               |
+------------------+
```

These tensors must remain valid while training continues.

### Scratch arena

Stores temporary values used during a training step.

```text
SCRATCH ARENA

Forward pass:
+------------------+
| Z1               |
| A1               |
| Z2               |
| P                |
+------------------+

Backward pass:
+------------------+
| G_Z2             |
| G_W2             |
| G_b2             |
| G_A1             |
| G_Z1             |
| G_W1             |
| G_b1             |
+------------------+
```

After the optimizer has consumed the gradients, and no temporary values are still needed, the scratch arena can be reset.

### The lifetime rule

```text
Parameter arena:
Create ---------------------------> Training ends
          Remains valid throughout

Scratch arena:
Create -> Forward -> Backward -> Update -> Reset
                                             |
                                             v
                                        Next step
```

A pointer into a reset or freed arena is no longer safe to use.

Therefore:

- Parameters belong in long-lived memory.
- Temporary computations belong in scratch memory.
- Never reset scratch memory while something still needs its contents.

---

## 8. Forward Propagation

The forward pass moves information through the network.

### First layer

```text
Z1 = X * W1 + b1
```

This is the linear transformation.

Then ReLU:

```text
A1 = max(0, Z1)
```

ReLU replaces negative values with zero and leaves positive values unchanged.

### Second layer

```text
Z2 = A1 * W2 + b2
```

These are the output logits.

### Softmax

Softmax converts logits into probabilities.

For numerical stability, subtract the largest logit first:

```text
m = maximum(Z2)

P[i] = exp(Z2[i] - m)
       -------------------
       sum(exp(Z2[j] - m))
```

Subtracting the same maximum from every logit does not change the resulting probabilities. It helps avoid unnecessarily large exponentials.

For each example:

```text
P[0] + P[1] + ... + P[C-1] ≈ 1
```

Each probability should be finite and between zero and one.

### Cross-entropy loss

For a single example whose correct class is `target`:

```text
Loss = -log(P[target])
```

If the network gives the correct class a high probability, the loss is small.

If it gives the correct class a low probability, the loss is large.

An epsilon may be used as a numerical safeguard when taking a logarithm, but it must not conceal invalid probabilities or broken softmax calculations.

---

## 9. Backpropagation

The backward pass calculates how each parameter contributed to the loss.

We use the chain rule to move backward through the network.

For one training example:

```text
P
|
v
G_Z2 = P - T
|
+----------------------+
|                      |
v                      v
G_W2                   G_b2
|
v
G_A1 = G_Z2 * W2^T
|
v
G_Z1 = G_A1 * ReLU'(Z1)
|
+----------------------+
|                      |
v                      v
G_W1                   G_b1
```

Here:

- `T` is the target vector.
- `G_...` means the gradient with respect to that quantity.
- `W2^T` is the transpose of W2.
- `⊙` means element-wise multiplication.

### Step-by-step

**1. Output gradient**

```text
G_Z2 = P - T
```

This is the gradient of softmax combined with cross-entropy for one example.

**2. Output weights**

```text
G_W2 = A1^T * G_Z2
```

**3. Output bias**

```text
G_b2 = G_Z2
```

**4. Gradient flowing into the hidden activation**

```text
G_A1 = G_Z2 * W2^T
```

**5. Pass through ReLU**

```text
G_Z1 = G_A1 ⊙ ReLU'(Z1)
```

For ReLU:

```text
ReLU'(x) = 1   if x > 0
ReLU'(x) = 0   if x < 0
```

At exactly zero, implementations choose a convention, commonly zero.

**6. Hidden weights**

```text
G_W1 = X^T * G_Z1
```

**7. Hidden bias**

```text
G_b1 = G_Z1
```

The gradients tell the optimizer which direction to change each parameter to reduce the loss.

---

## 10. What Changes When We Use Batches?

For one example, the bias gradient is simply the gradient of that example.

For multiple examples, we must add the gradient contributions from all rows.

Suppose:

```text
G_Z2:

[ 0.2  -0.2 ]
[ 0.1  -0.1 ]
[ 0.3  -0.3 ]
```

The bias gradient is the sum down each column:

```text
G_b2:

[ 0.6  -0.6 ]
```

The weight gradient becomes:

```text
G_W2 = A1^T * G_Z2
```

For a batch of B examples, if the loss is averaged over the batch, the gradients must also be scaled consistently by `1/B`.

The exact reduction convention matters. We must not accidentally average the loss but sum the gradients, or vice versa.

---

## 11. Important Implementation Invariants

These are conditions our code should preserve.

### Shape invariants

```text
X   = B × D

W1  = D × H
b1  = 1 × H

Z1  = B × H
A1  = B × H

W2  = H × C
b2  = 1 × C

Z2  = B × C
P   = B × C
```

### Numerical invariants

- Softmax outputs must be finite.
- Every probability should be in `[0, 1]`.
- Each softmax row should sum approximately to one.
- Loss must be finite.
- Gradients must have the same shapes as their corresponding parameters.

### Memory invariants

- Every tensor must have a valid owner.
- Parameters must outlive training.
- Scratch memory must not be reset while its contents are still needed.
- Failed allocations must be handled.
- Functions must not silently continue after invalid shapes.

### Bias shape validation

Checking only:

```c
bias->size == cols
```

checks the number of elements, but not the actual shape.

For a bias intended to be a row vector, the stronger check is:

```text
bias->ndim == 2
bias->shape[0] == 1
bias->shape[1] == cols
```

This prevents an incorrectly shaped tensor from being accepted just because it contains the right number of elements.

---

## 12. Gradient Checking

Backpropagation is mathematically derived, but our implementation can still contain bugs.

A transpose might be wrong. An index might be wrong. A derivative might have the wrong sign.

Gradient checking gives us an independent way to test the result.

For a parameter `w`, approximate its derivative numerically:

```text
                 L(w + epsilon) - L(w - epsilon)
Numerical grad = ---------------------------------
                           2 * epsilon
```

Compare that with the analytical gradient produced by backpropagation.

```text
Analytical gradient
        |
        v
     Compare
        ^
        |
 Numerical gradient
```

If they are close, that is evidence that the backward implementation is correct.

Use a tiny network and a small test dataset first.

This can catch:

- Incorrect signs
- Incorrect matrix transposes
- Wrong indices
- Incorrect activation derivatives
- Incorrect gradient accumulation

Gradient checking is especially valuable before introducing more layers or optimizers.

---

## 13. Current Project Scope

The initial implementation deliberately keeps the problem small.

Included:

- C implementation
- Tensor operations
- Two trainable layers
- ReLU
- Softmax
- Cross-entropy
- Forward propagation
- Backpropagation
- Basic gradient descent

Deferred:

- Arbitrary-depth networks
- Momentum
- Adam
- Model persistence
- Convolutional networks
- Recurrent networks
- GPU execution

The purpose is to understand and verify the fundamentals before adding complexity.

---

## 14. Why These Decisions Were Made

| Decision | Reason |
|---|---|
| Two trainable layers | Small enough to understand and verify |
| Separate weights per layer | Each layer learns its own transformation |
| Random weight initialization | Breaks neuron symmetry |
| He initialization for ReLU | Helps maintain useful activation and gradient scales |
| Parameter arena | Keeps long-lived parameters together |
| Scratch arena | Makes temporary memory easy to reset |
| Gradient checking | Tests backpropagation independently |
| SGD first | Keeps optimization simple |

---

## 15. The Big Picture

The entire training process is:

```text
       INITIALIZE PARAMETERS
                 |
                 v
          FORWARD PASS
                 |
                 v
           CALCULATE LOSS
                 |
                 v
          BACKWARD PASS
                 |
                 v
        CALCULATE GRADIENTS
                 |
                 v
          UPDATE PARAMETERS
                 |
                 v
            REPEAT
```

Everything built in this project supports one of these steps.

The tensor is the foundation. The forward pass computes predictions. The backward pass computes gradients. The optimizer updates the parameters.

Once these pieces work correctly, we can generalize the architecture to more layers and introduce more sophisticated optimizers.
