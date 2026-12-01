#include "tensor.h"
#include <math.h>

// we only need the target index, because the others contributes 0 (T_i), so the Loss collapses to
// -log(P_correct), we add epsilon to avoid -log(0) = undefined.
float tensor_cross_entropy(Tensor *probs, int target_index) {
    float p_correct = probs->data[target_index];
    float epsilon = 1e-9;
    return -log(p_correct + epsilon);
}

void tensor_softmax_cross_entropy_grad(Tensor *probs, int target_index, Tensor *grad) {
    // P_i probs_data[i]
    // T_i 1 if i == target_index, else 0
    // grad->data[i] = Pi - Ti
    for (int i = 0; i < probs->size; i++) {
        float P_i = probs->data[i];
        float T_i = (i == target_index) ? 1.0f : 0.0f;
        grad->data[i] = P_i - T_i;
    }
}
