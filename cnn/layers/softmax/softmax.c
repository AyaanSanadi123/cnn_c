#include "softmax.h"
#include <stdlib.h>
#include <math.h>

Softmax *create_softmax(int N, int num_classes) {
    if (N <= 0 || num_classes <= 0) return NULL;

    Softmax *layer = calloc(1, sizeof(Softmax));
    if (layer == NULL) return NULL;

    layer->out  = create_tensor(N, 1, 1, num_classes);
    layer->d_in = create_tensor(N, 1, 1, num_classes);
    layer->loss = 0.0f;

    if (layer->out == NULL || layer->d_in == NULL) {
        free_softmax(layer);
        return NULL;
    }

    return layer;
}

void free_softmax(Softmax *layer) {
    if (layer == NULL) return;

    free_tensor(layer->out);
    free_tensor(layer->d_in);
    free(layer);
}

Tensor *softmax_forward(Softmax *layer, const Tensor *in) {
    // Expected input shape: (N, 1, 1, num_classes)
    int N = in->N;
    int K = layer->out->C; // number of classes

    // Process each image in the batch independently
    for (int n = 0; n < N; n++) {

        // Step 1: Find the largest raw score (logit) in this image.
        // Subtracting it before expf() prevents overflow/underflow (NaN).
        real_t max_val = in->data[tensor_idx(in, n, 0, 0, 0)];
        for (int k = 1; k < K; k++) {
            real_t val = in->data[tensor_idx(in, n, 0, 0, k)];
            if (val > max_val) {
                max_val = val;
            }
        }

        // Step 2: Compute e^(z_k - max_val) for every class,
        // store it in layer->out, and add it to the denominator sum.
        real_t sum = 0.0f;
        for (int k = 0; k < K; k++) {
            size_t in_i  = tensor_idx(in,         n, 0, 0, k);
            size_t out_i = tensor_idx(layer->out, n, 0, 0, k);

            real_t exp_val = expf(in->data[in_i] - max_val);
            layer->out->data[out_i] = exp_val;
            sum += exp_val;
        }

        // Step 3: Divide every stored exponential by the denominator sum
        // to turn them into probabilities that add up to 1.0.
        // (Multiplying by 1/sum is identical to dividing by sum, just faster.)
        real_t inv_sum = 1.0f / sum;
        for (int k = 0; k < K; k++) {
            size_t out_i = tensor_idx(layer->out, n, 0, 0, k);
            layer->out->data[out_i] = layer->out->data[out_i] * inv_sum;
        }
    }

    return layer->out; // this is a tensor with the guessed probabilities per batch (N,1,1,probs)
}

Tensor *softmax_backprop(Softmax *layer, const int *targets) {
    // targets is the true output for a perticular image in the batch, say N=3 {7,3,1}
    // layer -> out has the predicted values
    int N = layer->out->N;
    int K = layer->out->C; // number of classes
    real_t total_loss = 0.0f;

    // Process each image in the batch
    for (int n = 0; n < N; n++) {
        int target = targets[n]; // true class index for image n (e.g., 0..9)

        // Step 1: Cross-entropy loss for this image: -log(probability of true class)
        // Adding 1e-7f prevents log(0) -> -infinity.
        size_t target_i = tensor_idx(layer->out, n, 0, 0, target);
        real_t prob_true = layer->out->data[target_i];
        total_loss += -logf(prob_true + 1e-7f);

        // Step 2: Fused Softmax + Cross-Entropy gradient: (prob - y) / N
        // where y = 1.0 for the true class and y = 0.0 for all other classes.
        for (int k = 0; k < K; k++) {
            size_t out_i  = tensor_idx(layer->out,  n, 0, 0, k);
            size_t d_in_i = tensor_idx(layer->d_in, n, 0, 0, k);

            real_t prob = layer->out->data[out_i];
            real_t y;
            if (k == target) {
                y = 1.0f;
            } else {
                y = 0.0f;
            }

            layer->d_in->data[d_in_i] = (prob - y) / (real_t)N;
        }
    }

    // Store the average loss across the batch
    layer->loss = total_loss / (real_t)N;

    return layer->d_in;
}
