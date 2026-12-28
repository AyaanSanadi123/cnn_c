#include "dense.h"
#include <stdlib.h>
#include <math.h>

Dense *create_dense(int N, int H, int W, int C, int out_features, InitType init) {
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0 || out_features <= 0) return NULL;

    Dense *layer = calloc(1, sizeof(Dense));
    if (layer == NULL) return NULL;

    int in_features = H * W * C;
    layer->in_features = in_features;
    layer->out_features = out_features;

    layer->weights   = create_tensor(1, 1, in_features, out_features);
    layer->biases    = create_tensor(1, 1, 1, out_features); // starts at 0.0f
    layer->d_weights = create_tensor(1, 1, in_features, out_features);
    layer->d_biases  = create_tensor(1, 1, 1, out_features);
    layer->out       = create_tensor(N, 1, 1, out_features);
    layer->d_in      = create_tensor(N, H, W, C);
    layer->last_in   = NULL;

    if (layer->weights == NULL || layer->biases == NULL ||
        layer->d_weights == NULL || layer->d_biases == NULL ||
        layer->out == NULL || layer->d_in == NULL) {
        free_dense(layer);
        return NULL;
    }

    // Uniform weight initialization in [-limit, +limit]
    real_t limit;
    if (init == INIT_HE) {
        limit = sqrtf(6.0f / (real_t)in_features);
    } else {
        limit = sqrtf(6.0f / (real_t)(in_features + out_features));
    }
    size_t total_weights = (size_t)in_features * out_features;
    for (size_t i = 0; i < total_weights; i++) {
        real_t r = (real_t)rand() / (real_t)RAND_MAX; // [0.0, 1.0]
        layer->weights->data[i] = (r * 2.0f - 1.0f) * limit;
    }

    return layer;
}

void free_dense(Dense *layer) {
    if (layer == NULL) return;

    free_tensor(layer->weights);
    free_tensor(layer->biases);
    free_tensor(layer->d_weights);
    free_tensor(layer->d_biases);
    free_tensor(layer->out);
    free_tensor(layer->d_in);
    // Note: do NOT free layer->last_in; it belongs to the previous layer
    free(layer);
}

Tensor *dense_forward(Dense *layer, const Tensor *in) {
    // Phase 1: Cache input for backprop (needed to compute dW)
    layer->last_in = in;

    int N = in->N;
    int in_f = layer->in_features;
    int out_f = layer->out_features;

    // Phase 2: Visit each sample n and each output neuron j
    for (int n = 0; n < N; n++) {
        for (int j = 0; j < out_f; j++) {
            real_t sum = layer->biases->data[j];

            // Phase 3: Dot product over all input features i
            for (int i = 0; i < in_f; i++) {
                real_t x = in->data[(size_t)n * in_f + i];
                real_t w = layer->weights->data[(size_t)i * out_f + j];
                sum += x * w;
            }

            // Phase 4: Store result
            layer->out->data[(size_t)n * out_f + j] = sum;
        }
    }

    return layer->out;
}

Tensor *dense_backprop(Dense *layer, const Tensor *d_out) {
    const Tensor *in = layer->last_in;
    int N = d_out->N;
    int in_f = layer->in_features;
    int out_f = layer->out_features;

    // Step 1: Compute d_in using the current weights (weights are not mutated here;
    // the Optimizer applies updates after backprop completes).
    for (int n = 0; n < N; n++) {
        for (int i = 0; i < in_f; i++) {
            real_t sum = 0.0f;
            for (int j = 0; j < out_f; j++) {
                size_t d_out_idx = tensor_idx(d_out, n, 0, 0, j);
                size_t w_idx     = tensor_idx(layer->weights, 0, 0, i, j);
                sum += d_out->data[d_out_idx] * layer->weights->data[w_idx];
            }
            layer->d_in->data[(size_t)n * in_f + i] = sum;
        }
    }

    // Step 2: Compute weight gradients and store them in layer->d_weights.
    for (int i = 0; i < in_f; i++) {
        for (int j = 0; j < out_f; j++) {
            real_t grad_w = 0.0f;
            for (int n = 0; n < N; n++) {
                real_t x         = in->data[(size_t)n * in_f + i];
                size_t d_out_idx = tensor_idx(d_out, n, 0, 0, j);
                grad_w += x * d_out->data[d_out_idx];
            }
            size_t dw_idx = tensor_idx(layer->d_weights, 0, 0, i, j);
            layer->d_weights->data[dw_idx] = grad_w;
        }
    }

    // Step 3: Compute bias gradients and store them in layer->d_biases.
    for (int j = 0; j < out_f; j++) {
        real_t grad_b = 0.0f;
        for (int n = 0; n < N; n++) {
            size_t d_out_idx = tensor_idx(d_out, n, 0, 0, j);
            grad_b += d_out->data[d_out_idx];
        }
        size_t db_idx = tensor_idx(layer->d_biases, 0, 0, 0, j);
        layer->d_biases->data[db_idx] = grad_b;
    }

    // Step 4: Return gradient for the previous layer.
    return layer->d_in;
}
