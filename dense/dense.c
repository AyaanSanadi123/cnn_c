#include "dense.h"
#include <stdlib.h>
#include <math.h>

Dense *create_dense(int N, int H, int W, int C, int out_features) {
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0 || out_features <= 0) return NULL;

    Dense *layer = calloc(1, sizeof(Dense));
    if (layer == NULL) return NULL;

    int in_features = H * W * C;
    layer->in_features = in_features;
    layer->out_features = out_features;

    layer->weights = create_tensor(1, 1, in_features, out_features);
    layer->biases  = create_tensor(1, 1, 1, out_features); // starts at 0.0f
    layer->out     = create_tensor(N, 1, 1, out_features);
    layer->d_in    = create_tensor(N, H, W, C);
    layer->last_in = NULL;

    if (layer->weights == NULL || layer->biases == NULL ||
        layer->out == NULL || layer->d_in == NULL) {
        free_dense(layer);
        return NULL;
    }

    // Xavier/Glorot uniform initialization: random values in [-limit, +limit]
    real_t limit = sqrtf(6.0f / (real_t)(in_features + out_features));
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
    free_tensor(layer->out);
    free_tensor(layer->d_in);
    // Note: do NOT free layer->last_in; it belongs to the previous layer
    free(layer);
}
