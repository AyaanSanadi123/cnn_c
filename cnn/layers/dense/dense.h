#ifndef DENSE_H
#define DENSE_H

#include "cnn/tensor/tensor.h"

typedef struct {
    int in_features;       // H * W * C (flattened input size per sample)
    int out_features;      // number of output neurons

    Tensor *weights;       // shape: (1, 1, in_features, out_features)
    Tensor *biases;        // shape: (1, 1, 1, out_features)
    Tensor *d_weights;     // shape: (1, 1, in_features, out_features) weight gradients
    Tensor *d_biases;      // shape: (1, 1, 1, out_features) bias gradients

    Tensor *out;           // shape: (N, 1, 1, out_features)
    Tensor *d_in;          // shape: (N, H, W, C)
    const Tensor *last_in; // cached input from forward pass (needed to compute dW)
} Dense;

typedef enum {
    INIT_XAVIER,
    INIT_HE
} InitType;

Dense *create_dense(int N, int H, int W, int C, int out_features, InitType init);
void free_dense(Dense *layer);
Tensor *dense_forward(Dense *layer, const Tensor *in);
Tensor *dense_backprop(Dense *layer, const Tensor *d_out);

#endif
