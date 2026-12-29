#ifndef DROPOUT_H
#define DROPOUT_H

#include "cnn/tensor/tensor.h"

// Inverted Dropout layer:
//   - Training mode (training == 1): drops each activation independently with
//     probability drop_prob and scales surviving activations by 1 / (1 - drop_prob).
//   - Eval mode     (training == 0): identity pass-through (no dropping, no scaling).
typedef struct {
    real_t drop_prob;      // probability p of zeroing an activation, in [0.0, 1.0)
    real_t scale;          // inverted dropout multiplier: 1.0f / (1.0f - drop_prob)
    int    training;       // 1 = training mode, 0 = evaluation / inference mode
    Tensor *out;           // pre-allocated output tensor, shape (N, H, W, C)
    Tensor *d_in;          // pre-allocated input gradient tensor, shape (N, H, W, C)
    unsigned char *mask;   // cached binary mask from forward: 1 = kept, 0 = dropped
} Dropout;

Dropout *create_dropout(int N, int H, int W, int C, real_t drop_prob);
void free_dropout(Dropout *layer);
Tensor *dropout_forward(Dropout *layer, const Tensor *in);
Tensor *dropout_backprop(Dropout *layer, const Tensor *d_out);

#endif
