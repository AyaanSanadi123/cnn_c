#include "dropout.h"
#include <stdlib.h>
#include <math.h>

Dropout *create_dropout(int N, int H, int W, int C, real_t drop_prob) {
    // Step 1: Validate tensor dimensions and drop_prob in [0.0, 1.0).
    // drop_prob == 1.0 would drop 100% of neurons and divide by zero in 1 / (1 - p).
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) {
        return NULL;
    }
    if (isnan(drop_prob) || drop_prob < 0.0f || drop_prob >= 1.0f) {
        return NULL;
    }

    // Step 2: Allocate the Dropout struct with calloc so partial cleanup is always safe.
    Dropout *layer = calloc(1, sizeof(Dropout));
    if (layer == NULL) {
        return NULL;
    }

    // Step 3: Store hyperparameters and default to training mode (training = 1).
    layer->drop_prob = drop_prob;
    layer->scale     = 1.0f / (1.0f - drop_prob);
    layer->training  = 1;

    // Step 4: Pre-allocate out, d_in, and the binary mask once for the layer's lifetime.
    size_t total_size = (size_t)N * (size_t)H * (size_t)W * (size_t)C;
    layer->out  = create_tensor(N, H, W, C);
    layer->d_in = create_tensor(N, H, W, C);
    layer->mask = calloc(total_size, sizeof(unsigned char));

    if (layer->out == NULL || layer->d_in == NULL || layer->mask == NULL) {
        free_dropout(layer);
        return NULL;
    }

    return layer;
}

void free_dropout(Dropout *layer) {
    // Step 1: Guard against freeing a NULL pointer.
    if (layer == NULL) {
        return;
    }

    // Step 2: Release pre-allocated tensors, mask buffer, and the struct itself.
    free_tensor(layer->out);
    free_tensor(layer->d_in);
    free(layer->mask);
    free(layer);
}

Tensor *dropout_forward(Dropout *layer, const Tensor *in) {
    // Step 1: Validate pointers and verify the input shape fits pre-allocated buffers.
    if (layer == NULL || in == NULL) {
        return NULL;
    }
    if (in->N <= 0 || in->N > layer->d_in->N ||
        in->H != layer->d_in->H ||
        in->W != layer->d_in->W ||
        in->C != layer->d_in->C) {
        return NULL;
    }

    int N = in->N;
    int H = in->H;
    int W = in->W;
    int C = in->C;
    layer->out->N = N;

    // Step 2: Evaluation mode (training == 0) or no-op (drop_prob == 0.0f).
    // Copy activations straight through without dropping or scaling.
    if (layer->training == 0 || layer->drop_prob == 0.0f) {
        for (int n = 0; n < N; n++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    for (int c = 0; c < C; c++) {
                        size_t in_i  = tensor_idx(in, n, h, w, c);
                        size_t out_i = tensor_idx(layer->out, n, h, w, c);
                        layer->mask[out_i]      = 1;
                        layer->out->data[out_i] = in->data[in_i];
                    }
                }
            }
        }
        return layer->out;
    }

    // Step 3: Training mode — roll an independent uniform random value r in [0.0, 1.0)
    // for every element (n, h, w, c). Drop with probability drop_prob; otherwise scale
    // by 1 / (1 - drop_prob) so the expected activation matches evaluation mode.
    for (int n = 0; n < N; n++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                for (int c = 0; c < C; c++) {
                    size_t in_i  = tensor_idx(in, n, h, w, c);
                    size_t out_i = tensor_idx(layer->out, n, h, w, c);

                    double r = (double)rand() / ((double)RAND_MAX + 1.0);
                    if (r < (double)layer->drop_prob) {
                        layer->mask[out_i]      = 0;
                        layer->out->data[out_i] = 0.0f;
                    } else {
                        layer->mask[out_i]      = 1;
                        layer->out->data[out_i] = in->data[in_i] * layer->scale;
                    }
                }
            }
        }
    }

    return layer->out;
}

Tensor *dropout_backprop(Dropout *layer, const Tensor *d_out) {
    // Step 1: Validate pointers and verify upstream gradient shape fits pre-allocated buffers.
    if (layer == NULL || d_out == NULL) {
        return NULL;
    }
    if (d_out->N <= 0 || d_out->N > layer->d_in->N ||
        d_out->H != layer->d_in->H ||
        d_out->W != layer->d_in->W ||
        d_out->C != layer->d_in->C) {
        return NULL;
    }

    int N = d_out->N;
    int H = d_out->H;
    int W = d_out->W;
    int C = d_out->C;

    // Step 2: Evaluation mode — forward was identity (y = x), so dy/dx = 1.
    if (layer->training == 0) {
        for (int n = 0; n < N; n++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    for (int c = 0; c < C; c++) {
                        size_t dout_i = tensor_idx(d_out, n, h, w, c);
                        size_t din_i  = tensor_idx(layer->d_in, n, h, w, c);
                        layer->d_in->data[din_i] = d_out->data[dout_i];
                    }
                }
            }
        }
        return layer->d_in;
    }

    // Step 3: Training mode — reuse the exact binary mask from dropout_forward.
    // Dropped neurons (mask == 0) receive 0 gradient; surviving neurons (mask == 1)
    // pass upstream gradient multiplied by the same inverted scale factor.
    for (int n = 0; n < N; n++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                for (int c = 0; c < C; c++) {
                    size_t dout_i = tensor_idx(d_out, n, h, w, c);
                    size_t din_i  = tensor_idx(layer->d_in, n, h, w, c);

                    if (layer->mask[din_i] == 1) {
                        layer->d_in->data[din_i] = d_out->data[dout_i] * layer->scale;
                    } else {
                        layer->d_in->data[din_i] = 0.0f;
                    }
                }
            }
        }
    }

    return layer->d_in;
}
