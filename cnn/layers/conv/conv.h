#ifndef CONV_H
#define CONV_H

#include "cnn/tensor/tensor.h"

typedef struct {
    int num_filters;       // number of filters = output channels (C_out)
    int kernel_size;       // square kernel side length (e.g., 3 for 3x3)
    int stride;
    int pad;

    Tensor *kernels;       // shape: (num_filters, kernel_size, kernel_size, in_C) -> 1 for grayscale, 3 for RGB
    Tensor *biases;        // shape: (1, 1, 1, num_filters) one bias weight per filter
    Tensor *d_kernels;     // shape: (num_filters, kernel_size, kernel_size, in_C) kernel gradients
    Tensor *d_biases;      // shape: (1, 1, 1, num_filters) bias gradients

    Tensor *out;           // shape: (N, H_out, W_out, num_filters)
    Tensor *d_in;          // shape: (N, H, W, in_C)
    const Tensor *last_in; // cached input from forward pass (borrowed, not freed)
} Conv2D;

Conv2D *create_conv(int N, int H, int W, int C,
                    int num_filters, int kernel_size, int stride, int pad);
void free_conv(Conv2D *layer);
Tensor *conv_forward(Conv2D *layer, const Tensor *in);
Tensor *conv_backprop(Conv2D *layer, const Tensor *d_out);

#endif