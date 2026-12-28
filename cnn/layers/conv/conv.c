#include "conv.h"
#include <stdlib.h>
#include <math.h>

Conv2D *create_conv(int N, int H, int W, int C,
                    int num_filters, int kernel_size, int stride, int pad) {
    // Step 1: Validate input dimensions and hyperparameters so we never
    // divide by zero or allocate zero/negative-sized tensors.
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) {
        return NULL;
    }
    if (num_filters <= 0 || kernel_size <= 0 || stride <= 0 || pad < 0) {
        return NULL;
    }

    // Step 2: Compute the spatial dimensions (H_out, W_out) of the output feature map.
    int H_out = (H + 2 * pad - kernel_size) / stride + 1;
    int W_out = (W + 2 * pad - kernel_size) / stride + 1;
    if (H_out <= 0 || W_out <= 0) {
        return NULL;
    }

    // Step 3: Allocate the Conv2D struct with calloc so all pointers start as NULL
    // (making free_conv safe if any later allocation fails).
    Conv2D *layer = calloc(1, sizeof(Conv2D));
    if (layer == NULL) {
        return NULL;
    }

    layer->num_filters = num_filters;
    layer->kernel_size = kernel_size;
    layer->stride = stride;
    layer->pad = pad;

    // Step 4: Pre-allocate learnable parameters (kernels, biases), their gradient
    // buffers (d_kernels, d_biases), and reusable forward/backward buffers (out, d_in) once upfront.
    layer->kernels   = create_tensor(num_filters, kernel_size, kernel_size, C);
    layer->biases    = create_tensor(1, 1, 1, num_filters); // starts at 0.0f
    layer->d_kernels = create_tensor(num_filters, kernel_size, kernel_size, C);
    layer->d_biases  = create_tensor(1, 1, 1, num_filters);
    layer->out       = create_tensor(N, H_out, W_out, num_filters);
    layer->d_in      = create_tensor(N, H, W, C);
    layer->last_in   = NULL;

    if (layer->kernels == NULL || layer->biases == NULL ||
        layer->d_kernels == NULL || layer->d_biases == NULL ||
        layer->out == NULL || layer->d_in == NULL) {
        free_conv(layer);
        return NULL;
    }

    // Step 5: Initialize kernel weights with He/Kaiming uniform initialization
    // in [-limit, +limit], suited for Conv2D layers followed by ReLU.
    // fan_in is the number of input values each filter multiplies for one output pixel.
    int fan_in = kernel_size * kernel_size * C;
    real_t limit = sqrtf(6.0f / (real_t)fan_in);

    for (int f = 0; f < num_filters; f++) {
        for (int kh = 0; kh < kernel_size; kh++) {
            for (int kw = 0; kw < kernel_size; kw++) {
                for (int ic = 0; ic < C; ic++) {
                    size_t k_idx = tensor_idx(layer->kernels, f, kh, kw, ic);
                    real_t r = (real_t)rand() / (real_t)RAND_MAX; // random in [0.0, 1.0]
                    layer->kernels->data[k_idx] = (r * 2.0f - 1.0f) * limit;
                }
            }
        }
    }

    return layer;
}

void free_conv(Conv2D *layer) {
    // Step 1: Guard against freeing a NULL pointer.
    if (layer == NULL) {
        return;
    }

    // Step 2: Free all tensors owned by this layer.
    // Note: do NOT free layer->last_in; it is borrowed from the previous layer.
    free_tensor(layer->kernels);
    free_tensor(layer->biases);
    free_tensor(layer->d_kernels);
    free_tensor(layer->d_biases);
    free_tensor(layer->out);
    free_tensor(layer->d_in);

    // Step 3: Free the Conv2D struct itself.
    free(layer);
}

// File-local helper: computes (W * x + b) for one output pixel (n, oh, ow, f)
// by sliding filter f across the matching kernel_size x kernel_size x in_C patch.
static real_t conv_patch_dot(const Conv2D *layer, const Tensor *in,
                             int n, int oh, int ow, int f) {
    // Step 1: Start the accumulator with this filter's bias (+ b).
    size_t b_idx = tensor_idx(layer->biases, 0, 0, 0, f);
    real_t sum = layer->biases->data[b_idx]; // we need to add the bias at the end anyway, so just initilse it here anyway 

    // Step 2: Loop over the kernel's spatial patch (kh, kw) and every input channel (ic).
    for (int kh = 0; kh < layer->kernel_size; kh++) {
        int ih = oh * layer->stride + kh - layer->pad;
        // Out-of-bounds rows correspond to zero-padding (0 * weight = 0), so skip them.
        if (ih < 0 || ih >= in->H) {
            continue;
        }

        for (int kw = 0; kw < layer->kernel_size; kw++) {
            int iw = ow * layer->stride + kw - layer->pad;
            // Out-of-bounds columns correspond to zero-padding, so skip them.
            if (iw < 0 || iw >= in->W) {
                continue;
            }

            for (int ic = 0; ic < in->C; ic++) {
                size_t in_idx = tensor_idx(in, n, ih, iw, ic); // find the pixel index of the input image
                size_t k_idx  = tensor_idx(layer->kernels, f, kh, kw, ic); // find the pixel index of the kernal to be used
                sum += in->data[in_idx] * layer->kernels->data[k_idx];
            }
        }
    }

    return sum;
}

Tensor *conv_forward(Conv2D *layer, const Tensor *in) {
    // Step 1: Cache the input pointer so conv_backprop can compute kernel gradients later.
    layer->last_in = in;

    // Step 2: Grab the output feature map dimensions.
    int N     = layer->out->N;
    int H_out = layer->out->H;
    int W_out = layer->out->W;
    int F     = layer->num_filters;

    // Step 3: Visit every output cell (n, oh, ow, f) and compute its dot product + bias.
    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < H_out; oh++) {
            for (int ow = 0; ow < W_out; ow++) {
                for (int f = 0; f < F; f++) {
                    real_t val = conv_patch_dot(layer, in, n, oh, ow, f);
                    size_t out_idx = tensor_idx(layer->out, n, oh, ow, f);
                    layer->out->data[out_idx] = val;
                }
            }
        }
    }

    // Step 4: Return the pre-allocated output feature map for the next layer.
    return layer->out;
}

// File-local helper: distributes one output pixel's gradient (d_out[n, oh, ow, f])
// back onto the matching input patch in layer->d_in using the OLD kernel weights.
static void conv_accum_d_in_patch(Conv2D *layer, real_t grad_out,
                                  int n, int oh, int ow, int f) {
    int H_in = layer->d_in->H;
    int W_in = layer->d_in->W;
    int C_in = layer->d_in->C;

    for (int kh = 0; kh < layer->kernel_size; kh++) {
        int ih = oh * layer->stride + kh - layer->pad;
        if (ih < 0 || ih >= H_in) {
            continue;
        }

        for (int kw = 0; kw < layer->kernel_size; kw++) {
            int iw = ow * layer->stride + kw - layer->pad;
            if (iw < 0 || iw >= W_in) {
                continue;
            }

            for (int ic = 0; ic < C_in; ic++) {
                size_t d_in_idx = tensor_idx(layer->d_in, n, ih, iw, ic);
                size_t k_idx    = tensor_idx(layer->kernels, f, kh, kw, ic);
                layer->d_in->data[d_in_idx] += grad_out * layer->kernels->data[k_idx];
            }
        }
    }
}

// File-local helper: computes the total gradient for one kernel weight (f, kh, kw, ic)
// by summing (in * d_out) across every image n and output position (oh, ow).
static real_t conv_kernel_grad(const Conv2D *layer, const Tensor *in,
                               const Tensor *d_out, int f, int kh, int kw, int ic) {
    int N     = d_out->N;
    int H_out = d_out->H;
    int W_out = d_out->W;
    real_t grad_k = 0.0f;

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < H_out; oh++) {
            int ih = oh * layer->stride + kh - layer->pad;
            if (ih < 0 || ih >= in->H) {
                continue;
            }

            for (int ow = 0; ow < W_out; ow++) {
                int iw = ow * layer->stride + kw - layer->pad;
                if (iw < 0 || iw >= in->W) {
                    continue;
                }

                size_t in_idx    = tensor_idx(in, n, ih, iw, ic);
                size_t d_out_idx = tensor_idx(d_out, n, oh, ow, f);
                grad_k += in->data[in_idx] * d_out->data[d_out_idx];
            }
        }
    }

    return grad_k; // this is the loss of one single float inside one kernal
}

// File-local helper: computes the total gradient for filter f's bias
// by summing d_out[n, oh, ow, f] across every image n and output position (oh, ow).
static real_t conv_bias_grad(const Tensor *d_out, int f) {
    int N     = d_out->N;
    int H_out = d_out->H;
    int W_out = d_out->W;
    real_t grad_b = 0.0f;

    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < H_out; oh++) {
            for (int ow = 0; ow < W_out; ow++) {
                size_t d_out_idx = tensor_idx(d_out, n, oh, ow, f);
                grad_b += d_out->data[d_out_idx];
            }
        }
    }

    return grad_b;
}

Tensor *conv_backprop(Conv2D *layer, const Tensor *d_out) { // d_out shape (N, H_out, W_out, num_filters)
    const Tensor *in = layer->last_in;

    int N     = d_out->N;
    int H_out = d_out->H;
    int W_out = d_out->W;
    int F     = layer->num_filters;
    int C_in  = in->C;

    // Step 1: Reset layer->d_in to all 0.0f so we can accumulate (+=) fresh
    // gradients without leftover values from the previous training step.
    for (int n = 0; n < layer->d_in->N; n++) {
        for (int h = 0; h < layer->d_in->H; h++) {
            for (int w = 0; w < layer->d_in->W; w++) {
                for (int c = 0; c < layer->d_in->C; c++) {
                    size_t d_in_idx = tensor_idx(layer->d_in, n, h, w, c);
                    layer->d_in->data[d_in_idx] = 0.0f;
                }
            }
        }
    }

    // Step 2: Compute d_in using the current kernel weights (weights are not mutated here;
    // the Optimizer applies updates after backprop completes).
    for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < H_out; oh++) {
            for (int ow = 0; ow < W_out; ow++) {
                for (int f = 0; f < F; f++) {
                    size_t d_out_idx = tensor_idx(d_out, n, oh, ow, f);
                    real_t grad_out = d_out->data[d_out_idx];
                    conv_accum_d_in_patch(layer, grad_out, n, oh, ow, f);
                }
            }
        }
    }

    // Step 3: Compute each kernel weight's gradient and store it in layer->d_kernels.
    for (int f = 0; f < F; f++) {
        for (int kh = 0; kh < layer->kernel_size; kh++) {
            for (int kw = 0; kw < layer->kernel_size; kw++) {
                for (int ic = 0; ic < C_in; ic++) {
                    real_t grad_k = conv_kernel_grad(layer, in, d_out, f, kh, kw, ic);
                    size_t k_idx = tensor_idx(layer->d_kernels, f, kh, kw, ic);
                    layer->d_kernels->data[k_idx] = grad_k;
                }
            }
        }
    }

    // Step 4: Compute each filter's bias gradient and store it in layer->d_biases.
    for (int f = 0; f < F; f++) {
        real_t grad_b = conv_bias_grad(d_out, f);
        size_t b_idx = tensor_idx(layer->d_biases, 0, 0, 0, f);
        layer->d_biases->data[b_idx] = grad_b;
    }

    // Step 5: Return d_in for the previous layer in the network.
    return layer->d_in;
}
