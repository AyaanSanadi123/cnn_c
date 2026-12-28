#include <stdlib.h>
#include <string.h>
#include "tests/test_common.h"
#include "cnn/layers/conv/conv.h"

static void test_conv_guards_and_forward_exact(void) {
    // Step 1: Verify invalid hyperparameter guards.
    TEST_CHECK(create_conv(0, 5, 5, 1, 2, 3, 1, 0) == NULL, "reject N == 0");
    TEST_CHECK(create_conv(1, 5, 5, 1, 0, 3, 1, 0) == NULL, "reject num_filters == 0");
    TEST_CHECK(create_conv(1, 5, 5, 1, 2, 0, 1, 0) == NULL, "reject kernel_size == 0");
    TEST_CHECK(create_conv(1, 5, 5, 1, 2, 3, 0, 0) == NULL, "reject stride == 0");
    TEST_CHECK(create_conv(1, 5, 5, 1, 2, 3, 1, -1) == NULL, "reject pad < 0");
    TEST_CHECK(create_conv(1, 2, 2, 1, 2, 5, 1, 0) == NULL, "reject kernel larger than input");

    // Step 2: Hand-verified 2x2 convolution on a 1x3x3x1 input (stride=1, pad=0).
    Conv2D *conv = create_conv(1, 3, 3, 1, 1, 2, 1, 0);
    TEST_CHECK(conv != NULL, "create 2x2 conv");
    TEST_CHECK(conv->out->H == 2 && conv->out->W == 2 && conv->out->C == 1, "output shape is (1,2,2,1)");

    Tensor *in = create_tensor(1, 3, 3, 1);
    real_t vals[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    for (int h = 0; h < 3; h++) {
        for (int w = 0; w < 3; w++) {
            size_t idx = tensor_idx(in, 0, h, w, 0);
            in->data[idx] = vals[h * 3 + w];
        }
    }

    // Kernel = [[1, 0], [0, 1]], bias = 0.5 -> sums main diagonal of each 2x2 patch + 0.5
    conv->kernels->data[tensor_idx(conv->kernels, 0, 0, 0, 0)] = 1.0f;
    conv->kernels->data[tensor_idx(conv->kernels, 0, 0, 1, 0)] = 0.0f;
    conv->kernels->data[tensor_idx(conv->kernels, 0, 1, 0, 0)] = 0.0f;
    conv->kernels->data[tensor_idx(conv->kernels, 0, 1, 1, 0)] = 1.0f;
    conv->biases->data[tensor_idx(conv->biases, 0, 0, 0, 0)]   = 0.5f;

    Tensor *out = conv_forward(conv, in);
    TEST_NEAR(out->data[tensor_idx(out, 0, 0, 0, 0)], 1.0f + 5.0f + 0.5f, 1e-6f, "patch (0,0) dot + bias");
    TEST_NEAR(out->data[tensor_idx(out, 0, 0, 1, 0)], 2.0f + 6.0f + 0.5f, 1e-6f, "patch (0,1) dot + bias");
    TEST_NEAR(out->data[tensor_idx(out, 0, 1, 0, 0)], 4.0f + 8.0f + 0.5f, 1e-6f, "patch (1,0) dot + bias");
    TEST_NEAR(out->data[tensor_idx(out, 0, 1, 1, 0)], 5.0f + 9.0f + 0.5f, 1e-6f, "patch (1,1) dot + bias");

    free_tensor(in);
    free_conv(conv);
    free_conv(NULL);
}

// Helper: scalar objective L = sum(conv_forward(conv, in) * upstream) for finite-diff check.
static real_t conv_scalar_loss(Conv2D *conv, const Tensor *in, const Tensor *upstream) {
    Tensor *out = conv_forward(conv, in);
    real_t sum = 0.0f;
    for (int n = 0; n < out->N; n++) {
        for (int h = 0; h < out->H; h++) {
            for (int w = 0; w < out->W; w++) {
                for (int c = 0; c < out->C; c++) {
                    size_t idx = tensor_idx(out, n, h, w, c);
                    sum += out->data[idx] * upstream->data[idx];
                }
            }
        }
    }
    return sum;
}

static void test_conv_backprop_gradcheck(void) {
    srand(123);

    // Step 1: Build a multi-channel padded/strided Conv2D: (2, 5, 5, 3) -> (2, 3, 3, 4).
    Conv2D *conv = create_conv(2, 5, 5, 3, 4, 3, 2, 1);
    TEST_CHECK(conv != NULL, "create strided padded RGB Conv2D");

    Tensor *in = create_tensor(2, 5, 5, 3);
    Tensor *upstream = create_tensor(conv->out->N, conv->out->H, conv->out->W, conv->out->C);

    for (int n = 0; n < in->N; n++) {
        for (int h = 0; h < in->H; h++) {
            for (int w = 0; w < in->W; w++) {
                for (int c = 0; c < in->C; c++) {
                    size_t idx = tensor_idx(in, n, h, w, c);
                    in->data[idx] = ((real_t)rand() / (real_t)RAND_MAX) - 0.5f;
                }
            }
        }
    }
    for (int n = 0; n < upstream->N; n++) {
        for (int h = 0; h < upstream->H; h++) {
            for (int w = 0; w < upstream->W; w++) {
                for (int c = 0; c < upstream->C; c++) {
                    size_t idx = tensor_idx(upstream, n, h, w, c);
                    upstream->data[idx] = ((real_t)rand() / (real_t)RAND_MAX) - 0.5f;
                }
            }
        }
    }

    // Step 2: Snapshot kernels & biases to verify conv_backprop never mutates weights.
    size_t k_count = (size_t)conv->kernels->N * conv->kernels->H * conv->kernels->W * conv->kernels->C;
    size_t b_count = (size_t)conv->biases->C;
    real_t *k_before = malloc(k_count * sizeof(real_t));
    real_t *b_before = malloc(b_count * sizeof(real_t));
    memcpy(k_before, conv->kernels->data, k_count * sizeof(real_t));
    memcpy(b_before, conv->biases->data, b_count * sizeof(real_t));

    conv_forward(conv, in);
    Tensor *d_in = conv_backprop(conv, upstream);

    TEST_CHECK(memcmp(k_before, conv->kernels->data, k_count * sizeof(real_t)) == 0,
               "conv_backprop does not mutate kernels");
    TEST_CHECK(memcmp(b_before, conv->biases->data, b_count * sizeof(real_t)) == 0,
               "conv_backprop does not mutate biases");

    // Step 3: Finite-difference checks for d_in, d_kernels, and d_biases.
    real_t eps = 1e-3f;
    real_t max_err_in = 0.0f;
    for (int n = 0; n < in->N; n++) {
        for (int h = 0; h < in->H; h++) {
            for (int w = 0; w < in->W; w++) {
                for (int c = 0; c < in->C; c++) {
                    size_t idx = tensor_idx(in, n, h, w, c);
                    real_t orig = in->data[idx];
                    in->data[idx] = orig + eps;
                    real_t lp = conv_scalar_loss(conv, in, upstream);
                    in->data[idx] = orig - eps;
                    real_t lm = conv_scalar_loss(conv, in, upstream);
                    in->data[idx] = orig;

                    real_t num_g = (lp - lm) / (2.0f * eps);
                    real_t err = fabsf(num_g - d_in->data[idx]);
                    if (err > max_err_in) {
                        max_err_in = err;
                    }
                }
            }
        }
    }
    TEST_NEAR(max_err_in, 0.0f, 5e-3f, "conv d_in finite-difference check");

    real_t max_err_k = 0.0f;
    for (int f = 0; f < conv->kernels->N; f++) {
        for (int kh = 0; kh < conv->kernels->H; kh++) {
            for (int kw = 0; kw < conv->kernels->W; kw++) {
                for (int ic = 0; ic < conv->kernels->C; ic++) {
                    size_t idx = tensor_idx(conv->kernels, f, kh, kw, ic);
                    real_t orig = conv->kernels->data[idx];
                    conv->kernels->data[idx] = orig + eps;
                    real_t lp = conv_scalar_loss(conv, in, upstream);
                    conv->kernels->data[idx] = orig - eps;
                    real_t lm = conv_scalar_loss(conv, in, upstream);
                    conv->kernels->data[idx] = orig;

                    real_t num_g = (lp - lm) / (2.0f * eps);
                    real_t err = fabsf(num_g - conv->d_kernels->data[idx]);
                    if (err > max_err_k) {
                        max_err_k = err;
                    }
                }
            }
        }
    }
    TEST_NEAR(max_err_k, 0.0f, 5e-3f, "conv d_kernels finite-difference check");

    real_t max_err_b = 0.0f;
    for (int f = 0; f < conv->num_filters; f++) {
        size_t idx = tensor_idx(conv->biases, 0, 0, 0, f);
        real_t orig = conv->biases->data[idx];
        conv->biases->data[idx] = orig + eps;
        real_t lp = conv_scalar_loss(conv, in, upstream);
        conv->biases->data[idx] = orig - eps;
        real_t lm = conv_scalar_loss(conv, in, upstream);
        conv->biases->data[idx] = orig;

        real_t num_g = (lp - lm) / (2.0f * eps);
        real_t err = fabsf(num_g - conv->d_biases->data[idx]);
        if (err > max_err_b) {
            max_err_b = err;
        }
    }
    TEST_NEAR(max_err_b, 0.0f, 5e-3f, "conv d_biases finite-difference check");

    free(k_before);
    free(b_before);
    free_tensor(in);
    free_tensor(upstream);
    free_conv(conv);
}

int main(void) {
    test_conv_guards_and_forward_exact();
    test_conv_backprop_gradcheck();
    return TEST_SUMMARY("Unit: Conv2D");
}
