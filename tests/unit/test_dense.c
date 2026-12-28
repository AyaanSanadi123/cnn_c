#include <stdlib.h>
#include <string.h>
#include "tests/test_common.h"
#include "cnn/layers/dense/dense.h"

static void test_dense_guards_and_forward(void) {
    // Step 1: Invalid dimension guards.
    TEST_CHECK(create_dense(0, 2, 2, 1, 4, INIT_HE) == NULL, "reject N == 0");
    TEST_CHECK(create_dense(2, 0, 2, 1, 4, INIT_HE) == NULL, "reject H == 0");
    TEST_CHECK(create_dense(2, 2, 2, 1, 0, INIT_XAVIER) == NULL, "reject out_features == 0");

    // Step 2: Hand-verified forward pass with implicit 4D NHWC flatten (N=1, H=1, W=2, C=2 -> 4 features).
    Dense *layer = create_dense(1, 1, 2, 2, 2, INIT_XAVIER);
    TEST_CHECK(layer != NULL, "create Dense(4 -> 2)");
    TEST_CHECK(layer->in_features == 4 && layer->out_features == 2, "in/out features match");

    Tensor *in = create_tensor(1, 1, 2, 2);
    in->data[tensor_idx(in, 0, 0, 0, 0)] = 1.0f;
    in->data[tensor_idx(in, 0, 0, 0, 1)] = 2.0f;
    in->data[tensor_idx(in, 0, 0, 1, 0)] = 3.0f;
    in->data[tensor_idx(in, 0, 0, 1, 1)] = 4.0f;

    // Set neuron 0 weights = [1, 1, 1, 1], bias = 0.5 -> 1+2+3+4+0.5 = 10.5
    // Set neuron 1 weights = [2, 0, -1, 1], bias = -1.0 -> 2+0-3+4-1 = 2.0
    real_t w0[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    real_t w1[4] = {2.0f, 0.0f, -1.0f, 1.0f};
    for (int i = 0; i < 4; i++) {
        layer->weights->data[tensor_idx(layer->weights, 0, 0, i, 0)] = w0[i];
        layer->weights->data[tensor_idx(layer->weights, 0, 0, i, 1)] = w1[i];
    }
    layer->biases->data[tensor_idx(layer->biases, 0, 0, 0, 0)] = 0.5f;
    layer->biases->data[tensor_idx(layer->biases, 0, 0, 0, 1)] = -1.0f;

    Tensor *out = dense_forward(layer, in);
    TEST_NEAR(out->data[tensor_idx(out, 0, 0, 0, 0)], 10.5f, 1e-6f, "dense neuron 0 forward");
    TEST_NEAR(out->data[tensor_idx(out, 0, 0, 0, 1)],  2.0f, 1e-6f, "dense neuron 1 forward");

    free_tensor(in);
    free_dense(layer);
    free_dense(NULL);
}

static real_t dense_scalar_loss(Dense *layer, const Tensor *in, const Tensor *upstream) {
    Tensor *out = dense_forward(layer, in);
    real_t sum = 0.0f;
    for (int n = 0; n < out->N; n++) {
        for (int j = 0; j < out->C; j++) {
            size_t idx = tensor_idx(out, n, 0, 0, j);
            sum += out->data[idx] * upstream->data[idx];
        }
    }
    return sum;
}

static void test_dense_backprop_gradcheck(void) {
    srand(77);

    // Step 1: Create Dense taking a 4D NHWC tensor (N=2, H=2, W=2, C=3 -> 12 features -> 4 outputs).
    Dense *layer = create_dense(2, 2, 2, 3, 4, INIT_HE);
    TEST_CHECK(layer != NULL, "create Dense(2x2x3 -> 4)");

    Tensor *in = create_tensor(2, 2, 2, 3);
    Tensor *upstream = create_tensor(2, 1, 1, 4);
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
        for (int j = 0; j < upstream->C; j++) {
            size_t idx = tensor_idx(upstream, n, 0, 0, j);
            upstream->data[idx] = ((real_t)rand() / (real_t)RAND_MAX) - 0.5f;
        }
    }

    // Step 2: Snapshot weights & biases to verify dense_backprop never mutates them.
    size_t w_count = (size_t)layer->in_features * (size_t)layer->out_features;
    size_t b_count = (size_t)layer->out_features;
    real_t *w_before = malloc(w_count * sizeof(real_t));
    real_t *b_before = malloc(b_count * sizeof(real_t));
    memcpy(w_before, layer->weights->data, w_count * sizeof(real_t));
    memcpy(b_before, layer->biases->data, b_count * sizeof(real_t));

    dense_forward(layer, in);
    Tensor *d_in = dense_backprop(layer, upstream);

    TEST_CHECK(memcmp(w_before, layer->weights->data, w_count * sizeof(real_t)) == 0,
               "dense_backprop does not mutate weights");
    TEST_CHECK(memcmp(b_before, layer->biases->data, b_count * sizeof(real_t)) == 0,
               "dense_backprop does not mutate biases");

    // Step 3: Finite-difference checks for d_in, d_weights, and d_biases.
    real_t eps = 1e-3f;
    real_t max_err_in = 0.0f;
    for (int n = 0; n < in->N; n++) {
        for (int h = 0; h < in->H; h++) {
            for (int w = 0; w < in->W; w++) {
                for (int c = 0; c < in->C; c++) {
                    size_t idx = tensor_idx(in, n, h, w, c);
                    real_t orig = in->data[idx];
                    in->data[idx] = orig + eps;
                    real_t lp = dense_scalar_loss(layer, in, upstream);
                    in->data[idx] = orig - eps;
                    real_t lm = dense_scalar_loss(layer, in, upstream);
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
    TEST_NEAR(max_err_in, 0.0f, 5e-3f, "dense d_in finite-difference check");

    real_t max_err_w = 0.0f;
    for (int i = 0; i < layer->in_features; i++) {
        for (int j = 0; j < layer->out_features; j++) {
            size_t idx = tensor_idx(layer->weights, 0, 0, i, j);
            real_t orig = layer->weights->data[idx];
            layer->weights->data[idx] = orig + eps;
            real_t lp = dense_scalar_loss(layer, in, upstream);
            layer->weights->data[idx] = orig - eps;
            real_t lm = dense_scalar_loss(layer, in, upstream);
            layer->weights->data[idx] = orig;

            real_t num_g = (lp - lm) / (2.0f * eps);
            real_t err = fabsf(num_g - layer->d_weights->data[idx]);
            if (err > max_err_w) {
                max_err_w = err;
            }
        }
    }
    TEST_NEAR(max_err_w, 0.0f, 5e-3f, "dense d_weights finite-difference check");

    real_t max_err_b = 0.0f;
    for (int j = 0; j < layer->out_features; j++) {
        size_t idx = tensor_idx(layer->biases, 0, 0, 0, j);
        real_t orig = layer->biases->data[idx];
        layer->biases->data[idx] = orig + eps;
        real_t lp = dense_scalar_loss(layer, in, upstream);
        layer->biases->data[idx] = orig - eps;
        real_t lm = dense_scalar_loss(layer, in, upstream);
        layer->biases->data[idx] = orig;

        real_t num_g = (lp - lm) / (2.0f * eps);
        real_t err = fabsf(num_g - layer->d_biases->data[idx]);
        if (err > max_err_b) {
            max_err_b = err;
        }
    }
    TEST_NEAR(max_err_b, 0.0f, 5e-3f, "dense d_biases finite-difference check");

    free(w_before);
    free(b_before);
    free_tensor(in);
    free_tensor(upstream);
    free_dense(layer);
}

int main(void) {
    test_dense_guards_and_forward();
    test_dense_backprop_gradcheck();
    return TEST_SUMMARY("Unit: Dense");
}
