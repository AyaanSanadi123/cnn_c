#include <stdlib.h>
#include <math.h>
#include "tests/test_common.h"
#include "cnn/layers/dropout/dropout.h"

static void test_dropout_guards(void) {
    // Step 1: Reject invalid dimensions and out-of-range drop_prob values.
    TEST_CHECK(create_dropout(0, 4, 4, 3, 0.5f) == NULL, "reject N == 0");
    TEST_CHECK(create_dropout(2, 0, 4, 3, 0.5f) == NULL, "reject H == 0");
    TEST_CHECK(create_dropout(2, 4, -1, 3, 0.5f) == NULL, "reject W < 0");
    TEST_CHECK(create_dropout(2, 4, 4, 0, 0.5f) == NULL, "reject C == 0");
    TEST_CHECK(create_dropout(2, 4, 4, 3, -0.01f) == NULL, "reject drop_prob < 0");
    TEST_CHECK(create_dropout(2, 4, 4, 3, 1.0f) == NULL, "reject drop_prob == 1.0");
    TEST_CHECK(create_dropout(2, 4, 4, 3, 1.5f) == NULL, "reject drop_prob > 1.0");
    TEST_CHECK(create_dropout(2, 4, 4, 3, NAN) == NULL, "reject drop_prob == NaN");

    // Step 2: Verify NULL-safe free and shape mismatch guards on forward/backprop.
    free_dropout(NULL);
    TEST_CHECK(1, "free_dropout(NULL) is safe");

    Dropout *drop = create_dropout(2, 1, 1, 4, 0.5f);
    Tensor *wrong = create_tensor(2, 1, 1, 5);
    Tensor *too_big = create_tensor(3, 1, 1, 4);
    TEST_CHECK(drop != NULL, "create valid Dropout(2, 1, 1, 4, 0.5)");
    TEST_CHECK(dropout_forward(NULL, wrong) == NULL, "forward rejects NULL layer");
    TEST_CHECK(dropout_forward(drop, NULL) == NULL, "forward rejects NULL input");
    TEST_CHECK(dropout_forward(drop, wrong) == NULL, "forward rejects mismatched channels");
    TEST_CHECK(dropout_forward(drop, too_big) == NULL, "forward rejects N > allocated N");
    TEST_CHECK(dropout_backprop(NULL, wrong) == NULL, "backprop rejects NULL layer");
    TEST_CHECK(dropout_backprop(drop, NULL) == NULL, "backprop rejects NULL d_out");
    TEST_CHECK(dropout_backprop(drop, wrong) == NULL, "backprop rejects mismatched channels");

    free_tensor(wrong);
    free_tensor(too_big);
    free_dropout(drop);
}

static void test_dropout_eval_mode_and_zero_prob(void) {
    srand(123);

    // Step 1: In eval mode (training == 0), forward and backprop must both be exact identity.
    Dropout *drop = create_dropout(2, 1, 1, 6, 0.5f);
    TEST_CHECK(drop != NULL, "create Dropout for eval mode test");
    TEST_CHECK(drop->training == 1, "Dropout defaults to training == 1");
    TEST_NEAR(drop->scale, 2.0f, 1e-6f, "scale == 1 / (1 - 0.5) == 2.0");

    Tensor *in = create_tensor(2, 1, 1, 6);
    Tensor *d_out = create_tensor(2, 1, 1, 6);
    for (int n = 0; n < 2; n++) {
        for (int c = 0; c < 6; c++) {
            size_t idx = tensor_idx(in, n, 0, 0, c);
            in->data[idx] = (real_t)(n * 6 + c + 1) * 0.5f;
            d_out->data[idx] = (real_t)(c + 1) * -0.25f;
        }
    }

    drop->training = 0;
    Tensor *out1 = dropout_forward(drop, in);
    Tensor *out2 = dropout_forward(drop, in);
    Tensor *d_in = dropout_backprop(drop, d_out);

    for (int n = 0; n < 2; n++) {
        for (int c = 0; c < 6; c++) {
            size_t idx = tensor_idx(in, n, 0, 0, c);
            TEST_NEAR(out1->data[idx], in->data[idx], 1e-6f, "eval forward equals input");
            TEST_NEAR(out2->data[idx], in->data[idx], 1e-6f, "eval forward is deterministic");
            TEST_NEAR(d_in->data[idx], d_out->data[idx], 1e-6f, "eval backprop equals d_out");
        }
    }

    // Step 2: Variable smaller batch N = 1 in eval mode works cleanly.
    Tensor *single = create_tensor(1, 1, 1, 6);
    for (int c = 0; c < 6; c++) {
        size_t idx = tensor_idx(single, 0, 0, 0, c);
        single->data[idx] = (real_t)(c + 2);
    }
    Tensor *single_out = dropout_forward(drop, single);
    TEST_CHECK(single_out != NULL && single_out->N == 1, "forward accepts N = 1 <= max_N");
    for (int c = 0; c < 6; c++) {
        size_t idx = tensor_idx(single_out, 0, 0, 0, c);
        TEST_NEAR(single_out->data[idx], (real_t)(c + 2), 1e-6f, "N = 1 eval forward matches input");
    }

    // Step 3: drop_prob == 0.0f in training mode is a clean no-op with scale == 1.0f.
    Dropout *noop = create_dropout(2, 1, 1, 6, 0.0f);
    TEST_CHECK(noop != NULL, "create Dropout with drop_prob == 0.0");
    TEST_NEAR(noop->scale, 1.0f, 1e-6f, "drop_prob == 0.0 has scale == 1.0");
    Tensor *noop_out = dropout_forward(noop, in);
    Tensor *noop_din = dropout_backprop(noop, d_out);
    for (int n = 0; n < 2; n++) {
        for (int c = 0; c < 6; c++) {
            size_t idx = tensor_idx(in, n, 0, 0, c);
            TEST_CHECK(noop->mask[idx] == 1, "drop_prob == 0.0 keeps all elements");
            TEST_NEAR(noop_out->data[idx], in->data[idx], 1e-6f, "drop_prob == 0.0 forward is identity");
            TEST_NEAR(noop_din->data[idx], d_out->data[idx], 1e-6f, "drop_prob == 0.0 backprop is identity");
        }
    }

    free_tensor(single);
    free_tensor(in);
    free_tensor(d_out);
    free_dropout(drop);
    free_dropout(noop);
}

static void test_dropout_train_scaling_and_statistics(void) {
    srand(42);

    // Step 1: Run training forward on a large tensor (4 * 16 * 16 * 8 = 8192 elements)
    // with p = 0.25 (scale = 4/3) to verify exact per-element scaling and empirical drop rate.
    int N = 4;
    int H = 16;
    int W = 16;
    int C = 8;
    real_t p = 0.25f;
    real_t expected_scale = 1.0f / (1.0f - p);

    Dropout *drop = create_dropout(N, H, W, C, p);
    Tensor *in = create_tensor(N, H, W, C);
    TEST_CHECK(drop != NULL && in != NULL, "create large Dropout(4, 16, 16, 8, 0.25)");

    size_t total = (size_t)N * (size_t)H * (size_t)W * (size_t)C;
    real_t input_val = 1.5f;
    for (int n = 0; n < N; n++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                for (int c = 0; c < C; c++) {
                    size_t idx = tensor_idx(in, n, h, w, c);
                    in->data[idx] = input_val;
                }
            }
        }
    }

    Tensor *out = dropout_forward(drop, in);
    TEST_CHECK(out != NULL, "training forward succeeds");

    int dropped_count = 0;
    int exact_match_ok = 1;
    double sum_out = 0.0;

    for (int n = 0; n < N; n++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                for (int c = 0; c < C; c++) {
                    size_t idx = tensor_idx(out, n, h, w, c);
                    real_t val = out->data[idx];
                    sum_out += (double)val;

                    if (drop->mask[idx] == 0) {
                        dropped_count += 1;
                        if (fabsf(val - 0.0f) > 1e-6f) {
                            exact_match_ok = 0;
                        }
                    } else if (drop->mask[idx] == 1) {
                        if (fabsf(val - input_val * expected_scale) > 1e-5f) {
                            exact_match_ok = 0;
                        }
                    } else {
                        exact_match_ok = 0;
                    }
                }
            }
        }
    }

    real_t drop_rate = (real_t)dropped_count / (real_t)total;
    real_t mean_out = (real_t)(sum_out / (double)total);

    TEST_CHECK(exact_match_ok == 1, "every element matches mask * input * (1 / (1 - p))");
    TEST_NEAR(drop_rate, p, 0.03f, "empirical drop rate close to p = 0.25");
    TEST_NEAR(mean_out, input_val, 0.08f, "inverted dropout preserves expected activation mean");

    // Step 2: Verify a second forward pass rolls a fresh random mask (not stuck on the first).
    unsigned char *first_mask = malloc(total * sizeof(unsigned char));
    for (size_t i = 0; i < total; i++) {
        first_mask[i] = drop->mask[i];
    }

    dropout_forward(drop, in);
    int diffs = 0;
    for (size_t i = 0; i < total; i++) {
        if (drop->mask[i] != first_mask[i]) {
            diffs += 1;
        }
    }
    TEST_CHECK(diffs > 0, "consecutive training forwards sample a new mask");

    free(first_mask);
    free_tensor(in);
    free_dropout(drop);
}

static void test_dropout_backprop_and_gradcheck(void) {
    srand(99);

    // Step 1: Run forward + backprop in training mode with p = 0.4 (scale = 1 / 0.6).
    int N = 2;
    int H = 2;
    int W = 2;
    int C = 4;
    real_t p = 0.4f;

    Dropout *drop = create_dropout(N, H, W, C, p);
    Tensor *in = create_tensor(N, H, W, C);
    Tensor *d_out = create_tensor(N, H, W, C);

    for (int n = 0; n < N; n++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                for (int c = 0; c < C; c++) {
                    size_t idx = tensor_idx(in, n, h, w, c);
                    in->data[idx] = ((real_t)rand() / (real_t)RAND_MAX) * 2.0f - 1.0f;
                    d_out->data[idx] = ((real_t)rand() / (real_t)RAND_MAX) * 2.0f - 1.0f;
                }
            }
        }
    }

    dropout_forward(drop, in);
    Tensor *d_in = dropout_backprop(drop, d_out);
    TEST_CHECK(d_in != NULL, "training backprop succeeds");

    // Step 2: Check exact mask routing and finite-difference gradient holding the mask fixed.
    // For fixed mask m_i and scalar loss L = sum_i(d_out_i * (x_i * m_i * scale)),
    // (L(x_i + eps) - L(x_i - eps)) / (2 * eps) must equal d_in_i.
    real_t eps = 1e-3f;
    real_t max_err = 0.0f;

    for (int n = 0; n < N; n++) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                for (int c = 0; c < C; c++) {
                    size_t idx = tensor_idx(in, n, h, w, c);

                    real_t expected_grad;
                    if (drop->mask[idx] == 1) {
                        expected_grad = d_out->data[idx] * drop->scale;
                    } else {
                        expected_grad = 0.0f;
                    }
                    TEST_NEAR(d_in->data[idx], expected_grad, 1e-6f, "backprop routes d_out * mask * scale");

                    real_t orig = in->data[idx];
                    real_t m_scale;
                    if (drop->mask[idx] == 1) {
                        m_scale = drop->scale;
                    } else {
                        m_scale = 0.0f;
                    }

                    real_t lp = d_out->data[idx] * ((orig + eps) * m_scale);
                    real_t lm = d_out->data[idx] * ((orig - eps) * m_scale);
                    real_t num_grad = (lp - lm) / (2.0f * eps);
                    real_t err = fabsf(num_grad - d_in->data[idx]);
                    if (err > max_err) {
                        max_err = err;
                    }
                }
            }
        }
    }

    TEST_NEAR(max_err, 0.0f, 1e-3f, "dropout finite-difference gradcheck matches analytic d_in");

    free_tensor(in);
    free_tensor(d_out);
    free_dropout(drop);
}

int main(void) {
    test_dropout_guards();
    test_dropout_eval_mode_and_zero_prob();
    test_dropout_train_scaling_and_statistics();
    test_dropout_backprop_and_gradcheck();
    return TEST_SUMMARY("Unit: Dropout");
}
