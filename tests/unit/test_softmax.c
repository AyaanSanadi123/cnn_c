#include "tests/test_common.h"
#include "cnn/layers/softmax/softmax.h"

static void test_softmax_guards(void) {
    TEST_CHECK(create_softmax(0, 10) == NULL, "reject N == 0");
    TEST_CHECK(create_softmax(4, 0) == NULL, "reject num_classes == 0");
    TEST_CHECK(create_softmax(-2, 5) == NULL, "reject N < 0");
    free_softmax(NULL);
    TEST_CHECK(1, "free_softmax(NULL) is safe");
}

static void test_softmax_stability_and_gradcheck(void) {
    // Step 1: Test numerical stability on huge logits (without max-shift, expf(1000) overflows to Inf).
    Softmax *sm = create_softmax(2, 4);
    TEST_CHECK(sm != NULL, "create Softmax(N=2, classes=4)");

    Tensor *logits = create_tensor(2, 1, 1, 4);
    real_t s0[4] = {1000.0f, 1001.0f, 999.0f, 1000.5f};
    real_t s1[4] = {-500.0f, -498.5f, -499.0f, -501.0f};
    for (int c = 0; c < 4; c++) {
        logits->data[tensor_idx(logits, 0, 0, 0, c)] = s0[c];
        logits->data[tensor_idx(logits, 1, 0, 0, c)] = s1[c];
    }

    Tensor *probs = softmax_forward(sm, logits);
    for (int n = 0; n < 2; n++) {
        real_t row_sum = 0.0f;
        for (int c = 0; c < 4; c++) {
            real_t p = probs->data[tensor_idx(probs, n, 0, 0, c)];
            TEST_CHECK(isfinite(p) && p > 0.0f && p < 1.0f, "probability is finite and in (0, 1)");
            row_sum += p;
        }
        TEST_NEAR(row_sum, 1.0f, 1e-6f, "probabilities sum to 1.0");
    }

    // Step 2: Run fused Cross-Entropy backprop and check exact formula (prob - y) / N.
    int targets[2] = {1, 2};
    Tensor *d_in = softmax_backprop(sm, targets);

    real_t expected_loss = 0.0f;
    for (int n = 0; n < 2; n++) {
        real_t p_true = probs->data[tensor_idx(probs, n, 0, 0, targets[n])];
        expected_loss += -logf(p_true + 1e-7f);
    }
    expected_loss = expected_loss / 2.0f;
    TEST_NEAR(sm->loss, expected_loss, 1e-6f, "softmax->loss matches mean cross-entropy");

    for (int n = 0; n < 2; n++) {
        for (int c = 0; c < 4; c++) {
            size_t idx = tensor_idx(probs, n, 0, 0, c);
            real_t y = 0.0f;
            if (c == targets[n]) {
                y = 1.0f;
            }
            real_t expected_g = (probs->data[idx] - y) / 2.0f;
            TEST_NEAR(d_in->data[idx], expected_g, 1e-6f, "softmax_backprop matches (prob - y) / N");
        }
    }

    // Step 3: Finite-difference gradient check on moderate logits against mean cross-entropy loss.
    real_t mod_logits[8] = {0.4f, -0.2f, 1.1f, 0.0f, -0.7f, 0.3f, 0.8f, -0.5f};
    for (int n = 0; n < 2; n++) {
        for (int c = 0; c < 4; c++) {
            logits->data[tensor_idx(logits, n, 0, 0, c)] = mod_logits[n * 4 + c];
        }
    }
    softmax_forward(sm, logits);
    softmax_backprop(sm, targets);

    real_t eps = 1e-3f;
    real_t max_err = 0.0f;
    for (int n = 0; n < 2; n++) {
        for (int c = 0; c < 4; c++) {
            size_t idx = tensor_idx(logits, n, 0, 0, c);
            real_t orig = logits->data[idx];

            logits->data[idx] = orig + eps;
            softmax_forward(sm, logits);
            softmax_backprop(sm, targets);
            real_t lp = sm->loss;

            logits->data[idx] = orig - eps;
            softmax_forward(sm, logits);
            softmax_backprop(sm, targets);
            real_t lm = sm->loss;

            logits->data[idx] = orig;

            // Recompute analytic gradient cleanly at orig
            softmax_forward(sm, logits);
            softmax_backprop(sm, targets);
            real_t num_g = (lp - lm) / (2.0f * eps);
            real_t err = fabsf(num_g - sm->d_in->data[idx]);
            if (err > max_err) {
                max_err = err;
            }
        }
    }
    TEST_NEAR(max_err, 0.0f, 5e-3f, "softmax + CE finite-difference check");

    free_tensor(logits);
    free_softmax(sm);
}

int main(void) {
    test_softmax_guards();
    test_softmax_stability_and_gradcheck();
    return TEST_SUMMARY("Unit: Softmax");
}
