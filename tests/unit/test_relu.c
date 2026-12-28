#include "tests/test_common.h"
#include "cnn/layers/relu/relu.h"

static void test_relu_guards(void) {
    TEST_CHECK(create_relu(0, 4, 4, 3) == NULL, "reject N == 0");
    TEST_CHECK(create_relu(2, 0, 4, 3) == NULL, "reject H == 0");
    TEST_CHECK(create_relu(2, 4, -1, 3) == NULL, "reject W < 0");
    TEST_CHECK(create_relu(2, 4, 4, 0) == NULL, "reject C == 0");
    free_relu(NULL);
    TEST_CHECK(1, "free_relu(NULL) is safe");
}

static void test_relu_forward_and_backward(void) {
    // Step 1: Prepare input containing negative, zero, and positive values.
    ReLU *relu = create_relu(1, 2, 2, 2);
    TEST_CHECK(relu != NULL, "create ReLU(1, 2, 2, 2)");

    Tensor *in = create_tensor(1, 2, 2, 2);
    Tensor *d_out = create_tensor(1, 2, 2, 2);

    real_t in_vals[8]   = {-3.5f, -0.001f, 0.0f, 0.5f, 2.25f, -1.0f, 4.0f, 0.0f};
    real_t dout_vals[8] = { 1.1f,  2.2f,   3.3f, 4.4f, 5.5f,   6.6f, 7.7f, 8.8f};
    real_t exp_out[8]   = { 0.0f,  0.0f,   0.0f, 0.5f, 2.25f,  0.0f, 4.0f, 0.0f};
    real_t exp_din[8]   = { 0.0f,  0.0f,   0.0f, 4.4f, 5.5f,   0.0f, 7.7f, 0.0f};

    int k = 0;
    for (int h = 0; h < 2; h++) {
        for (int w = 0; w < 2; w++) {
            for (int c = 0; c < 2; c++) {
                size_t idx = tensor_idx(in, 0, h, w, c);
                in->data[idx] = in_vals[k];
                d_out->data[idx] = dout_vals[k];
                k += 1;
            }
        }
    }

    // Step 2: Run forward and backward passes and verify exact elementwise outputs.
    Tensor *out = relu_forward(relu, in);
    Tensor *d_in = relu_backward(relu, d_out);

    k = 0;
    for (int h = 0; h < 2; h++) {
        for (int w = 0; w < 2; w++) {
            for (int c = 0; c < 2; c++) {
                size_t idx = tensor_idx(out, 0, h, w, c);
                TEST_NEAR(out->data[idx], exp_out[k], 1e-6f, "relu forward matches max(0, x)");
                TEST_NEAR(d_in->data[idx], exp_din[k], 1e-6f, "relu backward routes gradient iff x > 0");
                k += 1;
            }
        }
    }

    free_tensor(in);
    free_tensor(d_out);
    free_relu(relu);
}

int main(void) {
    test_relu_guards();
    test_relu_forward_and_backward();
    return TEST_SUMMARY("Unit: ReLU");
}
