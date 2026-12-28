#include <stdlib.h>
#include "tests/test_common.h"
#include "cnn/layers/maxpool/pool.h"

static void test_maxpool_guards(void) {
    TEST_CHECK(create_maxpool(0, 4, 4, 1, 2, 2, 0) == NULL, "reject N == 0");
    TEST_CHECK(create_maxpool(1, 4, 4, 1, 0, 2, 0) == NULL, "reject pool_size == 0");
    TEST_CHECK(create_maxpool(1, 4, 4, 1, 2, 0, 0) == NULL, "reject stride == 0");
    TEST_CHECK(create_maxpool(1, 4, 4, 1, 2, 2, -1) == NULL, "reject pad < 0");
    TEST_CHECK(create_maxpool(1, 2, 2, 1, 3, 2, 0) == NULL, "reject pool_size > H + 2*pad");
    free_pool(NULL);
    TEST_CHECK(1, "free_pool(NULL) is safe");
}

static void test_non_overlapping_2x2(void) {
    // Step 1: 1x4x4x1 input with 2x2 stride=2 non-overlapping MaxPool -> 1x2x2x1.
    MaxPool2D *pool = create_maxpool(1, 4, 4, 1, 2, 2, 0);
    TEST_CHECK(pool != NULL, "create 2x2 s=2 MaxPool");
    TEST_CHECK(pool->out->H == 2 && pool->out->W == 2, "output shape is 2x2");

    Tensor *in = create_tensor(1, 4, 4, 1);
    real_t grid[16] = {
         1,  5,  2,  3,
         4,  2,  9,  1,
        -3, -1,  0,  7,
        -2, -5,  8,  6
    };
    for (int h = 0; h < 4; h++) {
        for (int w = 0; w < 4; w++) {
            in->data[tensor_idx(in, 0, h, w, 0)] = grid[h * 4 + w];
        }
    }

    Tensor *out = maxpool_forward(pool, in);
    TEST_NEAR(out->data[tensor_idx(out, 0, 0, 0, 0)],  5.0f, 1e-6f, "quadrant (0,0) max");
    TEST_NEAR(out->data[tensor_idx(out, 0, 0, 1, 0)],  9.0f, 1e-6f, "quadrant (0,1) max");
    TEST_NEAR(out->data[tensor_idx(out, 0, 1, 0, 0)], -1.0f, 1e-6f, "quadrant (1,0) max (all negative)");
    TEST_NEAR(out->data[tensor_idx(out, 0, 1, 1, 0)],  8.0f, 1e-6f, "quadrant (1,1) max");

    Tensor *d_out = create_tensor(1, 2, 2, 1);
    d_out->data[tensor_idx(d_out, 0, 0, 0, 0)] = 1.5f;
    d_out->data[tensor_idx(d_out, 0, 0, 1, 0)] = 2.5f;
    d_out->data[tensor_idx(d_out, 0, 1, 0, 0)] = 3.5f;
    d_out->data[tensor_idx(d_out, 0, 1, 1, 0)] = 4.5f;

    Tensor *d_in = maxpool_backprop(pool, d_out);
    TEST_NEAR(d_in->data[tensor_idx(d_in, 0, 0, 1, 0)], 1.5f, 1e-6f, "winner (0,1) receives 1.5");
    TEST_NEAR(d_in->data[tensor_idx(d_in, 0, 1, 2, 0)], 2.5f, 1e-6f, "winner (1,2) receives 2.5");
    TEST_NEAR(d_in->data[tensor_idx(d_in, 0, 2, 1, 0)], 3.5f, 1e-6f, "winner (2,1) receives 3.5");
    TEST_NEAR(d_in->data[tensor_idx(d_in, 0, 3, 2, 0)], 4.5f, 1e-6f, "winner (3,2) receives 4.5");
    TEST_NEAR(d_in->data[tensor_idx(d_in, 0, 0, 0, 0)], 0.0f, 1e-6f, "non-winner receives 0.0");

    free_tensor(in);
    free_tensor(d_out);
    free_pool(pool);
}

static real_t pool_scalar_loss(MaxPool2D *pool, const Tensor *in, const Tensor *upstream) {
    Tensor *out = maxpool_forward(pool, in);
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

static void test_overlapping_3x3_s2_and_gradcheck(void) {
    // Step 1: AlexNet-style 3x3 stride=2 overlapping MaxPool on (1, 5, 5, 2) -> (1, 2, 2, 2).
    // Channel 0 has a unique global peak at center (2, 2), which wins ALL 4 overlapping windows!
    MaxPool2D *pool = create_maxpool(1, 5, 5, 2, 3, 2, 0);
    TEST_CHECK(pool != NULL, "create overlapping 3x3 s=2 MaxPool");
    TEST_CHECK(pool->out->H == 2 && pool->out->W == 2, "overlapping output shape is 2x2");

    Tensor *in = create_tensor(1, 5, 5, 2);
    for (int h = 0; h < 5; h++) {
        for (int w = 0; w < 5; w++) {
            in->data[tensor_idx(in, 0, h, w, 0)] = (real_t)(h * 5 + w) * 0.1f;
            in->data[tensor_idx(in, 0, h, w, 1)] = (real_t)((h * 7 + w * 13) % 23) * 0.2f;
        }
    }
    // Make center pixel (2, 2, c=0) strictly larger than every neighbor so it wins all 4 windows
    // while keeping its magnitude moderate for clean float32 finite differences.
    in->data[tensor_idx(in, 0, 2, 2, 0)] = 9.9f;

    Tensor *d_out = create_tensor(1, 2, 2, 2);
    d_out->data[tensor_idx(d_out, 0, 0, 0, 0)] = 0.2f;
    d_out->data[tensor_idx(d_out, 0, 0, 1, 0)] = 0.5f;
    d_out->data[tensor_idx(d_out, 0, 1, 0, 0)] = 0.7f;
    d_out->data[tensor_idx(d_out, 0, 1, 1, 0)] = 0.8f;

    d_out->data[tensor_idx(d_out, 0, 0, 0, 1)] = 0.3f;
    d_out->data[tensor_idx(d_out, 0, 0, 1, 1)] = 0.4f;
    d_out->data[tensor_idx(d_out, 0, 1, 0, 1)] = 0.6f;
    d_out->data[tensor_idx(d_out, 0, 1, 1, 1)] = 0.9f;

    maxpool_forward(pool, in);
    Tensor *d_in = maxpool_backprop(pool, d_out);

    // Step 2: Verify overlapping accumulation: 0.2 + 0.5 + 0.7 + 0.8 = 2.2 (NOT 0.8!).
    TEST_NEAR(d_in->data[tensor_idx(d_in, 0, 2, 2, 0)], 2.2f, 1e-6f,
              "center pixel winning all 4 overlapping windows sums all 4 gradients (+=)");

    // Step 3: Finite-difference gradient check across all 50 inputs.
    real_t eps = 1e-3f;
    real_t max_err = 0.0f;
    for (int h = 0; h < 5; h++) {
        for (int w = 0; w < 5; w++) {
            for (int c = 0; c < 2; c++) {
                size_t idx = tensor_idx(in, 0, h, w, c);
                real_t orig = in->data[idx];
                in->data[idx] = orig + eps;
                real_t lp = pool_scalar_loss(pool, in, d_out);
                in->data[idx] = orig - eps;
                real_t lm = pool_scalar_loss(pool, in, d_out);
                in->data[idx] = orig;

                real_t num_g = (lp - lm) / (2.0f * eps);
                real_t err = fabsf(num_g - d_in->data[idx]);
                if (err > max_err) {
                    max_err = err;
                }
            }
        }
    }
    TEST_NEAR(max_err, 0.0f, 5e-3f, "overlapping 3x3 s=2 MaxPool finite-difference check");

    free_tensor(in);
    free_tensor(d_out);
    free_pool(pool);
}

int main(void) {
    test_maxpool_guards();
    test_non_overlapping_2x2();
    test_overlapping_3x3_s2_and_gradcheck();
    return TEST_SUMMARY("Unit: MaxPool2D");
}
