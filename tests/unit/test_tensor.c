#include "tests/test_common.h"
#include "cnn/tensor/tensor.h"

static void test_tensor_lifecycle(void) {
    // Step 1: Verify create_tensor rejects zero or negative dimensions.
    TEST_CHECK(create_tensor(0, 4, 4, 3) == NULL, "reject N == 0");
    TEST_CHECK(create_tensor(2, 0, 4, 3) == NULL, "reject H == 0");
    TEST_CHECK(create_tensor(2, 4, -1, 3) == NULL, "reject W < 0");
    TEST_CHECK(create_tensor(2, 4, 4, 0) == NULL, "reject C == 0");

    // Step 2: Verify valid tensor creation initializes dims and zero-fills data.
    Tensor *t = create_tensor(2, 3, 4, 5);
    TEST_CHECK(t != NULL, "allocate valid (2, 3, 4, 5) tensor");
    TEST_CHECK(t->N == 2 && t->H == 3 && t->W == 4 && t->C == 5, "stored NHWC dims match");

    int all_zero = 1;
    for (int n = 0; n < t->N; n++) {
        for (int h = 0; h < t->H; h++) {
            for (int w = 0; w < t->W; w++) {
                for (int c = 0; c < t->C; c++) {
                    size_t idx = tensor_idx(t, n, h, w, c);
                    if (t->data[idx] != 0.0f) {
                        all_zero = 0;
                    }
                }
            }
        }
    }
    TEST_CHECK(all_zero == 1, "new tensor is zero-initialized");

    free_tensor(t);
    free_tensor(NULL);
    TEST_CHECK(1, "free_tensor(NULL) is safe");
}

static void test_tensor_idx_nhwc_order(void) {
    // Step 1: Verify tensor_idx produces strictly monotonic contiguous NHWC indices
    // from 0 up to N*H*W*C - 1.
    Tensor *t = create_tensor(2, 3, 4, 5);
    TEST_CHECK(t != NULL, "allocate tensor for NHWC index check");

    size_t expected = 0;
    int monotonic = 1;
    for (int n = 0; n < t->N; n++) {
        for (int h = 0; h < t->H; h++) {
            for (int w = 0; w < t->W; w++) {
                for (int c = 0; c < t->C; c++) {
                    size_t got = tensor_idx(t, n, h, w, c);
                    if (got != expected) {
                        monotonic = 0;
                    }
                    t->data[got] = (real_t)expected;
                    expected += 1;
                }
            }
        }
    }
    TEST_CHECK(monotonic == 1, "tensor_idx matches strict contiguous NHWC order");
    TEST_CHECK(expected == 2 * 3 * 4 * 5, "total element count matches N*H*W*C");

    // Step 2: Spot-check specific coordinates: ((n * H + h) * W + w) * C + c.
    size_t spot = tensor_idx(t, 1, 2, 3, 4);
    TEST_CHECK(spot == 119, "last element index is 119");
    TEST_NEAR(t->data[spot], 119.0f, 1e-6f, "round-trip write/read at (1, 2, 3, 4)");

    free_tensor(t);
}

int main(void) {
    test_tensor_lifecycle();
    test_tensor_idx_nhwc_order();
    return TEST_SUMMARY("Unit: Tensor");
}
