#include "tensor.h"
#include <stdlib.h>

Tensor *create_tensor(int N, int H, int W, int C) {
    // Step 1: Reject zero or negative dimensions before computing total element count.
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) {
        return NULL;
    }

    // Step 2: Allocate the Tensor metadata struct.
    Tensor *t = (Tensor *)malloc(sizeof(Tensor));
    if (t == NULL) {
        return NULL;
    }

    t->N = N;
    t->H = H;
    t->W = W;
    t->C = C;

    // Step 3: Allocate and zero-initialize the contiguous NHWC data buffer.
    size_t total = (size_t)N * (size_t)H * (size_t)W * (size_t)C;
    t->data = calloc(total, sizeof(real_t));
    if (t->data == NULL) {
        free(t);
        return NULL;
    }

    return t;
}

void free_tensor(Tensor *t) {
    if (t == NULL) {
        return;
    }

    if (t->data != NULL) {
        free(t->data);
    }
    free(t);
}
