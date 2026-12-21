
#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>

typedef float real_t;

typedef struct {
    real_t * data;
    int N; // batch size 
    int H; // height
    int W; // width
    int C; // channels -> for mnist is 1 for rgb is 3
} Tensor;

Tensor* create_tensor(int N,int H,int W,int C);
void free_tensor(Tensor* t);

static inline size_t tensor_idx(const Tensor *t, int n, int h, int w, int c) {
    return ((((size_t)n * t->H + h) * t->W + w) * t->C) + c;
}

#endif

// the tensor is the most fundamental (atomic) unit of the entire architecture 
// all the components we make, conv layer, max pool layer, dense, relu, softmax all will use this tensor as the fundamental unit 