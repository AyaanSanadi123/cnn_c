#ifndef RELU_H
#define RELU_H
#include "cnn/tensor/tensor.h"
typedef struct {
    Tensor* out; // the result of the forward pass
    Tensor* d_in; // the result of the backpass
} ReLU;

ReLU *create_relu(int N, int H, int W, int C);
void free_relu(ReLU* layer);
Tensor *relu_forward(ReLU *layer, const Tensor *in);
Tensor *relu_backward(ReLU *layer, const Tensor *d_out);

#endif