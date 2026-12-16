#ifndef POOL_H
#define POOL_H
#include "tensor/tensor.h"
typedef struct {
    int pool_size;
    int stride;
    int pad;

    Tensor* out;
    Tensor* d_in;
    size_t *max_id;
} MaxPool2D;

MaxPool2D* create_maxpool(int n,int h,int w,int c);
#endif