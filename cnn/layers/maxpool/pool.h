#ifndef POOL_H
#define POOL_H
#include "cnn/tensor/tensor.h"
#include<stddef.h>
typedef struct {
    int pool_size;
    int stride;
    int pad;

    Tensor* out;
    Tensor* d_in;
    size_t *max_id;
} MaxPool2D;

MaxPool2D* create_maxpool(int n,int h,int w,int c,int pool_size,int stride,int pad);
void free_pool(MaxPool2D* pool);
Tensor* maxpool_forward( MaxPool2D* pool,const Tensor* in);
Tensor* maxpool_backprop( MaxPool2D* pool,const Tensor* d_out);
#endif