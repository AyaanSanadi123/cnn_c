#include "pool.h"

#include <stdlib.h>

MaxPool2D* create_maxpool(int n,int h,int w,int c,int pool_size,int stride,int pad){
    MaxPool2D* pool = (MaxPool2D*)malloc(sizeof(MaxPool2D));
    if(pool == NULL) return NULL;

    pool -> pool_size = pool_size;
    pool -> stride = stride;
    pool -> pad = pad;

    pool -> d_in = create_tensor(n,h,w,c);
    pool -> out = create_tensor(n,h,w,c);

    if(pool -> d_in == NULL || pool -> out == NULL){
        free_pool(pool);
        return NULL;
    }
    return pool;
}
void free_pool(MaxPool2D* pool){
    if (pool == NULL) return;

    if(pool ->d_in != NULL)free_tensor(pool -> d_in);
    if(pool -> out != NULL)free_tensor(pool->out);

    free(pool);
}
Tensor* maxpool_forward( MaxPool2D* pool,const Tensor* in);
Tensor* maxpool_backprop( MaxPool2D* pool,const Tensor* d_out);



