#include "tensor.h"
#include<stdlib.h>
Tensor* create_tensor(int N,int H,int W,int C){
    Tensor* t = (Tensor*)malloc(sizeof(Tensor));
    t -> N = N;
    t -> H = H;
    t -> W = W;
    t -> C = C;

    t -> data = calloc((size_t)N*H*W*C ,sizeof(real_t));

    return t;
}

void free_tensor(Tensor* t){
    if(t == NULL) return;

    if(t -> data != NULL) free(t -> data);
    free(t);
}
