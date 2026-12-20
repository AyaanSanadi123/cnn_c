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

size_t tensor_idx(const Tensor *t, int n, int h, int w, int c) {
    return ((((size_t)n * t->H + h) * t->W + w) * t->C) + c;
}

void free_tensor(Tensor* t){
    if(t == NULL) return;

    if(t -> data != NULL) free(t -> data);
    free(t);
}
