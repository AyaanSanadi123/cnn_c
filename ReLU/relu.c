#include "relu.h"
#include<stdlib.h>

ReLU *create_relu(int N, int H, int W, int C){
    ReLU* layer = (ReLU*)malloc(sizeof(ReLU));
    if(layer == NULL){
        return NULL;
    }

    layer -> out = create_tensor(N,H,W,C);
    layer -> d_in = create_tensor(N,H,W,C);
      if (layer->out == NULL || layer->d_in == NULL) {
        free_relu(layer);
        return NULL;
    }

    return layer;

}

Tensor* relu_forward(ReLU* layer,const Tensor* in){
    size_t total_size = (size_t) in -> N * in -> W * in -> H * in -> C;

    for(size_t i = 0; i< total_size; i++){
        if(in -> data[i] > 0){
            layer -> out -> data[i] = in -> data[i];
        }else {
            layer -> out -> data[i] = 0.0f;
        }
    }
    return layer -> out;
}

Tensor *relu_backward(ReLU *layer, const Tensor *d_out){
    size_t total_size = (size_t)d_out -> N * d_out -> H * d_out -> W * d_out -> C;
     for(size_t i = 0; i< total_size; i++){
        if(layer->out->data[i] > 0.0f){
            layer ->d_in -> data[i] = d_out -> data[i];
        }else{
              layer ->d_in -> data[i] = 0.0f;
        }
     }
     return layer -> d_in;
}

void free_relu(ReLU *layer) {
    if (layer == NULL) return;

    free_tensor(layer->out);
    free_tensor(layer->d_in);
    free(layer);
}