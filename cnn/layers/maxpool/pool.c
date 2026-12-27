#include "pool.h"

#include <stdlib.h>
#include<float.h>

MaxPool2D* create_maxpool(int n,int h,int w,int c,int pool_size,int stride,int pad){
    // Step 1: Validate input dimensions and pooling hyperparameters before dividing.
    if (n <= 0 || h <= 0 || w <= 0 || c <= 0) {
        return NULL;
    }
    if (pool_size <= 0 || stride <= 0 || pad < 0) {
        return NULL;
    }
    if (h + 2 * pad < pool_size || w + 2 * pad < pool_size) {
        return NULL;
    }

    // Step 2: Compute output spatial dimensions and verify they are positive.
    int h_out = (h + 2 * pad - pool_size) / stride + 1;
    int w_out = (w + 2 * pad - pool_size) / stride + 1;
    if (h_out <= 0 || w_out <= 0) {
        return NULL;
    }

    // Step 3: Allocate the MaxPool2D struct and pre-allocate reusable buffers.
    MaxPool2D* pool = (MaxPool2D*)calloc(1, sizeof(MaxPool2D));
    if(pool == NULL) return NULL;

    pool -> pool_size = pool_size;
    pool -> stride = stride;
    pool -> pad = pad;

    pool -> d_in = create_tensor(n,h,w,c);
    pool -> out = create_tensor(n,h_out,w_out,c);

    size_t outsize = (size_t) n * h_out * w_out * c;
    pool -> max_id = calloc(outsize,sizeof(size_t));

    if(pool -> d_in == NULL || pool -> out == NULL || pool -> max_id == NULL){
        free_pool(pool);
        return NULL;
    }
    return pool;
}
void free_pool(MaxPool2D* pool){
    if (pool == NULL) return;

    if(pool ->d_in != NULL)free_tensor(pool -> d_in);
    if(pool -> out != NULL)free_tensor(pool->out);
    if(pool -> max_id != NULL)free(pool -> max_id);

    free(pool);
}


// helper function to find the max element in the window size and return its index, 
static size_t find_window_max(const MaxPool2D *pool, const Tensor *in,
                              int n, int oh, int ow, int c) {
    real_t max_val = -FLT_MAX;
    size_t best_idx = 0;

    for (int kh = 0; kh < pool->pool_size; kh++) {
        int ih = oh * pool->stride + kh - pool->pad;
        if (ih < 0 || ih >= in->H) continue;

        for (int kw = 0; kw < pool->pool_size; kw++) {
            int iw = ow * pool->stride + kw - pool->pad;
            if (iw < 0 || iw >= in->W) continue;
            // ih and iw are the row and column coordinates, of the input tensor, using those values we calcute the index of this in the flat data array 
            size_t in_idx = tensor_idx(in, n, ih, iw, c);
            if (in->data[in_idx] > max_val) {
                max_val = in->data[in_idx];
                best_idx = in_idx;
            }
        }
    }

    return best_idx;
}
                              

Tensor* maxpool_forward( MaxPool2D* pool,const Tensor* in){
    int N = pool->out->N;
    int H_out = pool->out->H;
    int W_out = pool->out->W;
    int C = pool->out->C;

     for (int n = 0; n < N; n++) {
        for (int oh = 0; oh < H_out; oh++) {
            for (int ow = 0; ow < W_out; ow++) {
                for (int c = 0; c < C; c++) { // 1 for grayscale, 3 for RGB
                    // best index in the pool 
                    size_t best_idx = find_window_max(pool, in, n, oh, ow, c);
                    size_t out_idx = tensor_idx(pool->out, n, oh, ow, c);
                    pool->out->data[out_idx] = in->data[best_idx];
                    pool->max_id[out_idx] = best_idx;
                }
            }
        }
    }

    return pool->out;
}
Tensor* maxpool_backprop(MaxPool2D* pool, const Tensor* d_out) {
   
    size_t in_total = (size_t)pool->d_in->N * pool->d_in->H * pool->d_in->W * pool->d_in->C;
    for (size_t i = 0; i < in_total; i++) {
        pool->d_in->data[i] = 0.0f;
    }

   
    size_t out_total = (size_t)d_out->N * d_out->H * d_out->W * d_out->C;
    for (size_t i = 0; i < out_total; i++) {
        size_t winner = pool->max_id[i];
        // Accumulate (+=) instead of overwriting (=) so overlapping windows
        // (e.g., AlexNet's 3x3 stride=2) sum gradients from every window a pixel won.
        pool->d_in->data[winner] += d_out->data[i];
    }

    return pool->d_in;
}



