#ifndef NETWORK_H
#define NETWORK_H

#include "tensor/tensor.h"
#include "data/mnist.h"
#include "conv/conv.h"
#include "ReLU/relu.h"
#include "MaxPool2D/pool.h"
#include "dense/dense.h"
#include "softmax/softmax.h"

#define MAX_LAYERS 64

typedef enum {
    LAYER_CONV,
    LAYER_RELU,
    LAYER_MAXPOOL,
    LAYER_DENSE,
    LAYER_SOFTMAX
} LayerType;

// Tagged union wrapping any one of our concrete layer structs without void* casts.
typedef struct {
    LayerType type;
    union {
        Conv2D    *conv;
        ReLU      *relu;
        MaxPool2D *pool;
        Dense     *dense;
        Softmax   *softmax;
    } data;
} LayerNode;

typedef struct {
    LayerNode layers[MAX_LAYERS]; // ordered sequence: [0] -> [1] -> ... -> [num_layers - 1]
    int num_layers;

    // Auto-tracked tensor shape (batch_size, cur_h, cur_w, cur_c) as layers are added.
    int batch_size;
    int cur_h;
    int cur_w;
    int cur_c;

    // Pre-allocated reusable batch buffers (zero malloc/free inside train/test loops).
    Tensor *batch_images;
    int    *batch_labels;
} Network;

typedef struct {
    real_t loss;     // mean cross-entropy loss across evaluated samples
    real_t accuracy; // percentage in [0.0, 100.0]
    int    correct;  // number of correct predictions
    int    total;    // total number of samples evaluated
    int    diverged; // 1 if NaN/Inf/loss explosion occurred, 0 otherwise
} EvalMetrics;

// Lifecycle
Network *create_network(int batch_size, int in_h, int in_w, int in_c);
void free_network(Network *net);

// Layer builders (auto-infer input shape from the previous layer; return 1 on success, 0 on failure)
int net_add_conv(Network *net, int num_filters, int kernel_size, int stride, int pad);
int net_add_relu(Network *net);
int net_add_maxpool(Network *net, int pool_size, int stride, int pad);
int net_add_dense(Network *net, int out_features, InitType init);
int net_add_softmax(Network *net);

// Core passes
Tensor *network_forward(Network *net, const Tensor *in);
void network_backprop(Network *net, const int *targets, real_t lr);

// High-level training & evaluation over any slice ds->order[start_idx .. start_idx + sample_count - 1]
// network_train_epoch returns 1 on normal completion, 0 if NaN/Inf/divergence aborted early.
int network_train_epoch(Network *net, Dataset *ds, int start_idx, int sample_count,
                        real_t lr, int log_every_steps);
EvalMetrics network_evaluate(Network *net, const Dataset *ds,
                             int start_idx, int sample_count);

// Diagnostic helper: prints every layer's output shape and parameter count
void network_summary(const Network *net);

#endif
