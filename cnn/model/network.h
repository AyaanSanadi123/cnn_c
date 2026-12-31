#ifndef NETWORK_H
#define NETWORK_H

#include "cnn/tensor/tensor.h"
#include "cnn/data_engine/dataset.h"
#include "cnn/optimizer/optimizer.h"
#include "cnn/layers/conv/conv.h"
#include "cnn/layers/relu/relu.h"
#include "cnn/layers/maxpool/pool.h"
#include "cnn/layers/dense/dense.h"
#include "cnn/layers/dropout/dropout.h"
#include "cnn/layers/softmax/softmax.h"

#define MAX_LAYERS 64

typedef enum {
    LAYER_CONV,
    LAYER_RELU,
    LAYER_MAXPOOL,
    LAYER_DENSE,
    LAYER_DROPOUT,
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
        Dropout   *dropout;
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
    Tensor *eval_probs_accum; // shape: (batch_size, 1, 1, num_classes) for multi-crop TTA

    // Fixed train/test augmentation policy lock: -1 = unset, 0 = locked OFF, 1 = locked ON.
    // Prevents accidentally training with augmentation ON and evaluating with it OFF (or vice versa).
    int aug_policy;

    // Sticky error flag: set to 1 if any net_add_* call fails (checked once after building).
    int build_failed;
} Network;

typedef struct {
    real_t loss;          // mean cross-entropy loss across evaluated samples
    real_t top1_accuracy; // Top-1 accuracy percentage in [0.0, 100.0]
    real_t top5_accuracy; // Top-5 accuracy percentage in [0.0, 100.0]
    int    top1_correct;  // number of Top-1 correct predictions
    int    top5_correct;  // number of Top-5 correct predictions
    int    total;         // total number of samples evaluated
    int    diverged;      // 1 if NaN/Inf/loss explosion occurred, 0 otherwise
} EvalMetrics;

// Lifecycle
Network *create_network(int batch_size, int in_h, int in_w, int in_c);
void free_network(Network *net);

// Layer builders (auto-infer input shape from the previous layer; set build_failed = 1 on error)
void net_add_conv(Network *net, int num_filters, int kernel_size, int stride, int pad);
void net_add_relu(Network *net);
void net_add_maxpool(Network *net, int pool_size, int stride, int pad);
void net_add_dense(Network *net, int out_features, InitType init);
void net_add_dropout(Network *net, real_t drop_prob);
void net_add_softmax(Network *net);

// Mode switch: toggles training (1) vs evaluation (0) on every Dropout layer.
// network_train_epoch and network_evaluate call this automatically.
void network_set_training(Network *net, int training);

// Optimizer binding: registers every Conv2D/Dense weight (decay=1) and bias (decay=0)
int network_bind_optimizer(Network *net, Optimizer *opt);

// Core passes
Tensor *network_forward(Network *net, const Tensor *in);
void network_backprop(Network *net, const int *targets);

// High-level training & evaluation over any slice ds->order[start_idx .. start_idx + sample_count - 1]
// network_train_epoch returns 1 on normal completion, 0 if NaN/Inf/divergence aborted early.
int network_train_epoch(Network *net, Optimizer *opt, Dataset *ds,
                        int start_idx, int sample_count, int log_every_steps);
EvalMetrics network_evaluate(Network *net, const Dataset *ds,
                             int start_idx, int sample_count);

// Diagnostic helper: prints every layer's output shape and parameter count
void network_summary(const Network *net);

#endif
