#include "network.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

// Loss threshold above which a training batch is treated as diverged (e.g. too-high LR).
#define DIVERGE_LOSS_LIMIT 20.0f

Network *create_network(int batch_size, int in_h, int in_w, int in_c) {
    // Step 1: Validate input dimensions.
    if (batch_size <= 0 || in_h <= 0 || in_w <= 0 || in_c <= 0) {
        return NULL;
    }

    // Step 2: Allocate the Network struct with calloc so all pointers start as NULL.
    Network *net = calloc(1, sizeof(Network));
    if (net == NULL) {
        return NULL;
    }

    // Step 3: Initialize the shape tracker to the raw input image shape.
    net->num_layers = 0;
    net->batch_size = batch_size;
    net->cur_h = in_h;
    net->cur_w = in_w;
    net->cur_c = in_c;

    // Step 4: Pre-allocate reusable batch buffers once so training and testing
    // perform zero heap allocations inside their loops.
    net->batch_images = create_tensor(batch_size, in_h, in_w, in_c);
    net->batch_labels = calloc((size_t)batch_size, sizeof(int));

    if (net->batch_images == NULL || net->batch_labels == NULL) {
        free_network(net);
        return NULL;
    }

    return net;
}

void free_network(Network *net) {
    // Step 1: Guard against freeing a NULL network pointer.
    if (net == NULL) {
        return;
    }

    // Step 2: Free every layer in the sequence according to its tagged LayerType.
    for (int i = 0; i < net->num_layers; i++) {
        LayerNode *node = &net->layers[i];
        switch (node->type) {
            case LAYER_CONV:
                free_conv(node->data.conv);
                break;
            case LAYER_RELU:
                free_relu(node->data.relu);
                break;
            case LAYER_MAXPOOL:
                free_pool(node->data.pool);
                break;
            case LAYER_DENSE:
                free_dense(node->data.dense);
                break;
            case LAYER_SOFTMAX:
                free_softmax(node->data.softmax);
                break;
        }
    }

    // Step 3: Free the reusable batch buffers and the Network struct itself.
    free_tensor(net->batch_images);
    free(net->batch_labels);
    free(net);
}

void net_add_conv(Network *net, int num_filters, int kernel_size, int stride, int pad) {
    // Step 1: Skip immediately if the network is NULL or an earlier layer already failed.
    if (net == NULL || net->build_failed == 1) {
        return;
    }
    if (net->num_layers >= MAX_LAYERS) {
        net->build_failed = 1;
        return;
    }

    // Step 2: Create the Conv2D layer using the current tracked (H, W, C) shape.
    Conv2D *conv = create_conv(net->batch_size, net->cur_h, net->cur_w, net->cur_c,
                               num_filters, kernel_size, stride, pad);
    if (conv == NULL) {
        net->build_failed = 1;
        return;
    }

    // Step 3: Append the layer node and update the shape tracker to conv->out's shape.
    LayerNode *node = &net->layers[net->num_layers];
    node->type = LAYER_CONV;
    node->data.conv = conv;
    net->num_layers += 1;

    net->cur_h = conv->out->H;
    net->cur_w = conv->out->W;
    net->cur_c = conv->out->C;
}

void net_add_relu(Network *net) {
    // Step 1: Skip immediately if the network is NULL or an earlier layer already failed.
    if (net == NULL || net->build_failed == 1) {
        return;
    }
    if (net->num_layers >= MAX_LAYERS) {
        net->build_failed = 1;
        return;
    }

    // Step 2: Create the ReLU layer with the exact current shape (ReLU preserves shape).
    ReLU *relu = create_relu(net->batch_size, net->cur_h, net->cur_w, net->cur_c);
    if (relu == NULL) {
        net->build_failed = 1;
        return;
    }

    // Step 3: Append the layer node.
    LayerNode *node = &net->layers[net->num_layers];
    node->type = LAYER_RELU;
    node->data.relu = relu;
    net->num_layers += 1;
}

void net_add_maxpool(Network *net, int pool_size, int stride, int pad) {
    // Step 1: Skip immediately if the network is NULL or an earlier layer already failed.
    if (net == NULL || net->build_failed == 1) {
        return;
    }
    if (net->num_layers >= MAX_LAYERS) {
        net->build_failed = 1;
        return;
    }

    // Step 2: Create the MaxPool2D layer using the current tracked (H, W, C) shape.
    MaxPool2D *pool = create_maxpool(net->batch_size, net->cur_h, net->cur_w, net->cur_c,
                                     pool_size, stride, pad);
    if (pool == NULL) {
        net->build_failed = 1;
        return;
    }

    // Step 3: Append the layer node and update the shape tracker to pool->out's shape.
    LayerNode *node = &net->layers[net->num_layers];
    node->type = LAYER_MAXPOOL;
    node->data.pool = pool;
    net->num_layers += 1;

    net->cur_h = pool->out->H;
    net->cur_w = pool->out->W;
    net->cur_c = pool->out->C;
}

void net_add_dense(Network *net, int out_features, InitType init) {
    // Step 1: Skip immediately if the network is NULL or an earlier layer already failed.
    if (net == NULL || net->build_failed == 1) {
        return;
    }
    if (net->num_layers >= MAX_LAYERS) {
        net->build_failed = 1;
        return;
    }

    // Step 2: Create the Dense layer (automatically flattens cur_h * cur_w * cur_c).
    Dense *dense = create_dense(net->batch_size, net->cur_h, net->cur_w, net->cur_c,
                                out_features, init);
    if (dense == NULL) {
        net->build_failed = 1;
        return;
    }

    // Step 3: Append the layer node and update shape tracker to (1, 1, out_features).
    LayerNode *node = &net->layers[net->num_layers];
    node->type = LAYER_DENSE;
    node->data.dense = dense;
    net->num_layers += 1;

    net->cur_h = dense->out->H;
    net->cur_w = dense->out->W;
    net->cur_c = dense->out->C;
}

void net_add_softmax(Network *net) {
    // Step 1: Skip immediately if the network is NULL or an earlier layer already failed.
    if (net == NULL || net->build_failed == 1) {
        return;
    }
    if (net->num_layers >= MAX_LAYERS) {
        net->build_failed = 1;
        return;
    }

    // Step 2: Create Softmax matching the current class/channel count (cur_c).
    Softmax *sm = create_softmax(net->batch_size, net->cur_c);
    if (sm == NULL) {
        net->build_failed = 1;
        return;
    }

    // Step 3: Append the layer node (Softmax preserves shape (N, 1, 1, num_classes)).
    LayerNode *node = &net->layers[net->num_layers];
    node->type = LAYER_SOFTMAX;
    node->data.softmax = sm;
    net->num_layers += 1;
}

Tensor *network_forward(Network *net, const Tensor *in) {
    // Step 1: Pass the tensor sequentially through every layer [0 .. num_layers - 1].
    const Tensor *current = in;
    Tensor *out = NULL;

    for (int i = 0; i < net->num_layers; i++) {
        LayerNode *node = &net->layers[i];
        switch (node->type) {
            case LAYER_CONV:
                out = conv_forward(node->data.conv, current);
                break;
            case LAYER_RELU:
                out = relu_forward(node->data.relu, current);
                break;
            case LAYER_MAXPOOL:
                out = maxpool_forward(node->data.pool, current);
                break;
            case LAYER_DENSE:
                out = dense_forward(node->data.dense, current);
                break;
            case LAYER_SOFTMAX:
                out = softmax_forward(node->data.softmax, current);
                break;
        }
        current = out;
    }

    // Step 2: Return the final layer's output tensor (predicted probabilities).
    return out;
}

void network_backprop(Network *net, const int *targets, real_t lr) {
    // Step 1: Walk backward in exact reverse order [num_layers - 1 .. 0].
    // Softmax initiates the gradient from the true class labels (targets).
    Tensor *grad = NULL;

    for (int i = net->num_layers - 1; i >= 0; i--) {
        LayerNode *node = &net->layers[i];
        switch (node->type) {
            case LAYER_SOFTMAX:
                grad = softmax_backprop(node->data.softmax, targets);
                break;
            case LAYER_DENSE:
                grad = dense_backprop(node->data.dense, grad, lr);
                break;
            case LAYER_MAXPOOL:
                grad = maxpool_backprop(node->data.pool, grad);
                break;
            case LAYER_RELU:
                grad = relu_backward(node->data.relu, grad);
                break;
            case LAYER_CONV:
                grad = conv_backprop(node->data.conv, grad, lr);
                break;
        }
    }
}

// File-local helper: computes mean cross-entropy loss and correct prediction count
// for one batch of Softmax output probabilities against batch_labels.
static void score_batch(const Tensor *probs, const int *batch_labels,
                        real_t *out_mean_loss, int *out_correct) {
    int N = probs->N;
    int num_classes = probs->C;
    real_t total_loss = 0.0f;
    int correct_count = 0;

    for (int n = 0; n < N; n++) {
        int true_label = batch_labels[n];

        // Step 1: Cross-entropy loss for sample n: -log(prob of true class).
        size_t true_idx = tensor_idx(probs, n, 0, 0, true_label);
        real_t prob_true = probs->data[true_idx];
        total_loss += -logf(prob_true + 1e-7f);

        // Step 2: Argmax over all class probabilities to find the predicted digit.
        int pred_label = 0;
        size_t first_idx = tensor_idx(probs, n, 0, 0, 0);
        real_t max_prob = probs->data[first_idx];

        for (int c = 1; c < num_classes; c++) {
            size_t c_idx = tensor_idx(probs, n, 0, 0, c);
            real_t prob_c = probs->data[c_idx];
            if (prob_c > max_prob) {
                max_prob = prob_c;
                pred_label = c;
            }
        }

        if (pred_label == true_label) {
            correct_count += 1;
        }
    }

    *out_mean_loss = total_loss / (real_t)N;
    *out_correct = correct_count;
}

int network_train_epoch(Network *net, Dataset *ds, int start_idx, int sample_count,
                        real_t lr, int log_every_steps) {
    // Step 1: Shuffle ONLY the training slice [start_idx .. start_idx + sample_count - 1]
    // so any validation split elsewhere in ds->order[] stays completely untouched.
    shuffle_range(ds, start_idx, sample_count);

    int batch_size = net->batch_size;
    int num_batches = sample_count / batch_size;

    real_t window_loss = 0.0f;
    int window_correct = 0;

    // Step 2: Iterate batch by batch through the training slice.
    for (int step = 0; step < num_batches; step++) {
        int batch_start = start_idx + step * batch_size;
        get_batch(ds, batch_start, batch_size, net->batch_images, net->batch_labels);

        // Forward pass + batch scoring
        Tensor *probs = network_forward(net, net->batch_images);
        real_t batch_loss = 0.0f;
        int batch_correct = 0;
        score_batch(probs, net->batch_labels, &batch_loss, &batch_correct);

        // Step 3: Divergence guard — abort immediately on NaN, Inf, or exploding loss.
        if (isnan(batch_loss) || isinf(batch_loss) || batch_loss > DIVERGE_LOSS_LIMIT) {
            return 0;
        }

        // Backward pass + SGD weight update
        network_backprop(net, net->batch_labels, lr);

        window_loss += batch_loss;
        window_correct += batch_correct;

        // Step 4: Optionally print rolling metrics every log_every_steps batches.
        if (log_every_steps > 0 && (step + 1) % log_every_steps == 0) {
            real_t avg_loss = window_loss / (real_t)log_every_steps;
            real_t acc = ((real_t)window_correct / (real_t)(log_every_steps * batch_size)) * 100.0f;
            printf("[Step %4d / %d] Past %d batches: Average Loss %.4f | Accuracy: %.2f%%\n",
                   step + 1, num_batches, log_every_steps, avg_loss, acc);
            fflush(stdout);

            window_loss = 0.0f;
            window_correct = 0;
        }
    }

    return 1;
}

EvalMetrics network_evaluate(Network *net, const Dataset *ds,
                             int start_idx, int sample_count) {
    // Step 1: Compute how many full batches fit in the requested slice.
    int batch_size = net->batch_size;
    int num_batches = sample_count / batch_size;
    int total_evaluated = num_batches * batch_size;

    real_t total_loss = 0.0f;
    int total_correct = 0;
    int diverged = 0;

    // Step 2: Run forward-only evaluation (no backprop, no weight updates).
    for (int step = 0; step < num_batches; step++) {
        int batch_start = start_idx + step * batch_size;
        get_batch(ds, batch_start, batch_size, net->batch_images, net->batch_labels);

        Tensor *probs = network_forward(net, net->batch_images);
        real_t batch_loss = 0.0f;
        int batch_correct = 0;
        score_batch(probs, net->batch_labels, &batch_loss, &batch_correct);

        if (isnan(batch_loss) || isinf(batch_loss)) {
            diverged = 1;
            break;
        }

        total_loss += batch_loss;
        total_correct += batch_correct;
    }

    // Step 3: Package mean loss and accuracy into EvalMetrics.
    EvalMetrics res;
    res.correct = total_correct;
    res.total = total_evaluated;
    res.diverged = diverged;

    if (diverged == 1 || num_batches == 0) {
        res.loss = 999.0f;
        res.accuracy = 0.0f;
    } else {
        res.loss = total_loss / (real_t)num_batches;
        res.accuracy = ((real_t)total_correct / (real_t)total_evaluated) * 100.0f;
    }

    return res;
}

void network_summary(const Network *net) {
    if (net == NULL) {
        return;
    }

    printf("\n--- Network Summary (Batch = %d) ---\n", net->batch_size);
    size_t total_params = 0;

    for (int i = 0; i < net->num_layers; i++) {
        const LayerNode *node = &net->layers[i];
        size_t params = 0;

        switch (node->type) {
            case LAYER_CONV: {
                const Conv2D *c = node->data.conv;
                params = (size_t)c->kernels->N * c->kernels->H * c->kernels->W * c->kernels->C
                       + (size_t)c->biases->C;
                printf("  [%2d] Conv2D    (%dx%d, s=%d, p=%d) -> (%d, %d, %d, %d) | params: %zu\n",
                       i, c->kernel_size, c->kernel_size, c->stride, c->pad,
                       c->out->N, c->out->H, c->out->W, c->out->C, params);
                break;
            }
            case LAYER_RELU: {
                const ReLU *r = node->data.relu;
                printf("  [%2d] ReLU                       -> (%d, %d, %d, %d) | params: 0\n",
                       i, r->out->N, r->out->H, r->out->W, r->out->C);
                break;
            }
            case LAYER_MAXPOOL: {
                const MaxPool2D *p = node->data.pool;
                printf("  [%2d] MaxPool2D (%dx%d, s=%d, p=%d) -> (%d, %d, %d, %d) | params: 0\n",
                       i, p->pool_size, p->pool_size, p->stride, p->pad,
                       p->out->N, p->out->H, p->out->W, p->out->C);
                break;
            }
            case LAYER_DENSE: {
                const Dense *d = node->data.dense;
                params = (size_t)d->in_features * (size_t)d->out_features
                       + (size_t)d->out_features;
                printf("  [%2d] Dense     (%d -> %d)       -> (%d, %d, %d, %d) | params: %zu\n",
                       i, d->in_features, d->out_features,
                       d->out->N, d->out->H, d->out->W, d->out->C, params);
                break;
            }
            case LAYER_SOFTMAX: {
                const Softmax *s = node->data.softmax;
                printf("  [%2d] Softmax   (%d classes)     -> (%d, %d, %d, %d) | params: 0\n",
                       i, s->out->C,
                       s->out->N, s->out->H, s->out->W, s->out->C);
                break;
            }
        }
        total_params += params;
    }

    printf("Total learnable parameters: %zu\n\n", total_params);
}

#define CNN_MAGIC   "CNNC"
#define CNN_VERSION 1

static int write_tensor_data(FILE *fp, const Tensor *t) {
    size_t count = (size_t)t->N * (size_t)t->H * (size_t)t->W * (size_t)t->C;
    if (fwrite(t->data, sizeof(real_t), count, fp) != count) {
        return 0;
    }
    return 1;
}

static int read_tensor_data(FILE *fp, Tensor *t) {
    size_t count = (size_t)t->N * (size_t)t->H * (size_t)t->W * (size_t)t->C;
    if (fread(t->data, sizeof(real_t), count, fp) != count) {
        return 0;
    }
    return 1;
}

int network_save(const Network *net, const char *path) {
    // Step 1: Validate inputs and open the output file in binary write mode.
    if (net == NULL || path == NULL || net->build_failed == 1) {
        return 0;
    }
    FILE *fp = fopen(path, "wb");
    if (fp == NULL) {
        return 0;
    }

    // Step 2: Write file header (magic, version, real_t size, input shape, layer count).
    uint32_t version   = CNN_VERSION;
    uint32_t real_size = (uint32_t)sizeof(real_t);
    int32_t in_h       = net->batch_images->H;
    int32_t in_w       = net->batch_images->W;
    int32_t in_c       = net->batch_images->C;
    int32_t num_layers = net->num_layers;

    if (fwrite(CNN_MAGIC, 1, 4, fp) != 4 ||
        fwrite(&version, sizeof(uint32_t), 1, fp) != 1 ||
        fwrite(&real_size, sizeof(uint32_t), 1, fp) != 1 ||
        fwrite(&in_h, sizeof(int32_t), 1, fp) != 1 ||
        fwrite(&in_w, sizeof(int32_t), 1, fp) != 1 ||
        fwrite(&in_c, sizeof(int32_t), 1, fp) != 1 ||
        fwrite(&num_layers, sizeof(int32_t), 1, fp) != 1) {
        fclose(fp);
        return 0;
    }

    // Step 3: Serialize each layer's type, hyperparameters, and learnable weights.
    for (int i = 0; i < net->num_layers; i++) {
        const LayerNode *node = &net->layers[i];
        int32_t type = (int32_t)node->type;
        if (fwrite(&type, sizeof(int32_t), 1, fp) != 1) {
            fclose(fp);
            return 0;
        }

        if (node->type == LAYER_CONV) {
            Conv2D *c = node->data.conv;
            int32_t params[4] = { c->num_filters, c->kernel_size, c->stride, c->pad };
            if (fwrite(params, sizeof(int32_t), 4, fp) != 4 ||
                write_tensor_data(fp, c->kernels) == 0 ||
                write_tensor_data(fp, c->biases) == 0) {
                fclose(fp);
                return 0;
            }
        } else if (node->type == LAYER_MAXPOOL) {
            MaxPool2D *p = node->data.pool;
            int32_t params[3] = { p->pool_size, p->stride, p->pad };
            if (fwrite(params, sizeof(int32_t), 3, fp) != 3) {
                fclose(fp);
                return 0;
            }
        } else if (node->type == LAYER_DENSE) {
            Dense *d = node->data.dense;
            int32_t out_features = d->out_features;
            if (fwrite(&out_features, sizeof(int32_t), 1, fp) != 1 ||
                write_tensor_data(fp, d->weights) == 0 ||
                write_tensor_data(fp, d->biases) == 0) {
                fclose(fp);
                return 0;
            }
        }
    }

    // Step 4: Close the file and report success.
    fclose(fp);
    return 1;
}

Network *network_load(const char *path, int batch_size) {
    // Step 1: Validate arguments and open the checkpoint file.
    if (path == NULL || batch_size <= 0) {
        return NULL;
    }
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        return NULL;
    }

    // Step 2: Read and validate the file header.
    char magic[4];
    uint32_t version = 0;
    uint32_t real_size = 0;
    int32_t in_h = 0, in_w = 0, in_c = 0, num_layers = 0;

    if (fread(magic, 1, 4, fp) != 4 ||
        fread(&version, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&real_size, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&in_h, sizeof(int32_t), 1, fp) != 1 ||
        fread(&in_w, sizeof(int32_t), 1, fp) != 1 ||
        fread(&in_c, sizeof(int32_t), 1, fp) != 1 ||
        fread(&num_layers, sizeof(int32_t), 1, fp) != 1) {
        fclose(fp);
        return NULL;
    }

    if (memcmp(magic, CNN_MAGIC, 4) != 0 ||
        version != CNN_VERSION ||
        real_size != sizeof(real_t) ||
        num_layers <= 0 || num_layers > MAX_LAYERS) {
        fclose(fp);
        return NULL;
    }

    // Step 3: Allocate the Network with the caller's batch_size and saved input shape.
    Network *net = create_network(batch_size, in_h, in_w, in_c);
    if (net == NULL) {
        fclose(fp);
        return NULL;
    }

    // Step 4: Reconstruct each layer and load its saved weights/biases.
    for (int i = 0; i < num_layers; i++) {
        int32_t type = 0;
        if (fread(&type, sizeof(int32_t), 1, fp) != 1) {
            free_network(net);
            fclose(fp);
            return NULL;
        }

        if (type == LAYER_CONV) {
            int32_t params[4];
            if (fread(params, sizeof(int32_t), 4, fp) != 4) {
                free_network(net);
                fclose(fp);
                return NULL;
            }
            net_add_conv(net, params[0], params[1], params[2], params[3]);
            if (net->build_failed == 1) {
                free_network(net);
                fclose(fp);
                return NULL;
            }
            Conv2D *c = net->layers[net->num_layers - 1].data.conv;
            if (read_tensor_data(fp, c->kernels) == 0 ||
                read_tensor_data(fp, c->biases) == 0) {
                free_network(net);
                fclose(fp);
                return NULL;
            }
        } else if (type == LAYER_MAXPOOL) {
            int32_t params[3];
            if (fread(params, sizeof(int32_t), 3, fp) != 3) {
                free_network(net);
                fclose(fp);
                return NULL;
            }
            net_add_maxpool(net, params[0], params[1], params[2]);
        } else if (type == LAYER_DENSE) {
            int32_t out_features = 0;
            if (fread(&out_features, sizeof(int32_t), 1, fp) != 1) {
                free_network(net);
                fclose(fp);
                return NULL;
            }
            net_add_dense(net, out_features, INIT_XAVIER);
            if (net->build_failed == 1) {
                free_network(net);
                fclose(fp);
                return NULL;
            }
            Dense *d = net->layers[net->num_layers - 1].data.dense;
            if (read_tensor_data(fp, d->weights) == 0 ||
                read_tensor_data(fp, d->biases) == 0) {
                free_network(net);
                fclose(fp);
                return NULL;
            }
        } else if (type == LAYER_RELU) {
            net_add_relu(net);
        } else if (type == LAYER_SOFTMAX) {
            net_add_softmax(net);
        } else {
            free_network(net);
            fclose(fp);
            return NULL;
        }

        if (net->build_failed == 1) {
            free_network(net);
            fclose(fp);
            return NULL;
        }
    }

    // Step 5: Close the file and return the ready-to-use Network.
    fclose(fp);
    return net;
}

int network_predict_one(Network *net, const real_t *pixels, real_t *out_probs) {
    // Step 1: Validate inputs (expects a network loaded with batch_size = 1).
    if (net == NULL || pixels == NULL || net->batch_size != 1) {
        return -1;
    }

    // Step 2: Copy the input pixels into net->batch_images.
    int H = net->batch_images->H;
    int W = net->batch_images->W;
    int C = net->batch_images->C;
    size_t src = 0;
    for (int h = 0; h < H; h++) {
        for (int w = 0; w < W; w++) {
            for (int c = 0; c < C; c++) {
                size_t dst = tensor_idx(net->batch_images, 0, h, w, c);
                net->batch_images->data[dst] = pixels[src];
                src += 1;
            }
        }
    }

    // Step 3: Run forward pass to get Softmax probabilities of shape (1, 1, 1, num_classes).
    Tensor *probs = network_forward(net, net->batch_images);
    if (probs == NULL) {
        return -1;
    }

    // Step 4: Find argmax and optionally copy all class probabilities out.
    int pred = 0;
    real_t max_prob = probs->data[tensor_idx(probs, 0, 0, 0, 0)];
    if (out_probs != NULL) {
        out_probs[0] = max_prob;
    }

    for (int c = 1; c < probs->C; c++) {
        real_t p = probs->data[tensor_idx(probs, 0, 0, 0, c)];
        if (out_probs != NULL) {
            out_probs[c] = p;
        }
        if (p > max_prob) {
            max_prob = p;
            pred = c;
        }
    }

    return pred;
}
