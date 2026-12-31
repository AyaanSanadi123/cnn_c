#include "network.h"
#include <stdio.h>
#include <stdlib.h>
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
    net->aug_policy = -1;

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
            case LAYER_DROPOUT:
                free_dropout(node->data.dropout);
                break;
            case LAYER_SOFTMAX:
                free_softmax(node->data.softmax);
                break;
        }
    }

    // Step 3: Free the reusable batch buffers and the Network struct itself.
    free_tensor(net->batch_images);
    free(net->batch_labels);
    free_tensor(net->eval_probs_accum);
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

void net_add_dropout(Network *net, real_t drop_prob) {
    // Step 1: Skip immediately if the network is NULL or an earlier layer already failed.
    if (net == NULL || net->build_failed == 1) {
        return;
    }
    if (net->num_layers >= MAX_LAYERS) {
        net->build_failed = 1;
        return;
    }

    // Step 2: Create the Dropout layer matching the current shape (Dropout preserves shape).
    Dropout *drop = create_dropout(net->batch_size, net->cur_h, net->cur_w, net->cur_c, drop_prob);
    if (drop == NULL) {
        net->build_failed = 1;
        return;
    }

    // Step 3: Append the layer node.
    LayerNode *node = &net->layers[net->num_layers];
    node->type = LAYER_DROPOUT;
    node->data.dropout = drop;
    net->num_layers += 1;
}

void network_set_training(Network *net, int training) {
    // Step 1: Guard against a NULL network pointer.
    if (net == NULL) {
        return;
    }

    // Step 2: Normalize the flag to strictly 1 (train) or 0 (eval).
    int mode;
    if (training != 0) {
        mode = 1;
    } else {
        mode = 0;
    }

    // Step 3: Propagate the mode to every Dropout layer in the network.
    for (int i = 0; i < net->num_layers; i++) {
        LayerNode *node = &net->layers[i];
        if (node->type == LAYER_DROPOUT) {
            node->data.dropout->training = mode;
        }
    }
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

    // Step 2: Create Softmax matching the current class/channel count (cur_c),
    // plus the pre-allocated probability accumulator for multi-crop TTA evaluation.
    Softmax *sm = create_softmax(net->batch_size, net->cur_c);
    if (sm == NULL) {
        net->build_failed = 1;
        return;
    }

    Tensor *accum = create_tensor(net->batch_size, 1, 1, net->cur_c);
    if (accum == NULL) {
        free_softmax(sm);
        net->build_failed = 1;
        return;
    }
    free_tensor(net->eval_probs_accum);
    net->eval_probs_accum = accum;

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
            case LAYER_DROPOUT:
                out = dropout_forward(node->data.dropout, current);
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

int network_bind_optimizer(Network *net, Optimizer *opt) {
    // Step 1: Validate that both handles are valid and the network finished building cleanly.
    if (net == NULL || opt == NULL || net->build_failed == 1 || net->num_layers <= 0) {
        return 0;
    }

    // Step 2: Count how many learnable tensors this network needs so we fail cleanly
    // before mutating opt if capacity would be exceeded.
    int needed_slots = 0;
    for (int i = 0; i < net->num_layers; i++) {
        LayerType type = net->layers[i].type;
        if (type == LAYER_CONV || type == LAYER_DENSE) {
            needed_slots += 2;
        }
    }
    if (needed_slots == 0 || opt->num_params + needed_slots > MAX_OPT_PARAMS) {
        return 0;
    }

    // Step 3: Walk every layer and register learnable tensors with the optimizer.
    // Weight decay is enabled (1) for kernels/weights and disabled (0) for biases.
    for (int i = 0; i < net->num_layers; i++) {
        LayerNode *node = &net->layers[i];
        switch (node->type) {
            case LAYER_CONV: {
                Conv2D *conv = node->data.conv;
                if (optimizer_add_param(opt, conv->kernels, conv->d_kernels, 1) == 0) {
                    return 0;
                }
                if (optimizer_add_param(opt, conv->biases, conv->d_biases, 0) == 0) {
                    return 0;
                }
                break;
            }
            case LAYER_DENSE: {
                Dense *dense = node->data.dense;
                if (optimizer_add_param(opt, dense->weights, dense->d_weights, 1) == 0) {
                    return 0;
                }
                if (optimizer_add_param(opt, dense->biases, dense->d_biases, 0) == 0) {
                    return 0;
                }
                break;
            }
            case LAYER_RELU:
            case LAYER_MAXPOOL:
            case LAYER_DROPOUT:
            case LAYER_SOFTMAX:
                // Non-learnable layers have no parameters to register.
                break;
        }
    }

    return 1;
}

void network_backprop(Network *net, const int *targets) {
    // Step 1: Walk backward in exact reverse order [num_layers - 1 .. 0].
    // Softmax initiates the gradient from the true class labels (targets).
    // Layers only compute and store gradients; weights remain untouched until optimizer_step().
    Tensor *grad = NULL;

    for (int i = net->num_layers - 1; i >= 0; i--) {
        LayerNode *node = &net->layers[i];
        switch (node->type) {
            case LAYER_SOFTMAX:
                grad = softmax_backprop(node->data.softmax, targets);
                break;
            case LAYER_DROPOUT:
                grad = dropout_backprop(node->data.dropout, grad);
                break;
            case LAYER_DENSE:
                grad = dense_backprop(node->data.dense, grad);
                break;
            case LAYER_MAXPOOL:
                grad = maxpool_backprop(node->data.pool, grad);
                break;
            case LAYER_RELU:
                grad = relu_backward(node->data.relu, grad);
                break;
            case LAYER_CONV:
                grad = conv_backprop(node->data.conv, grad);
                break;
        }
    }
}

// File-local helper: computes mean cross-entropy loss, Top-1 hit count, and Top-5 hit count
// for one batch of Softmax output probabilities against batch_labels.
static void score_batch(const Tensor *probs, const int *batch_labels,
                        real_t *out_mean_loss,
                        int *out_top1_correct,
                        int *out_top5_correct) {
    int N = probs->N;
    int num_classes = probs->C;
    real_t total_loss = 0.0f;
    int top1_count = 0;
    int top5_count = 0;

    for (int n = 0; n < N; n++) {
        int true_label = batch_labels[n];

        // Step 1: Cross-entropy loss for sample n: -log(prob of true class).
        size_t true_idx = tensor_idx(probs, n, 0, 0, true_label);
        real_t prob_true = probs->data[true_idx];
        total_loss += -logf(prob_true + 1e-7f);

        // Step 2: Count how many classes rank ahead of true_label (0-indexed rank).
        // Skip ranking if prob_true is NaN/Inf so diverged outputs cannot score hits.
        if (isfinite(prob_true)) {
            int rank = 0;
            for (int c = 0; c < num_classes; c++) {
                size_t c_idx = tensor_idx(probs, n, 0, 0, c);
                real_t prob_c = probs->data[c_idx];

                if (prob_c > prob_true) {
                    rank += 1;
                } else if (prob_c == prob_true && c < true_label) {
                    // Deterministic tie-breaker: lower class index ranks ahead (matches argmax).
                    rank += 1;
                }
            }

            if (rank == 0) {
                top1_count += 1;
            }
            if (rank < 5) {
                top5_count += 1;
            }
        }
    }

    // Step 3: Write batch mean loss and Top-1 / Top-5 hit counts.
    *out_mean_loss = total_loss / (real_t)N;
    *out_top1_correct = top1_count;
    if (out_top5_correct != NULL) {
        *out_top5_correct = top5_count;
    }
}

// File-local entry gate: validates once per epoch/evaluation that the Dataset's
// shape, class range, and requested slice match what this Network was built for.
// Returns 1 if valid, 0 if incompatible.
static int network_validate_dataset(const Network *net, const Dataset *ds,
                                    int start_idx, int sample_count) {
    // Step 1: Verify both handles are valid and the network finished building cleanly.
    if (net == NULL || net->build_failed == 1 || net->num_layers <= 0) {
        fprintf(stderr, "Network error: cannot run on a NULL, empty, or failed Network.\n");
        return 0;
    }
    if (ds == NULL) {
        fprintf(stderr, "Network error: Dataset pointer is NULL.\n");
        return 0;
    }

    // Step 2: Verify the final layer is Softmax so probabilities and class count exist.
    const LayerNode *last = &net->layers[net->num_layers - 1];
    if (last->type != LAYER_SOFTMAX) {
        fprintf(stderr, "Network error: final layer must be Softmax for training/evaluation.\n");
        return 0;
    }
    int net_classes = last->data.softmax->out->C;

    // Step 3: Verify Dataset image dimensions (H, W, C) match the Network's input shape.
    int ds_h = dataset_height(ds);
    int ds_w = dataset_width(ds);
    int ds_c = dataset_channels(ds);

    if (ds_h != net->batch_images->H ||
        ds_w != net->batch_images->W ||
        ds_c != net->batch_images->C) {
        fprintf(stderr,
                "Network error: Dataset image shape (%d, %d, %d) does not match Network input (%d, %d, %d).\n",
                ds_h, ds_w, ds_c,
                net->batch_images->H, net->batch_images->W, net->batch_images->C);
        return 0;
    }

    // Step 4: Verify all dataset class labels fit within the Network's output classes.
    int ds_classes = dataset_num_classes(ds);
    if (ds_classes <= 0 || ds_classes > net_classes) {
        fprintf(stderr,
                "Network error: Dataset requires %d classes, but Network outputs %d classes.\n",
                ds_classes, net_classes);
        return 0;
    }

    // Step 5: Verify the requested sample slice lies within [0, dataset_count(ds)].
    int total_samples = dataset_count(ds);
    if (start_idx < 0 || sample_count <= 0 || start_idx + sample_count > total_samples) {
        fprintf(stderr,
                "Network error: Invalid dataset slice [%d .. %d) for dataset of size %d.\n",
                start_idx, start_idx + sample_count, total_samples);
        return 0;
    }

    // Step 6: Enforce the fixed train/test augmentation toggle lock once set.
    int ds_aug = dataset_augment_enabled(ds);
    if (net->aug_policy != -1 && net->aug_policy != ds_aug) {
        const char *net_state;
        const char *ds_state;
        if (net->aug_policy == 1) {
            net_state = "ON";
        } else {
            net_state = "OFF";
        }
        if (ds_aug == 1) {
            ds_state = "ON";
        } else {
            ds_state = "OFF";
        }
        fprintf(stderr,
                "Network error: Augmentation policy mismatch (Network locked to %s, Dataset has %s). "
                "Use dataset_copy_augment(test_ds, train_ds) to keep train and test aligned.\n",
                net_state, ds_state);
        return 0;
    }

    return 1;
}

int network_train_epoch(Network *net, Optimizer *opt, Dataset *ds,
                        int start_idx, int sample_count, int log_every_steps) {
    // Step 0: Run the entry gate check once before touching any batches.
    if (network_validate_dataset(net, ds, start_idx, sample_count) == 0) {
        return 0;
    }
    if (opt == NULL || opt->num_params <= 0) {
        fprintf(stderr, "Network error: Optimizer is NULL or has no bound parameters (call network_bind_optimizer first).\n");
        return 0;
    }

    // Step 1: Lock the network's augmentation policy on first use, switch Dropout
    // into training mode, and shuffle ONLY the training slice [start_idx .. start_idx + sample_count - 1].
    if (net->aug_policy == -1) {
        net->aug_policy = dataset_augment_enabled(ds);
    }
    network_set_training(net, 1);
    shuffle_range(ds, start_idx, sample_count);

    int batch_size = net->batch_size;
    int num_batches = sample_count / batch_size;

    real_t window_loss = 0.0f;
    int window_top1_correct = 0;
    int window_top5_correct = 0;

    // Step 2: Iterate batch by batch through the training slice.
    for (int step = 0; step < num_batches; step++) {
        int batch_start = start_idx + step * batch_size;
        get_batch_train(ds, batch_start, batch_size, net->batch_images, net->batch_labels);

        // Phase 1: Forward pass + batch scoring
        Tensor *probs = network_forward(net, net->batch_images);
        real_t batch_loss = 0.0f;
        int batch_top1_correct = 0;
        int batch_top5_correct = 0;
        score_batch(probs, net->batch_labels, &batch_loss,
                    &batch_top1_correct, &batch_top5_correct);

        // Step 3: Divergence guard — abort immediately on NaN, Inf, or exploding loss.
        if (isnan(batch_loss) || isinf(batch_loss) || batch_loss > DIVERGE_LOSS_LIMIT) {
            return 0;
        }

        // Phase 2: Backward pass (computes gradients without mutating weights)
        network_backprop(net, net->batch_labels);

        // Phase 3: Optimizer step (updates momentum buffers and weights/biases)
        optimizer_step(opt);

        window_loss += batch_loss;
        window_top1_correct += batch_top1_correct;
        window_top5_correct += batch_top5_correct;

        // Step 4: Optionally print rolling metrics every log_every_steps batches.
        if (log_every_steps > 0 && (step + 1) % log_every_steps == 0) {
            real_t avg_loss = window_loss / (real_t)log_every_steps;
            real_t window_samples = (real_t)(log_every_steps * batch_size);
            real_t top1_acc = ((real_t)window_top1_correct / window_samples) * 100.0f;
            real_t top5_acc = ((real_t)window_top5_correct / window_samples) * 100.0f;
            printf("[Step %4d / %d] Past %d batches: Average Loss %.4f | Top-1: %.2f%% | Top-5: %.2f%%\n",
                   step + 1, num_batches, log_every_steps, avg_loss, top1_acc, top5_acc);
            fflush(stdout);

            window_loss = 0.0f;
            window_top1_correct = 0;
            window_top5_correct = 0;
        }
    }

    return 1;
}

EvalMetrics network_evaluate(Network *net, const Dataset *ds,
                             int start_idx, int sample_count) {
    // Step 0: Run the entry gate check once before touching any batches.
    if (network_validate_dataset(net, ds, start_idx, sample_count) == 0) {
        EvalMetrics err;
        err.loss = 999.0f;
        err.top1_accuracy = 0.0f;
        err.top5_accuracy = 0.0f;
        err.top1_correct = 0;
        err.top5_correct = 0;
        err.total = 0;
        err.diverged = 1;
        return err;
    }

    // Step 1: Lock the network's augmentation policy on first use, switch all Dropout
    // layers into evaluation mode (identity pass-through), and query deterministic TTA crop count.
    if (net->aug_policy == -1) {
        net->aug_policy = dataset_augment_enabled(ds);
    }
    network_set_training(net, 0);
    int batch_size = net->batch_size;
    int num_batches = sample_count / batch_size;
    int total_evaluated = num_batches * batch_size;
    int num_crops = dataset_eval_crop_count(ds);

    real_t total_loss = 0.0f;
    int total_top1_correct = 0;
    int total_top5_correct = 0;
    int diverged = 0;

    // Step 2: Run forward-only evaluation (no backprop, no weight updates).
    // When augmentation is ON (num_crops > 1), average Softmax probabilities across
    // all K deterministic views (2, 5, or 10) before computing Loss, Top-1, and Top-5.
    for (int step = 0; step < num_batches; step++) {
        int batch_start = start_idx + step * batch_size;
        const Tensor *scored_probs = NULL;

        if (num_crops == 1) {
            get_batch_eval_crop(ds, batch_start, batch_size, 0,
                                net->batch_images, net->batch_labels);
            scored_probs = network_forward(net, net->batch_images);
        } else {
            int num_classes = net->eval_probs_accum->C;
            for (int n = 0; n < batch_size; n++) {
                for (int c = 0; c < num_classes; c++) {
                    size_t idx = tensor_idx(net->eval_probs_accum, n, 0, 0, c);
                    net->eval_probs_accum->data[idx] = 0.0f;
                }
            }

            for (int crop_id = 0; crop_id < num_crops; crop_id++) {
                get_batch_eval_crop(ds, batch_start, batch_size, crop_id,
                                    net->batch_images, net->batch_labels);
                Tensor *crop_probs = network_forward(net, net->batch_images);

                for (int n = 0; n < batch_size; n++) {
                    for (int c = 0; c < num_classes; c++) {
                        size_t idx = tensor_idx(crop_probs, n, 0, 0, c);
                        net->eval_probs_accum->data[idx] += crop_probs->data[idx];
                    }
                }
            }

            for (int n = 0; n < batch_size; n++) {
                for (int c = 0; c < num_classes; c++) {
                    size_t idx = tensor_idx(net->eval_probs_accum, n, 0, 0, c);
                    net->eval_probs_accum->data[idx] = net->eval_probs_accum->data[idx] / (real_t)num_crops;
                }
            }

            scored_probs = net->eval_probs_accum;
        }

        real_t batch_loss = 0.0f;
        int batch_top1_correct = 0;
        int batch_top5_correct = 0;
        score_batch(scored_probs, net->batch_labels, &batch_loss,
                    &batch_top1_correct, &batch_top5_correct);

        if (isnan(batch_loss) || isinf(batch_loss)) {
            diverged = 1;
            break;
        }

        total_loss += batch_loss;
        total_top1_correct += batch_top1_correct;
        total_top5_correct += batch_top5_correct;
    }

    // Step 3: Package mean loss and Top-1 / Top-5 metrics into EvalMetrics.
    EvalMetrics res;
    res.total = total_evaluated;
    res.diverged = diverged;

    if (diverged == 1 || num_batches == 0) {
        res.loss = 999.0f;
        res.top1_correct = 0;
        res.top5_correct = 0;
        res.top1_accuracy = 0.0f;
        res.top5_accuracy = 0.0f;
    } else {
        res.loss = total_loss / (real_t)num_batches;
        res.top1_correct = total_top1_correct;
        res.top5_correct = total_top5_correct;
        res.top1_accuracy = ((real_t)total_top1_correct / (real_t)total_evaluated) * 100.0f;
        res.top5_accuracy = ((real_t)total_top5_correct / (real_t)total_evaluated) * 100.0f;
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
            case LAYER_DROPOUT: {
                const Dropout *dr = node->data.dropout;
                printf("  [%2d] Dropout   (p=%.2f)          -> (%d, %d, %d, %d) | params: 0\n",
                       i, (double)dr->drop_prob,
                       dr->out->N, dr->out->H, dr->out->W, dr->out->C);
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
