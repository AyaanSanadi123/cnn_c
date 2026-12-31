#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "tests/test_common.h"
#include "cnn.h"

static real_t compute_loss(Network *net, const Tensor *in, const int *targets) {
    Tensor *probs = network_forward(net, in);
    real_t loss = 0.0f;
    for (int n = 0; n < probs->N; n++) {
        size_t idx = tensor_idx(probs, n, 0, 0, targets[n]);
        loss += -logf(probs->data[idx] + 1e-7f);
    }
    return loss / (real_t)probs->N;
}

static void test_network_shape_tracking_and_sticky_errors(void) {
    // Step 1: Verify auto-shape tracking through Conv -> ReLU -> overlapping Pool -> Dense -> Softmax.
    Network *net = create_network(2, 7, 7, 2);
    TEST_CHECK(net != NULL, "create_network(2, 7, 7, 2)");
    net_add_conv(net, 3, 3, 1, 0);      // -> (2, 5, 5, 3)
    net_add_relu(net);                  // -> (2, 5, 5, 3)
    net_add_maxpool(net, 3, 2, 0);      // -> (2, 2, 2, 3)
    net_add_dense(net, 5, INIT_HE);     // -> (2, 1, 1, 5)
    net_add_relu(net);                  // -> (2, 1, 1, 5)
    net_add_dense(net, 3, INIT_XAVIER); // -> (2, 1, 1, 3)
    net_add_softmax(net);               // -> (2, 1, 1, 3)

    TEST_CHECK(net->build_failed == 0, "valid network builds cleanly");
    TEST_CHECK(net->num_layers == 7, "7 layers registered");
    TEST_CHECK(net->cur_h == 1 && net->cur_w == 1 && net->cur_c == 3, "final tracked shape is (1, 1, 3)");
    free_network(net);

    // Step 2: Verify sticky build_failed latches on invalid layer args and stays latched.
    Network *bad = create_network(2, 4, 4, 1);
    net_add_conv(bad, 4, 9, 1, 0); // kernel 9x9 > 4x4 input -> fails
    net_add_relu(bad);             // must be ignored cleanly
    TEST_CHECK(bad->build_failed == 1, "sticky build_failed latched on invalid Conv2D");
    free_network(bad);

    // Step 3: Verify net_add_dropout preserves shape and latches build_failed on invalid drop_prob.
    Network *drop_net = create_network(2, 4, 4, 3);
    net_add_dense(drop_net, 8, INIT_HE);
    net_add_relu(drop_net);
    net_add_dropout(drop_net, 0.5f);
    net_add_dense(drop_net, 3, INIT_XAVIER);
    net_add_softmax(drop_net);
    TEST_CHECK(drop_net->build_failed == 0 && drop_net->num_layers == 5,
               "valid network with Dropout builds cleanly");
    TEST_CHECK(drop_net->cur_h == 1 && drop_net->cur_w == 1 && drop_net->cur_c == 3,
               "Dropout preserves tracked tensor shape");
    free_network(drop_net);

    Network *bad_drop = create_network(2, 4, 4, 1);
    net_add_dropout(bad_drop, 1.0f); // invalid: drop_prob >= 1.0
    TEST_CHECK(bad_drop->build_failed == 1, "sticky build_failed latched on invalid Dropout");
    free_network(bad_drop);
}

static void test_network_dropout_train_vs_eval(const char *cnnd_path) {
    srand(42);

    // Step 1: Build a network containing two Dropout layers and bind an optimizer.
    Network *net = create_network(4, 7, 7, 2);
    net_add_conv(net, 4, 3, 1, 0);
    net_add_relu(net);
    net_add_maxpool(net, 3, 2, 0);
    net_add_dense(net, 16, INIT_HE);
    net_add_relu(net);
    net_add_dropout(net, 0.5f);
    net_add_dense(net, 16, INIT_HE);
    net_add_relu(net);
    net_add_dropout(net, 0.5f);
    net_add_dense(net, 3, INIT_XAVIER);
    net_add_softmax(net);
    TEST_CHECK(net != NULL && net->build_failed == 0, "build network with 2 Dropout layers");

    Dropout *drop1 = net->layers[5].data.dropout;
    Dropout *drop2 = net->layers[8].data.dropout;
    TEST_CHECK(drop1->training == 1 && drop2->training == 1, "Dropout layers start in training mode");

    Optimizer *opt = create_sgd_optimizer(0.05f, 0.9f, 5e-4f, 0, 1.0f);
    TEST_CHECK(network_bind_optimizer(net, opt) == 1, "optimizer binds cleanly with Dropout in network");
    TEST_CHECK(opt->num_params == 8, "Dropout registers 0 params (4 learnable layers x 2 == 8)");

    // Step 2: Verify network_set_training(net, 0) produces deterministic identical outputs.
    Tensor *in = create_tensor(4, 7, 7, 2);
    for (int n = 0; n < 4; n++) {
        for (int h = 0; h < 7; h++) {
            for (int w = 0; w < 7; w++) {
                for (int c = 0; c < 2; c++) {
                    size_t idx = tensor_idx(in, n, h, w, c);
                    in->data[idx] = ((real_t)rand() / (real_t)RAND_MAX) - 0.5f;
                }
            }
        }
    }

    network_set_training(net, 0);
    TEST_CHECK(drop1->training == 0 && drop2->training == 0, "network_set_training(0) switches all Dropout to eval");

    Tensor *eval_out1 = network_forward(net, in);
    size_t out_len = (size_t)eval_out1->N * (size_t)eval_out1->C;
    real_t *snap = malloc(out_len * sizeof(real_t));
    memcpy(snap, eval_out1->data, out_len * sizeof(real_t));

    Tensor *eval_out2 = network_forward(net, in);
    TEST_CHECK(memcmp(snap, eval_out2->data, out_len * sizeof(real_t)) == 0,
               "repeated eval forward passes with Dropout are bit-identical");

    // Step 3: Verify network_set_training(net, 1) re-enables stochastic dropout in forward.
    network_set_training(net, 1);
    TEST_CHECK(drop1->training == 1 && drop2->training == 1, "network_set_training(1) switches all Dropout to train");
    int saw_diff = 0;
    for (int trial = 0; trial < 5; trial++) {
        Tensor *train_out = network_forward(net, in);
        if (memcmp(snap, train_out->data, out_len * sizeof(real_t)) != 0) {
            saw_diff = 1;
            break;
        }
    }
    TEST_CHECK(saw_diff == 1, "training forward with Dropout differs from deterministic eval output");

    // Step 4: Verify network_evaluate automatically sets training = 0 and
    // network_train_epoch automatically sets training = 1.
    Dataset *ds = load_cnnd_dataset(cnnd_path);
    TEST_CHECK(ds != NULL, "load synthetic dataset for Dropout mode-switching test");
    if (ds != NULL) {
        EvalMetrics ev = network_evaluate(net, ds, 0, dataset_count(ds));
        TEST_CHECK(ev.diverged == 0, "network_evaluate with Dropout completes cleanly");
        TEST_CHECK(drop1->training == 0 && drop2->training == 0,
                   "network_evaluate automatically switches Dropout to eval mode");

        int ok = network_train_epoch(net, opt, ds, 0, dataset_count(ds), 0);
        TEST_CHECK(ok == 1, "network_train_epoch with Dropout completes cleanly");
        TEST_CHECK(drop1->training == 1 && drop2->training == 1,
                   "network_train_epoch automatically switches Dropout to training mode");
        free_dataset(ds);
    }

    free(snap);
    free_tensor(in);
    free_optimizer(opt);
    free_network(net);
}

static void test_network_bind_and_full_gradcheck(void) {
    srand(42);

    int N = 2;
    Network *net = create_network(N, 7, 7, 2);
    net_add_conv(net, 3, 3, 1, 0);
    net_add_relu(net);
    net_add_maxpool(net, 3, 2, 0);
    net_add_dense(net, 5, INIT_HE);
    net_add_relu(net);
    net_add_dense(net, 3, INIT_XAVIER);
    net_add_softmax(net);
    TEST_CHECK(net != NULL && net->build_failed == 0, "build gradcheck network");

    Tensor *in = create_tensor(N, 7, 7, 2);
    for (int n = 0; n < N; n++) {
        for (int h = 0; h < 7; h++) {
            for (int w = 0; w < 7; w++) {
                for (int c = 0; c < 2; c++) {
                    size_t idx = tensor_idx(in, n, h, w, c);
                    in->data[idx] = ((real_t)rand() / (real_t)RAND_MAX) - 0.5f;
                }
            }
        }
    }
    int targets[2] = {1, 2};

    Conv2D *conv1  = net->layers[0].data.conv;
    Dense  *dense1 = net->layers[3].data.dense;
    Dense  *dense2 = net->layers[5].data.dense;

    // Step 1: Verify network_backprop does NOT mutate weights.
    size_t k_len = (size_t)conv1->kernels->N * conv1->kernels->H * conv1->kernels->W * conv1->kernels->C;
    size_t w_len = (size_t)dense1->weights->N * dense1->weights->H * dense1->weights->W * dense1->weights->C;
    real_t *k_snap = malloc(k_len * sizeof(real_t));
    real_t *w_snap = malloc(w_len * sizeof(real_t));
    memcpy(k_snap, conv1->kernels->data, k_len * sizeof(real_t));
    memcpy(w_snap, dense1->weights->data, w_len * sizeof(real_t));

    network_forward(net, in);
    network_backprop(net, targets);

    TEST_CHECK(memcmp(k_snap, conv1->kernels->data, k_len * sizeof(real_t)) == 0,
               "network_backprop leaves conv1 kernels untouched");
    TEST_CHECK(memcmp(w_snap, dense1->weights->data, w_len * sizeof(real_t)) == 0,
               "network_backprop leaves dense1 weights untouched");

    // Step 2: End-to-end finite-difference gradient check across Conv -> ReLU -> Pool(3x3 s=2) -> Dense -> Softmax.
    real_t eps = 1e-3f;
    real_t max_err_k = 0.0f;
    for (size_t i = 0; i < k_len; i++) {
        real_t orig = conv1->kernels->data[i];
        conv1->kernels->data[i] = orig + eps;
        real_t lp = compute_loss(net, in, targets);
        conv1->kernels->data[i] = orig - eps;
        real_t lm = compute_loss(net, in, targets);
        conv1->kernels->data[i] = orig;

        real_t err = fabsf(((lp - lm) / (2.0f * eps)) - conv1->d_kernels->data[i]);
        if (err > max_err_k) {
            max_err_k = err;
        }
    }
    TEST_NEAR(max_err_k, 0.0f, 5e-3f, "full-network conv1->d_kernels gradcheck");

    size_t d2_len = (size_t)dense2->in_features * (size_t)dense2->out_features;
    real_t max_err_dw = 0.0f;
    for (size_t i = 0; i < d2_len; i++) {
        real_t orig = dense2->weights->data[i];
        dense2->weights->data[i] = orig + eps;
        real_t lp = compute_loss(net, in, targets);
        dense2->weights->data[i] = orig - eps;
        real_t lm = compute_loss(net, in, targets);
        dense2->weights->data[i] = orig;

        real_t err = fabsf(((lp - lm) / (2.0f * eps)) - dense2->d_weights->data[i]);
        if (err > max_err_dw) {
            max_err_dw = err;
        }
    }
    TEST_NEAR(max_err_dw, 0.0f, 5e-3f, "full-network dense2->d_weights gradcheck");

    // Step 3: Verify optimizer binding (weight decay flags, double-bind rejection, atomic overflow guard).
    Optimizer *opt = create_sgd_optimizer(0.05f, 0.9f, 5e-4f, 0, 1.0f);
    TEST_CHECK(network_bind_optimizer(net, opt) == 1, "network_bind_optimizer succeeds");
    TEST_CHECK(opt->num_params == 6, "registered 6 tensors (3 learnable layers x 2)");
    TEST_CHECK(opt->params[0].apply_weight_decay == 1 && opt->params[1].apply_weight_decay == 0,
               "Conv2D kernels decay=1, biases decay=0");
    TEST_CHECK(opt->params[2].apply_weight_decay == 1 && opt->params[3].apply_weight_decay == 0,
               "Dense1 weights decay=1, biases decay=0");
    TEST_CHECK(network_bind_optimizer(net, opt) == 0, "reject double-binding same network");

    Optimizer *almost_full = create_sgd_optimizer(0.01f, 0.0f, 0.0f, 0, 1.0f);
    Tensor *dummy[MAX_OPT_PARAMS];
    for (int i = 0; i < MAX_OPT_PARAMS - 1; i++) {
        dummy[i] = create_tensor(1, 1, 1, 1);
        optimizer_add_param(almost_full, dummy[i], dummy[i], 0);
    }
    TEST_CHECK(network_bind_optimizer(net, almost_full) == 0, "reject bind when capacity insufficient");
    TEST_CHECK(almost_full->num_params == MAX_OPT_PARAMS - 1, "failed bind leaves optimizer untouched");
    for (int i = 0; i < MAX_OPT_PARAMS - 1; i++) {
        free_tensor(dummy[i]);
    }
    free_optimizer(almost_full);

    free(k_snap);
    free(w_snap);
    free_optimizer(opt);
    free_tensor(in);
    free_network(net);
}

static void test_end_to_end_training_and_divergence(const char *cnnd_path) {
    srand(42);

    Dataset *ds = load_cnnd_dataset(cnnd_path);
    TEST_CHECK(ds != NULL, "load synthetic .cnnd dataset");
    if (ds == NULL) {
        return;
    }

    Network *net = create_network(4, 7, 7, 2);
    net_add_conv(net, 4, 3, 1, 0);
    net_add_relu(net);
    net_add_maxpool(net, 3, 2, 0);
    net_add_dense(net, 8, INIT_HE);
    net_add_relu(net);
    net_add_dense(net, 3, INIT_XAVIER);
    net_add_softmax(net);

    // Step 1: Unbound or NULL optimizer must be rejected cleanly by network_train_epoch.
    Optimizer *unbound = create_sgd_optimizer(0.01f, 0.9f, 5e-4f, 0, 1.0f);
    TEST_CHECK(network_train_epoch(net, NULL, ds, 0, dataset_count(ds), 0) == 0,
               "reject NULL optimizer in network_train_epoch");
    TEST_CHECK(network_train_epoch(net, unbound, ds, 0, dataset_count(ds), 0) == 0,
               "reject unbound optimizer in network_train_epoch");
    free_optimizer(unbound);

    // Step 2: Train 10 epochs with SGD + Momentum + Weight Decay + StepLR and verify convergence.
    Optimizer *opt = create_sgd_optimizer(0.05f, 0.9f, 5e-4f, 5, 0.5f);
    TEST_CHECK(network_bind_optimizer(net, opt) == 1, "bind optimizer for training");

    EvalMetrics before = network_evaluate(net, ds, 0, dataset_count(ds));
    TEST_CHECK(before.diverged == 0, "initial evaluation did not diverge");
    TEST_CHECK(before.top5_correct == before.total, "3-class dataset always has 100% Top-5 hits");
    TEST_NEAR(before.top5_accuracy, 100.0f, 1e-5f, "3-class dataset Top-5 accuracy is 100% before training");

    for (int ep = 0; ep < 10; ep++) {
        int ok = network_train_epoch(net, opt, ds, 0, dataset_count(ds), 0);
        TEST_CHECK(ok == 1, "epoch completes without divergence");
        optimizer_step_lr(opt);
    }
    EvalMetrics after = network_evaluate(net, ds, 0, dataset_count(ds));

    TEST_CHECK(after.diverged == 0, "evaluation did not diverge");
    TEST_CHECK(after.top1_accuracy >= 95.0f, "synthetic dataset reaches >= 95% Top-1 accuracy");
    TEST_NEAR(after.top5_accuracy, 100.0f, 1e-5f, "3-class dataset Top-5 accuracy is 100% after training");
    TEST_CHECK(after.loss < before.loss * 0.2f, "loss drops sharply after 10 epochs");
    TEST_NEAR(opt->lr, 0.05f * 0.5f * 0.5f, 1e-6f, "StepLR decayed twice over 10 epochs (step=5)");

    // Step 3: Verify divergence abort guard triggers on an absurdly huge learning rate.
    Optimizer *bad_opt = create_sgd_optimizer(1e6f, 0.9f, 0.0f, 0, 1.0f);
    TEST_CHECK(network_bind_optimizer(net, bad_opt) == 1, "bind exploding-LR optimizer");
    int exploded_ok = network_train_epoch(net, bad_opt, ds, 0, dataset_count(ds), 0);
    TEST_CHECK(exploded_ok == 0, "divergence guard aborts epoch early on huge lr");

    free_optimizer(bad_opt);
    free_optimizer(opt);
    free_network(net);
    free_dataset(ds);
}

static void write_be32(FILE *f, uint32_t val) {
    unsigned char b[4];
    b[0] = (unsigned char)((val >> 24) & 0xFFu);
    b[1] = (unsigned char)((val >> 16) & 0xFFu);
    b[2] = (unsigned char)((val >> 8)  & 0xFFu);
    b[3] = (unsigned char)(val & 0xFFu);
    fwrite(b, 1, 4, f);
}

// Helper: creates a tiny 10-sample (1x1x1, 10-class) .cnnd with labels 0..9.
static int write_10class_cnnd(const char *path) {
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return 0;
    }

    // Header (32 bytes): magic, version=1, layout=0 (NHWC), pixel_type=0, reserved=0
    unsigned char prefix[8] = {'C', 'N', 'N', 'D', 1, 0, 0, 0};
    fwrite(prefix, 1, 8, f);
    write_be32(f, 10u); // N
    write_be32(f, 1u);  // H
    write_be32(f, 1u);  // W
    write_be32(f, 1u);  // C
    write_be32(f, 10u); // num_classes
    write_be32(f, 0u);  // class_names_bytes

    // 10 pixels (1x1x1 each)
    for (int i = 0; i < 10; i++) {
        unsigned char px = 128;
        fwrite(&px, 1, 1, f);
    }

    // 10 labels: 0, 1, 2, ..., 9
    for (uint32_t lbl = 0; lbl < 10u; lbl++) {
        write_be32(f, lbl);
    }

    fclose(f);
    return 1;
}

static void test_network_top1_and_top5_metrics(const char *cnnd_path) {
    // Step 1: Write and load a deterministic 10-class dataset with labels 0..9.
    char ten_class_path[1024];
    snprintf(ten_class_path, sizeof(ten_class_path), "%s.top5_10c", cnnd_path);
    TEST_CHECK(write_10class_cnnd(ten_class_path) == 1, "write 10-class .cnnd fixture");

    Dataset *ds = load_cnnd_dataset(ten_class_path);
    TEST_CHECK(ds != NULL, "load 10-class .cnnd fixture");
    if (ds == NULL) {
        remove(ten_class_path);
        return;
    }

    // Step 2: Build a 1x1x1 -> Dense(10) -> Softmax network with weights = 0 so
    // the Softmax logits are controlled solely by dense->biases.
    Network *net = create_network(5, 1, 1, 1);
    net_add_dense(net, 10, INIT_XAVIER);
    net_add_softmax(net);
    TEST_CHECK(net != NULL && net->build_failed == 0, "build 10-class metric test network");

    Dense *dense = net->layers[0].data.dense;
    for (int c = 0; c < 10; c++) {
        size_t w_idx = tensor_idx(dense->weights, 0, 0, 0, c);
        dense->weights->data[w_idx] = 0.0f;
    }

    // Step 3: Exact rank boundary test — biases = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1].
    // Label 0 -> rank 0 (Top-1 & Top-5); Labels 1..4 -> ranks 1..4 (Top-5 only);
    // Labels 5..9 -> ranks 5..9 (neither).
    for (int c = 0; c < 10; c++) {
        size_t b_idx = tensor_idx(dense->biases, 0, 0, 0, c);
        dense->biases->data[b_idx] = (real_t)(10 - c);
    }

    EvalMetrics m1 = network_evaluate(net, ds, 0, dataset_count(ds));
    TEST_CHECK(m1.diverged == 0, "10-class rank boundary evaluation does not diverge");
    TEST_CHECK(m1.total == 10, "evaluated all 10 samples across 2 batches of 5");
    TEST_CHECK(m1.top1_correct == 1, "exact Top-1 hit count == 1 (label 0 only)");
    TEST_CHECK(m1.top5_correct == 5, "exact Top-5 hit count == 5 (labels 0..4, excludes rank 5)");
    TEST_NEAR(m1.top1_accuracy, 10.0f, 1e-5f, "exact Top-1 accuracy == 10.0%");
    TEST_NEAR(m1.top5_accuracy, 50.0f, 1e-5f, "exact Top-5 accuracy == 50.0%");

    // Step 4: Non-monotonic class order — top 5 classes are {7, 2, 9, 4, 8} (7 is #1).
    real_t custom_logits[10] = {1.0f, 2.0f, 15.0f, 3.0f, 13.0f, 4.0f, 5.0f, 20.0f, 12.0f, 14.0f};
    for (int c = 0; c < 10; c++) {
        size_t b_idx = tensor_idx(dense->biases, 0, 0, 0, c);
        dense->biases->data[b_idx] = custom_logits[c];
    }

    EvalMetrics m2 = network_evaluate(net, ds, 0, dataset_count(ds));
    TEST_CHECK(m2.top1_correct == 1, "non-monotonic Top-1 hit count == 1 (class 7)");
    TEST_CHECK(m2.top5_correct == 5, "non-monotonic Top-5 hit count == 5 ({7,2,9,4,8})");
    TEST_NEAR(m2.top1_accuracy, 10.0f, 1e-5f, "non-monotonic Top-1 accuracy == 10.0%");
    TEST_NEAR(m2.top5_accuracy, 50.0f, 1e-5f, "non-monotonic Top-5 accuracy == 50.0%");

    // Step 5: All-equal tie-breaker — all biases = 0.0f -> uniform 0.10 probabilities.
    // Lower class index ranks ahead, so labels 0 (Top-1) and 0..4 (Top-5) win — never 100%.
    for (int c = 0; c < 10; c++) {
        size_t b_idx = tensor_idx(dense->biases, 0, 0, 0, c);
        dense->biases->data[b_idx] = 0.0f;
    }

    EvalMetrics tie = network_evaluate(net, ds, 0, dataset_count(ds));
    TEST_CHECK(tie.diverged == 0, "all-equal tie evaluation does not diverge");
    TEST_CHECK(tie.top1_correct == 1, "tie-breaker gives Top-1 == 1/10 (not 10/10)");
    TEST_CHECK(tie.top5_correct == 5, "tie-breaker gives Top-5 == 5/10 (not 10/10)");
    TEST_NEAR(tie.top1_accuracy, 10.0f, 1e-5f, "tie-breaker Top-1 accuracy == 10.0%");
    TEST_NEAR(tie.top5_accuracy, 50.0f, 1e-5f, "tie-breaker Top-5 accuracy == 50.0%");

    // Step 6: Invalid evaluation slice returns zeroed Top-1/Top-5 fields and diverged = 1.
    EvalMetrics bad = network_evaluate(net, ds, -1, 10);
    TEST_CHECK(bad.diverged == 1, "invalid slice sets diverged == 1");
    TEST_CHECK(bad.top1_correct == 0 && bad.top5_correct == 0, "invalid slice zeroes hit counts");
    TEST_NEAR(bad.top1_accuracy, 0.0f, 1e-6f, "invalid slice zeroes top1_accuracy");
    TEST_NEAR(bad.top5_accuracy, 0.0f, 1e-6f, "invalid slice zeroes top5_accuracy");

    free_network(net);
    free_dataset(ds);
    remove(ten_class_path);
}

static void test_network_augment_toggle_and_10crop_tta(const char *cnnd_path) {
    srand(42);

    // Step 1: Load two handles (train_ds, test_ds) of the 7x7x2 (3-class) synthetic .cnnd.
    Dataset *train_ds = load_cnnd_dataset(cnnd_path);
    Dataset *test_ds  = load_cnnd_dataset(cnnd_path);
    TEST_CHECK(train_ds != NULL && test_ds != NULL, "load train_ds and test_ds for aug tests");
    if (train_ds == NULL || test_ds == NULL) {
        free_dataset(train_ds);
        free_dataset(test_ds);
        return;
    }

    // Step 2: Enable pad-and-crop (pad=1) + horizontal flip on train_ds ONLY (10 eval crops).
    AugmentConfig cfg = augment_config_none();
    cfg.enabled      = 1;
    cfg.random_hflip = 1;
    cfg.crop_pad     = 1;
    TEST_CHECK(dataset_set_augment(train_ds, cfg) == 1, "enable pad+hflip augmentation on train_ds");
    TEST_CHECK(dataset_augment_enabled(train_ds) == 1, "train_ds reports augmentation ON");
    TEST_CHECK(dataset_eval_crop_count(train_ds) == 10, "train_ds reports 10 deterministic TTA crops");
    TEST_CHECK(dataset_augment_enabled(test_ds) == 0, "test_ds starts with augmentation OFF");

    Network *net = create_network(4, dataset_height(train_ds),
                                  dataset_width(train_ds),
                                  dataset_channels(train_ds));
    net_add_conv(net, 4, 3, 1, 0);
    net_add_relu(net);
    net_add_dense(net, 3, INIT_XAVIER);
    net_add_softmax(net);
    Optimizer *opt = create_sgd_optimizer(0.05f, 0.9f, 0.0f, 0, 1.0f);
    TEST_CHECK(net != NULL && net->build_failed == 0 && network_bind_optimizer(net, opt) == 1,
               "build & bind network for augmentation test");

    // Step 3: Train 1 epoch with aug ON -> Network locks aug_policy = 1.
    // Attempting to evaluate test_ds (aug OFF) MUST be rejected!
    int train_ok = network_train_epoch(net, opt, train_ds, 0, dataset_count(train_ds), 0);
    TEST_CHECK(train_ok == 1, "network_train_epoch succeeds with augmentation ON");
    TEST_CHECK(net->aug_policy == 1, "Network locked aug_policy to ON after training");

    EvalMetrics mismatched = network_evaluate(net, test_ds, 0, dataset_count(test_ds));
    TEST_CHECK(mismatched.diverged == 1 && mismatched.total == 0,
               "network_evaluate rejects test_ds with mismatched aug OFF");

    // Step 4: Copy augmentation policy from train_ds -> test_ds; now 10-crop evaluation succeeds
    // and is 100% deterministic across repeated calls.
    TEST_CHECK(dataset_copy_augment(test_ds, train_ds) == 1, "dataset_copy_augment aligns test_ds");
    EvalMetrics ev1 = network_evaluate(net, test_ds, 0, dataset_count(test_ds));
    EvalMetrics ev2 = network_evaluate(net, test_ds, 0, dataset_count(test_ds));
    TEST_CHECK(ev1.diverged == 0 && ev1.total == dataset_count(test_ds),
               "10-crop evaluation succeeds cleanly after dataset_copy_augment");
    TEST_NEAR(ev1.loss, ev2.loss, 1e-6f, "10-crop evaluation loss is deterministic");
    TEST_NEAR(ev1.top1_accuracy, ev2.top1_accuracy, 1e-6f, "10-crop evaluation Top-1 is deterministic");

    // Step 5: Verify 10-crop Softmax averaging matches a manual 10-crop probability average
    // on the first batch (samples 0..3).
    Tensor *manual_accum = create_tensor(4, 1, 1, 3);
    for (int n = 0; n < 4; n++) {
        for (int c = 0; c < 3; c++) {
            manual_accum->data[tensor_idx(manual_accum, n, 0, 0, c)] = 0.0f;
        }
    }
    int labels[4];
    for (int crop_id = 0; crop_id < 10; crop_id++) {
        get_batch_eval_crop(test_ds, 0, 4, crop_id, net->batch_images, labels);
        Tensor *p = network_forward(net, net->batch_images);
        for (int n = 0; n < 4; n++) {
            for (int c = 0; c < 3; c++) {
                size_t idx = tensor_idx(p, n, 0, 0, c);
                manual_accum->data[idx] += p->data[idx];
            }
        }
    }
    real_t manual_loss = 0.0f;
    for (int n = 0; n < 4; n++) {
        for (int c = 0; c < 3; c++) {
            size_t idx = tensor_idx(manual_accum, n, 0, 0, c);
            manual_accum->data[idx] = manual_accum->data[idx] / 10.0f;
        }
        size_t t_idx = tensor_idx(manual_accum, n, 0, 0, labels[n]);
        manual_loss += -logf(manual_accum->data[t_idx] + 1e-7f);
    }
    manual_loss = manual_loss / 4.0f;

    EvalMetrics batch0_ev = network_evaluate(net, test_ds, 0, 4);
    TEST_NEAR(batch0_ev.loss, manual_loss, 1e-5f,
              "network_evaluate 10-crop loss matches manual 10-crop Softmax average");
    free_tensor(manual_accum);

    free_optimizer(opt);
    free_network(net);

    // Step 6: Verify crop-from-larger mode (7x7 source -> 5x5 crop + hflip) auto-sizes Network.
    AugmentConfig crop_cfg = augment_config_none();
    crop_cfg.enabled      = 1;
    crop_cfg.random_hflip = 1;
    crop_cfg.crop_h       = 5;
    crop_cfg.crop_w       = 5;
    TEST_CHECK(dataset_set_augment(train_ds, crop_cfg) == 1, "set 7x7 -> 5x5 crop-from-larger");
    TEST_CHECK(dataset_copy_augment(test_ds, train_ds) == 1, "mirror 7x7 -> 5x5 crop to test_ds");
    TEST_CHECK(dataset_height(train_ds) == 5 && dataset_width(train_ds) == 5,
               "dataset_height/width report cropped 5x5 shape");

    Network *crop_net = create_network(4, dataset_height(train_ds),
                                       dataset_width(train_ds),
                                       dataset_channels(train_ds));
    net_add_conv(crop_net, 3, 3, 1, 0); // 5x5 -> 3x3
    net_add_relu(crop_net);
    net_add_dense(crop_net, 3, INIT_XAVIER);
    net_add_softmax(crop_net);
    Optimizer *crop_opt = create_sgd_optimizer(0.05f, 0.9f, 0.0f, 0, 1.0f);
    TEST_CHECK(crop_net != NULL && crop_net->build_failed == 0 &&
               network_bind_optimizer(crop_net, crop_opt) == 1,
               "build & bind 5x5 Network from cropped 7x7 Dataset");
    TEST_CHECK(network_train_epoch(crop_net, crop_opt, train_ds, 0, dataset_count(train_ds), 0) == 1,
               "crop-from-larger training epoch completes cleanly");
    EvalMetrics crop_ev = network_evaluate(crop_net, test_ds, 0, dataset_count(test_ds));
    TEST_CHECK(crop_ev.diverged == 0 && crop_ev.total == dataset_count(test_ds),
               "crop-from-larger 10-crop evaluation completes cleanly");

    free_optimizer(crop_opt);
    free_network(crop_net);
    free_dataset(train_ds);
    free_dataset(test_ds);
}

int main(int argc, char **argv) {
    test_network_shape_tracking_and_sticky_errors();
    test_network_bind_and_full_gradcheck();
    if (argc >= 2) {
        test_network_dropout_train_vs_eval(argv[1]);
        test_network_top1_and_top5_metrics(argv[1]);
        test_network_augment_toggle_and_10crop_tta(argv[1]);
        test_end_to_end_training_and_divergence(argv[1]);
    } else {
        fprintf(stderr, "Usage: %s <synthetic_cnnd_path>\n", argv[0]);
        return 1;
    }
    return TEST_SUMMARY("Integration: Network");
}
