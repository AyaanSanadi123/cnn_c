#include <stdio.h>
#include <stdlib.h>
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
    for (int ep = 0; ep < 10; ep++) {
        int ok = network_train_epoch(net, opt, ds, 0, dataset_count(ds), 0);
        TEST_CHECK(ok == 1, "epoch completes without divergence");
        optimizer_step_lr(opt);
    }
    EvalMetrics after = network_evaluate(net, ds, 0, dataset_count(ds));

    TEST_CHECK(after.diverged == 0, "evaluation did not diverge");
    TEST_CHECK(after.accuracy >= 95.0f, "synthetic dataset reaches >= 95% accuracy");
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

int main(int argc, char **argv) {
    test_network_shape_tracking_and_sticky_errors();
    test_network_bind_and_full_gradcheck();
    if (argc >= 2) {
        test_network_dropout_train_vs_eval(argv[1]);
        test_end_to_end_training_and_divergence(argv[1]);
    } else {
        fprintf(stderr, "Usage: %s <synthetic_cnnd_path>\n", argv[0]);
        return 1;
    }
    return TEST_SUMMARY("Integration: Network");
}
