#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "cnn.h"

#define BATCH_SIZE    16
#define EPOCHS        3
#define LEARNING_RATE 0.01f
#define MOMENTUM      0.0f   // set to 0.9f for SGD + Momentum
#define WEIGHT_DECAY  0.0f   // set to 5e-4f for L2 weight decay (weights/kernels only)
#define LR_STEP_SIZE  0      // set > 0 (e.g. 30) to multiply lr by LR_GAMMA every N epochs
#define LR_GAMMA      0.1f

#define TRAIN_CNND_PATH "datasets/cifar10_train.cnnd"
#define TEST_CNND_PATH  "datasets/cifar10_test.cnnd"

// Monotonic wall-clock helper returning elapsed seconds as a double.
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    // Step 1: Seed the random number generator for weight initialization and shuffling.
    srand((unsigned int)time(NULL));

    // Step 2: Load the packed CIFAR-10 .cnnd training and test datasets.
    printf("Loading CIFAR-10 .cnnd datasets...\n");
    Dataset *train_ds = load_cnnd_dataset(TRAIN_CNND_PATH);
    Dataset *test_ds  = load_cnnd_dataset(TEST_CNND_PATH);
    if (train_ds == NULL || test_ds == NULL) {
        fprintf(stderr, "Error: Failed to load '%s' or '%s'.\n",
                TRAIN_CNND_PATH, TEST_CNND_PATH);
        free_dataset(train_ds);
        free_dataset(test_ds);
        return 1;
    }

    int in_h        = dataset_height(train_ds);
    int in_w        = dataset_width(train_ds);
    int in_c        = dataset_channels(train_ds);
    int num_classes = dataset_num_classes(train_ds);

    printf("Loaded %d train and %d test samples of shape (%d, %d, %d), %d classes.\n",
           dataset_count(train_ds), dataset_count(test_ds),
           in_h, in_w, in_c, num_classes);

    // Step 3: Print embedded string class names to verify the .cnnd class name table.
    printf("Classes:");
    for (int c = 0; c < num_classes; c++) {
        const char *name = dataset_class_name(train_ds, c);
        if (name != NULL) {
            printf(" [%d: %s]", c, name);
        } else {
            printf(" [%d: <unnamed>]", c);
        }
    }
    printf("\n");

    // Step 4: Build the 3-block CNN directly using the dataset's metadata (no hardcoded shapes).
    Network *net = create_network(BATCH_SIZE, in_h, in_w, in_c);
    if (net == NULL) {
        fprintf(stderr, "Error: Failed to allocate Network.\n");
        free_dataset(train_ds);
        free_dataset(test_ds);
        return 1;
    }

    // Block 1: Conv(8, 3x3) -> ReLU -> MaxPool(2x2)
    net_add_conv(net, 8, 3, 1, 0);
    net_add_relu(net);
    net_add_maxpool(net, 2, 2, 0);

    // Block 2: Conv(16, 3x3) -> ReLU -> MaxPool(2x2)
    net_add_conv(net, 16, 3, 1, 0);
    net_add_relu(net);
    net_add_maxpool(net, 2, 2, 0);

    // Block 3: Dense(64) -> ReLU -> Dense(num_classes) -> Softmax
    net_add_dense(net, 64, INIT_HE);
    net_add_relu(net);
    net_add_dense(net, num_classes, INIT_XAVIER);
    net_add_softmax(net);

    if (net->build_failed == 1) {
        fprintf(stderr, "Error: Failed while building CNN layers.\n");
        free_network(net);
        free_dataset(train_ds);
        free_dataset(test_ds);
        return 1;
    }

    network_summary(net);

    // Step 5: Create the SGD optimizer and bind all learnable layers in the network.
    Optimizer *opt = create_sgd_optimizer(LEARNING_RATE, MOMENTUM, WEIGHT_DECAY,
                                          LR_STEP_SIZE, LR_GAMMA);
    if (opt == NULL || network_bind_optimizer(net, opt) == 0) {
        fprintf(stderr, "Error: Failed to create or bind Optimizer.\n");
        free_optimizer(opt);
        free_network(net);
        free_dataset(train_ds);
        free_dataset(test_ds);
        return 1;
    }

    // Step 6: Train for EPOCHS epochs and time the training phase.
    double train_start = now_sec();
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        printf("--- Epoch %d / %d (lr = %.6f) ---\n", epoch + 1, EPOCHS, opt->lr);
        fflush(stdout);

        int ok = network_train_epoch(net, opt, train_ds, 0, dataset_count(train_ds), 250);
        if (ok == 0) {
            fprintf(stderr, "Training aborted early due to NaN/Inf/diverging loss.\n");
            break;
        }
        optimizer_step_lr(opt);
    }
    double train_end = now_sec();

    // Step 7: Evaluate on the unseen 10,000-image CIFAR-10 test set and time the test phase.
    printf("\n--- Testing on CIFAR-10 ---\n");
    double test_start = now_sec();
    EvalMetrics test = network_evaluate(net, test_ds, 0, dataset_count(test_ds));
    double test_end = now_sec();

    printf("Test Loss:           %.4f\n", test.loss);
    printf("Test Top-1 Accuracy: %.2f%% (%d / %d)\n", test.top1_accuracy, test.top1_correct, test.total);
    printf("Test Top-5 Accuracy: %.2f%% (%d / %d)\n", test.top5_accuracy, test.top5_correct, test.total);

    double train_sec = train_end - train_start;
    double test_sec  = test_end - test_start;
    printf("\n--- Timing Summary ---\n");
    printf("Training time: %.2f s\n", train_sec);
    printf("Testing time:  %.2f s\n", test_sec);
    printf("Total time:    %.2f s\n", train_sec + test_sec);

    // Step 8: Free all allocated memory cleanly before exiting.
    free_optimizer(opt);
    free_network(net);
    free_dataset(train_ds);
    free_dataset(test_ds);

    return 0;
}
