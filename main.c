#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "cnn.h"

#define BATCH_SIZE    16
#define NUM_CLASSES   10
#define EPOCHS        3
#define LEARNING_RATE 0.005f

#define TRAIN_IMAGES_PATH "data/train-images-idx3-ubyte"
#define TRAIN_LABELS_PATH "data/train-labels-idx1-ubyte"
#define TEST_IMAGES_PATH  "data/t10k-images-idx3-ubyte"
#define TEST_LABELS_PATH  "data/t10k-labels-idx1-ubyte"
#define MODEL_SAVE_PATH   "mnist_cnn.bin"

// Monotonic wall-clock helper returning elapsed seconds as a double.
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Builds the 3-block MNIST CNN using the Sequential Network API.
// Shapes are inferred automatically by each net_add_* call.
static Network *build_mnist_cnn(int batch_size) {
    Network *net = create_network(batch_size, 28, 28, 1);
    if (net == NULL) {
        return NULL;
    }

    // Block 1: Conv(8, 3x3) -> ReLU -> MaxPool(2x2)
    net_add_conv(net, 8, 3, 1, 0);
    net_add_relu(net);
    net_add_maxpool(net, 2, 2, 0);

    // Block 2: Conv(16, 3x3) -> ReLU -> MaxPool(2x2)
    net_add_conv(net, 16, 3, 1, 0);
    net_add_relu(net);
    net_add_maxpool(net, 2, 2, 0);

    // Block 3: Dense(64) -> ReLU -> Dense(10) -> Softmax
    net_add_dense(net, 64, INIT_HE);
    net_add_relu(net);
    net_add_dense(net, NUM_CLASSES, INIT_XAVIER);
    net_add_softmax(net);

    if (net->build_failed == 1) {
        free_network(net);
        return NULL;
    }

    return net;
}

int main(void) {
    // Step 1: Seed the random number generator for weight initialization and shuffling.
    srand((unsigned int)time(NULL));

    // Step 2: Load the MNIST training (60,000) and test (10,000) datasets.
    printf("Loading MNIST datasets...\n");
    Dataset *train_ds = load_mnist(TRAIN_IMAGES_PATH, TRAIN_LABELS_PATH);
    Dataset *test_ds  = load_mnist(TEST_IMAGES_PATH, TEST_LABELS_PATH);
    if (train_ds == NULL || test_ds == NULL) {
        fprintf(stderr, "Error: Failed to load MNIST dataset files.\n");
        free_dataset(train_ds);
        free_dataset(test_ds);
        return 1;
    }
    printf("Loaded %d training images and %d test images.\n", train_ds->count, test_ds->count);

    // Step 3: Build the CNN and print its auto-inferred architecture summary.
    Network *net = build_mnist_cnn(BATCH_SIZE);
    if (net == NULL) {
        fprintf(stderr, "Error: Failed to build CNN.\n");
        free_dataset(train_ds);
        free_dataset(test_ds);
        return 1;
    }
    network_summary(net);

    // Step 4: Train for EPOCHS epochs and time the training phase.
    double train_start = now_sec();
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        printf("--- Epoch %d / %d ---\n", epoch + 1, EPOCHS);
        fflush(stdout);

        int ok = network_train_epoch(net, train_ds, 0, train_ds->count, LEARNING_RATE, 100);
        if (ok == 0) {
            fprintf(stderr, "Training aborted early due to NaN/Inf/diverging loss.\n");
            break;
        }
    }
    double train_end = now_sec();

    // Step 5: Evaluate on the unseen 10,000-image test set and time the test phase.
    printf("\n--- Testing the CNN ---\n");
    double test_start = now_sec();
    EvalMetrics test = network_evaluate(net, test_ds, 0, test_ds->count);
    double test_end = now_sec();

    printf("Test Loss:     %.4f\n", test.loss);
    printf("Test Accuracy: %.2f%% (%d / %d)\n", test.accuracy, test.correct, test.total);

    double train_sec = train_end - train_start;
    double test_sec  = test_end - test_start;
    printf("\n--- Timing Summary ---\n");
    printf("Training time: %.2f s\n", train_sec);
    printf("Testing time:  %.2f s\n", test_sec);
    printf("Total time:    %.2f s\n", train_sec + test_sec);

    // Step 6: Save the trained model to disk and verify reloading it.
    if (network_save(net, MODEL_SAVE_PATH) == 1) {
        printf("\nSaved trained model to %s\n", MODEL_SAVE_PATH);
        Network *reloaded = network_load(MODEL_SAVE_PATH, BATCH_SIZE);
        if (reloaded != NULL) {
            EvalMetrics reload_test = network_evaluate(reloaded, test_ds, 0, test_ds->count);
            printf("Reloaded Model Test Accuracy: %.2f%% (%d / %d)\n",
                   reload_test.accuracy, reload_test.correct, reload_test.total);
            free_network(reloaded);
        } else {
            fprintf(stderr, "Error: Failed to reload model from %s\n", MODEL_SAVE_PATH);
        }
    } else {
        fprintf(stderr, "Error: Failed to save model to %s\n", MODEL_SAVE_PATH);
    }

    // Step 7: Free all allocated memory cleanly before exiting.
    free_network(net);
    free_dataset(train_ds);
    free_dataset(test_ds);

    return 0;
}
