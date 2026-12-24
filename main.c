#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#include "tensor/tensor.h"
#include "data/mnist.h"
#include "conv/conv.h"
#include "ReLU/relu.h"
#include "MaxPool2D/pool.h"
#include "dense/dense.h"
#include "softmax/softmax.h"

#define BATCH_SIZE   16
#define NUM_CLASSES  10
#define EPOCHS       3
#define LEARNING_RATE 0.005f

#define TRAIN_IMAGES_PATH "data/train-images-idx3-ubyte"
#define TRAIN_LABELS_PATH "data/train-labels-idx1-ubyte"
#define TEST_IMAGES_PATH  "data/t10k-images-idx3-ubyte"
#define TEST_LABELS_PATH  "data/t10k-labels-idx1-ubyte"

// Monotonic wall-clock helper returning elapsed seconds as a double.
// Unlike time() or clock(), CLOCK_MONOTONIC never jumps backward and stays
// accurate even if we add multithreading later.
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    // Block 1: Input Conv Block — (N, 28, 28, 1) -> (N, 13, 13, 8)
    Conv2D    *conv1;
    ReLU      *relu1;
    MaxPool2D *pool1;

    // Block 2: Hidden Conv Block — (N, 13, 13, 8) -> (N, 5, 5, 16)
    Conv2D    *conv2;
    ReLU      *relu2;
    MaxPool2D *pool2;

    // Block 3: Classification Head — (N, 5, 5, 16) -> (N, 1, 1, 10)
    Dense     *fc1;
    ReLU      *relu3;
    Dense     *fc2;
    Softmax   *softmax;
} CNN;

void free_cnn(CNN *net) {
    // Step 1: Guard against freeing a NULL network pointer.
    if (net == NULL) {
        return;
    }

    // Step 2: Free every layer owned by the CNN (each layer safely handles NULL).
    free_conv(net->conv1);
    free_relu(net->relu1);
    free_pool(net->pool1);

    free_conv(net->conv2);
    free_relu(net->relu2);
    free_pool(net->pool2);

    free_dense(net->fc1);
    free_relu(net->relu3);
    free_dense(net->fc2);
    free_softmax(net->softmax);

    // Step 3: Free the CNN container struct itself.
    free(net);
}

CNN *create_cnn(int batch_size) {
    // Step 1: Allocate the CNN struct with calloc so all layer pointers start NULL.
    CNN *net = calloc(1, sizeof(CNN));
    if (net == NULL) {
        return NULL;
    }

    // Step 2: Pre-allocate all 3 blocks once upfront with exact NHWC shapes.
    // Block 1: (N, 28, 28, 1) -> Conv3x3 -> (N, 26, 26, 8) -> MaxPool2 -> (N, 13, 13, 8)
    net->conv1 = create_conv(batch_size, 28, 28, 1, 8, 3, 1, 0);
    net->relu1 = create_relu(batch_size, 26, 26, 8);
    net->pool1 = create_maxpool(batch_size, 26, 26, 8, 2, 2, 0);

    // Block 2: (N, 13, 13, 8) -> Conv3x3 -> (N, 11, 11, 16) -> MaxPool2 -> (N, 5, 5, 16)
    net->conv2 = create_conv(batch_size, 13, 13, 8, 16, 3, 1, 0);
    net->relu2 = create_relu(batch_size, 11, 11, 16);
    net->pool2 = create_maxpool(batch_size, 11, 11, 16, 2, 2, 0);

    // Block 3: (N, 5, 5, 16) [400 features] -> Dense(64) -> ReLU -> Dense(10) -> Softmax(10)
    net->fc1     = create_dense(batch_size, 5, 5, 16, 64, INIT_HE);
    net->relu3   = create_relu(batch_size, 1, 1, 64);
    net->fc2     = create_dense(batch_size, 1, 1, 64, NUM_CLASSES, INIT_XAVIER);
    net->softmax = create_softmax(batch_size, NUM_CLASSES);

    // Step 3: Verify every layer allocation succeeded; clean up cleanly if any failed.
    if (net->conv1 == NULL || net->relu1 == NULL || net->pool1 == NULL ||
        net->conv2 == NULL || net->relu2 == NULL || net->pool2 == NULL ||
        net->fc1 == NULL   || net->relu3 == NULL || net->fc2 == NULL ||
        net->softmax == NULL) {
        free_cnn(net);
        return NULL;
    }

    return net;
}

void forward_batch(CNN *net, const Tensor *batch_images, const int *batch_labels,
                   real_t *out_batch_loss, int *out_batch_correct) {
    // Step 1: Pass the input batch sequentially through all 3 blocks of the CNN.
    // Note: load_mnist already normalized pixel values to [-0.5, 0.5].
    Tensor *out = conv_forward(net->conv1, batch_images);
    out = relu_forward(net->relu1, out);
    out = maxpool_forward(net->pool1, out);

    out = conv_forward(net->conv2, out);
    out = relu_forward(net->relu2, out);
    out = maxpool_forward(net->pool2, out);

    out = dense_forward(net->fc1, out);
    out = relu_forward(net->relu3, out);
    out = dense_forward(net->fc2, out);
    Tensor *probs = softmax_forward(net->softmax, out);

    // Step 2: Compute cross-entropy loss and count accurate predictions across the batch.
    int N = batch_images->N;
    real_t total_loss = 0.0f;
    int correct_count = 0;

    for (int n = 0; n < N; n++) {
        int true_label = batch_labels[n];

        // Cross-entropy loss for sample n: -log(prob of true class).
        size_t true_idx = tensor_idx(probs, n, 0, 0, true_label);
        real_t prob_true = probs->data[true_idx];
        total_loss += -logf(prob_true + 1e-7f);

        // Argmax across the 10 class probabilities to pick the predicted digit.
        int pred_label = 0;
        size_t first_idx = tensor_idx(probs, n, 0, 0, 0);
        real_t max_prob = probs->data[first_idx];

        for (int c = 1; c < NUM_CLASSES; c++) {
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

    // Step 3: Write back the mean batch loss and number of correct predictions.
    *out_batch_loss = total_loss / (real_t)N;
    *out_batch_correct = correct_count;
}

void train_batch(CNN *net, const Tensor *batch_images, const int *batch_labels,
                 real_t lr, real_t *out_batch_loss, int *out_batch_correct) {
    // Step 1: Run the forward pass to populate layer outputs and measure loss/accuracy.
    forward_batch(net, batch_images, batch_labels, out_batch_loss, out_batch_correct);

    // Step 2: Backpropagate gradients in exact reverse order (Block 3 -> Block 1).
    // softmax_backprop computes the fused (prob - y) / N gradient w.r.t. fc2's logits.
    Tensor *grad = softmax_backprop(net->softmax, batch_labels);
    grad = dense_backprop(net->fc2, grad, lr);
    grad = relu_backward(net->relu3, grad);
    grad = dense_backprop(net->fc1, grad, lr);

    grad = maxpool_backprop(net->pool2, grad);
    grad = relu_backward(net->relu2, grad);
    grad = conv_backprop(net->conv2, grad, lr);

    grad = maxpool_backprop(net->pool1, grad);
    grad = relu_backward(net->relu1, grad);
    conv_backprop(net->conv1, grad, lr);
}

void train_loop(CNN *net, Dataset *train_ds, Tensor *batch_images, int *batch_labels,
                int epochs, real_t lr) {
    // Step 1: Compute how many full batches of BATCH_SIZE fit in the training dataset.
    int num_batches = train_ds->count / BATCH_SIZE;

    // Step 2: Train across all epochs, shuffling the index order before each epoch.
    for (int epoch = 0; epoch < epochs; epoch++) {
        printf("\n--- Epoch %d / %d ---\n", epoch + 1, epochs);
        fflush(stdout);

        shuffle_dataset(train_ds);

        real_t window_loss = 0.0f;
        int window_correct = 0;

        // Step 3: Iterate batch by batch through the shuffled training dataset.
        for (int step = 0; step < num_batches; step++) {
            int start_idx = step * BATCH_SIZE;
            get_batch(train_ds, start_idx, BATCH_SIZE, batch_images, batch_labels);

            real_t batch_loss = 0.0f;
            int batch_correct = 0;
            train_batch(net, batch_images, batch_labels, lr, &batch_loss, &batch_correct);

            window_loss += batch_loss;
            window_correct += batch_correct;

            // Step 4: Print rolling metrics every 100 batches (1,600 images).
            if ((step + 1) % 100 == 0) {
                real_t avg_loss = window_loss / 100.0f;
                real_t accuracy = ((real_t)window_correct / (real_t)(100 * BATCH_SIZE)) * 100.0f;
                printf("[Step %4d / %d] Past 100 batches: Average Loss %.4f | Accuracy: %.2f%%\n",
                       step + 1, num_batches, avg_loss, accuracy);
                fflush(stdout);

                window_loss = 0.0f;
                window_correct = 0;
            }
        }
    }
}

void test_loop(CNN *net, const Dataset *test_ds, Tensor *batch_images, int *batch_labels) {
    printf("\n--- Testing the CNN ---\n");
    fflush(stdout);

    // Step 1: Compute how many full batches fit in the 10,000-image test set.
    int num_batches = test_ds->count / BATCH_SIZE;
    int total_evaluated = num_batches * BATCH_SIZE;

    real_t total_loss = 0.0f;
    int total_correct = 0;

    // Step 2: Run forward-only evaluation across every test batch (no backprop/weight updates).
    for (int step = 0; step < num_batches; step++) {
        int start_idx = step * BATCH_SIZE;
        get_batch(test_ds, start_idx, BATCH_SIZE, batch_images, batch_labels);

        real_t batch_loss = 0.0f;
        int batch_correct = 0;
        forward_batch(net, batch_images, batch_labels, &batch_loss, &batch_correct);

        total_loss += batch_loss;
        total_correct += batch_correct;
    }

    // Step 3: Compute and print final mean test loss and test accuracy across the test set.
    real_t mean_loss = total_loss / (real_t)num_batches;
    real_t accuracy = ((real_t)total_correct / (real_t)total_evaluated) * 100.0f;

    printf("Test Loss:     %.4f\n", mean_loss);
    printf("Test Accuracy: %.2f%% (%d / %d)\n", accuracy, total_correct, total_evaluated);
}

int main(void) {
    // Step 1: Seed the random number generator for weight initialization and dataset shuffling.
    srand((unsigned int)time(NULL));

    // Step 2: Load the MNIST training (60,000) and test (10,000) datasets into memory.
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

    // Step 3: Initialize the 3-block CNN with all buffers pre-allocated for BATCH_SIZE.
    CNN *net = create_cnn(BATCH_SIZE);
    if (net == NULL) {
        fprintf(stderr, "Error: Failed to allocate CNN.\n");
        free_dataset(train_ds);
        free_dataset(test_ds);
        return 1;
    }
    printf("3-Block MNIST CNN initialized! (Batch Size = %d, Epochs = %d, LR = %.4f)\n",
           BATCH_SIZE, EPOCHS, LEARNING_RATE);

    // Step 4: Pre-allocate reusable batch buffers once for both training and testing.
    Tensor *batch_images = create_tensor(BATCH_SIZE, 28, 28, 1);
    int    *batch_labels = calloc(BATCH_SIZE, sizeof(int));
    if (batch_images == NULL || batch_labels == NULL) {
        fprintf(stderr, "Error: Failed to allocate batch buffers.\n");
        free_tensor(batch_images);
        free(batch_labels);
        free_cnn(net);
        free_dataset(train_ds);
        free_dataset(test_ds);
        return 1;
    }

    // Step 5: Run and time the training phase and the testing phase.
    double train_start = now_sec();
    train_loop(net, train_ds, batch_images, batch_labels, EPOCHS, LEARNING_RATE);
    double train_end = now_sec();

    double test_start = now_sec();
    test_loop(net, test_ds, batch_images, batch_labels);
    double test_end = now_sec();

    double train_sec = train_end - train_start;
    double test_sec  = test_end - test_start;
    printf("\n--- Timing Summary ---\n");
    printf("Training time: %.2f s\n", train_sec);
    printf("Testing time:  %.2f s\n", test_sec);
    printf("Total time:    %.2f s\n", train_sec + test_sec);

    // Step 6: Free all allocated memory cleanly before exiting.
    free_tensor(batch_images);
    free(batch_labels);
    free_cnn(net);
    free_dataset(train_ds);
    free_dataset(test_ds);

    return 0;
}
