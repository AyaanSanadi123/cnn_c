#ifndef MNIST_H
#define MNIST_H

#include "tensor/tensor.h"

typedef struct {
    Tensor *images; // shape: (count, 28, 28, 1), pixel values normalized to [-0.5, 0.5]
    int    *labels; // array of length count (true digit 0..9 for each image)
    int    *order;  // shuffled index map [0..count-1] so shuffling is instant
    int     count;  // 60000 for training set, 10000 for test set
} Dataset;

Dataset *load_mnist(const char *images_path, const char *labels_path);
void free_dataset(Dataset *ds);
void shuffle_dataset(Dataset *ds);
void shuffle_range(Dataset *ds, int start_idx, int count);
void get_batch(const Dataset *ds, int start_idx, int batch_size,
               Tensor *batch_images, int *batch_labels);

#endif
