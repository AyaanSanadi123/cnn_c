#ifndef DATASET_H
#define DATASET_H

#include "tensor/tensor.h"

typedef struct {
    Tensor *images;      // shape: (count, H, W, C) in NHWC layout, normalized to [-0.5, 0.5]
    int    *labels;      // array of length count (integer class IDs: 0 .. num_classes - 1)
    int    *order;       // shuffled index map [0..count-1] so shuffling is instant
    int     count;       // number of samples (e.g., 60000 train, 10000 test)
    int     num_classes; // inferred as (max_label + 1) while loading labels
} Dataset;

Dataset *load_idx_dataset(const char *images_path, const char *labels_path);
void free_dataset(Dataset *ds);
void shuffle_dataset(Dataset *ds);
void shuffle_range(Dataset *ds, int start_idx, int count);
void get_batch(const Dataset *ds, int start_idx, int batch_size,
               Tensor *batch_images, int *batch_labels);

#endif
