#ifndef DATASET_H
#define DATASET_H

#include "tensor/tensor.h"

// Opaque handle: the real struct Dataset lives privately inside data/dataset.c.
// External callers cannot fabricate or mutate a Dataset directly; all data must
// pass through a validated loader in the Data Layer (guaranteeing NHWC layout,
// normalized [-0.5, 0.5] pixels, and valid integer class labels).
typedef struct Dataset Dataset;

// Gatekeeper loaders & destructor
Dataset *load_idx_dataset(const char *images_path, const char *labels_path);
void free_dataset(Dataset *ds);

// Safe read-only metadata getters
int dataset_count(const Dataset *ds);
int dataset_height(const Dataset *ds);
int dataset_width(const Dataset *ds);
int dataset_channels(const Dataset *ds);
int dataset_num_classes(const Dataset *ds);

// Controlled operations on a validated Dataset
void shuffle_dataset(Dataset *ds);
void shuffle_range(Dataset *ds, int start_idx, int count);
void get_batch(const Dataset *ds, int start_idx, int batch_size,
               Tensor *batch_images, int *batch_labels);

#endif
