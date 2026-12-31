#ifndef DATASET_H
#define DATASET_H

#include <stddef.h>
#include "cnn/tensor/tensor.h"
#include "cnn/data_engine/augment.h"

// Opaque handles: the real structs live privately inside cnn/data_engine/dataset.c.
// External callers cannot fabricate or mutate a Dataset or Sample directly;
// all training AND inference data must pass through this Data Layer gatekeeper
// (guaranteeing NHWC layout, finite [-0.5, 0.5] pixels, and validated shapes).
typedef struct Dataset Dataset;
typedef struct Sample  Sample;

// ---------------------------------------------------------------------------
// 1. Training / Evaluation Entry Point (self-describing .cnnd binary datasets)
// ---------------------------------------------------------------------------
// Loads a strictly NHWC .cnnd v1 file (see cnn/data_engine/CNND_SPEC.md), validates magic,
// version, layout, exact file size, optional class names, and label bounds,
// and returns an opaque Dataset handle.
Dataset *load_cnnd_dataset(const char *cnnd_path);
void free_dataset(Dataset *ds);

// Safe read-only metadata getters for Dataset
int dataset_count(const Dataset *ds);
int dataset_height(const Dataset *ds);
int dataset_width(const Dataset *ds);
int dataset_channels(const Dataset *ds);
int dataset_num_classes(const Dataset *ds);
const char *dataset_class_name(const Dataset *ds, int class_id);

// Controlled operations on a validated Dataset
void shuffle_dataset(Dataset *ds);
void shuffle_range(Dataset *ds, int start_idx, int count);
void get_batch(const Dataset *ds, int start_idx, int batch_size,
               Tensor *batch_images, int *batch_labels);

// Opt-in augmentation policy (default OFF).
// dataset_height() and dataset_width() reflect the effective output crop size.
int dataset_set_augment(Dataset *ds, AugmentConfig cfg);
int dataset_copy_augment(Dataset *dst, const Dataset *src);
int dataset_augment_enabled(const Dataset *ds);
int dataset_eval_crop_count(const Dataset *ds);

// Augmentation-aware batch fetchers used by Network:
//   - get_batch_train:     stochastic random flip/crop when enabled, raw copy when OFF.
//   - get_batch_eval_crop: deterministic view crop_id in [0 .. dataset_eval_crop_count - 1].
void get_batch_train(const Dataset *ds, int start_idx, int batch_size,
                     Tensor *batch_images, int *batch_labels);
void get_batch_eval_crop(const Dataset *ds, int start_idx, int batch_size,
                         int crop_id,
                         Tensor *batch_images, int *batch_labels);

// ---------------------------------------------------------------------------
// 2. Single-Image Prediction Entry Point (unlabeled single sample, N = 1)
// ---------------------------------------------------------------------------
// Validates raw uint8 HWC bytes (raw_len must equal src_h * src_w * src_c),
// optionally inverts bright-background polarity (auto_invert = 1 for dark-bg
// digit models, 0 for natural RGB models), optionally applies aspect-preserving
// letterbox bilinear resize to (target_h, target_w), and normalizes pixels into
// a guaranteed NHWC [-0.5, 0.5] Sample.
Sample *preprocess_image(const unsigned char *raw_pixels, size_t raw_len,
                         int src_h, int src_w, int src_c,
                         int target_h, int target_w,
                         int auto_invert);
void free_sample(Sample *sample);

// Safe read-only getters for Sample (used by Network's inference entry gate)
int sample_height(const Sample *s);
int sample_width(const Sample *s);
int sample_channels(const Sample *s);
const Tensor *sample_tensor(const Sample *s);

#endif
