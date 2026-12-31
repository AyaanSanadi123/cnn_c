#ifndef AUGMENT_H
#define AUGMENT_H

#include "cnn/tensor/tensor.h"

// Opt-in data augmentation policy owned by Dataset (default: all 0 = OFF).
// Supports two spatial cropping modes (mutually exclusive when enabled == 1):
//   1. Pad-and-Crop:     crop_pad > 0, crop_h == 0, crop_w == 0
//                        (e.g. CIFAR-10 32x32 padded by 4px -> 32x32 crop)
//   2. Crop-from-Larger: crop_pad == 0, crop_h > 0, crop_w > 0
//                        (e.g. AlexNet 256x256 -> 224x224 crop)
typedef struct {
    int enabled;       // master toggle: 0 = OFF (raw train & test), 1 = ON (random train, TTA test)
    int random_hflip;  // 1 = 50% horizontal mirror in train; adds mirrored views in test TTA
    int crop_pad;      // border padding in pixels for pad-and-crop mode (0 = disabled)
    int crop_h;        // target crop height for crop-from-larger mode (0 = keep full H)
    int crop_w;        // target crop width  for crop-from-larger mode (0 = keep full W)
} AugmentConfig;

// Returns a clean all-zero (OFF) AugmentConfig.
AugmentConfig augment_config_none(void);

// Validates cfg against a dataset's raw image shape (src_h, src_w, src_c).
// Returns 1 if valid, 0 if any field is out of range or ambiguous.
int augment_config_validate(AugmentConfig cfg, int src_h, int src_w, int src_c);

// Effective output image height/width produced after applying cfg.
int augment_output_height(AugmentConfig cfg, int src_h);
int augment_output_width(AugmentConfig cfg, int src_w);

// Number of deterministic views evaluated per image in test TTA:
//   1 (aug OFF or no-op), 2 (hflip only), 5 (crop only), or 10 (crop + hflip).
int augment_eval_crop_count(AugmentConfig cfg, int src_h, int src_w);

// Training path: extracts one view of src[sample_idx] into dst[dst_idx].
// When cfg.enabled == 1, rolls fresh (flip, dy, dx) on the fly (zero extra storage).
void augment_sample_train(const Tensor *src, int sample_idx,
                          Tensor *dst, int dst_idx,
                          AugmentConfig cfg);

// Evaluation path: extracts deterministic view crop_id in [0 .. augment_eval_crop_count - 1]
// of src[sample_idx] into dst[dst_idx].
void augment_sample_eval_crop(const Tensor *src, int sample_idx,
                              Tensor *dst, int dst_idx,
                              int crop_id,
                              AugmentConfig cfg);

#endif
