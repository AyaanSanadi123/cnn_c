#include "augment.h"
#include <stdlib.h>

AugmentConfig augment_config_none(void) {
    AugmentConfig cfg;
    cfg.enabled      = 0;
    cfg.random_hflip = 0;
    cfg.crop_pad     = 0;
    cfg.crop_h       = 0;
    cfg.crop_w       = 0;
    return cfg;
}

int augment_config_validate(AugmentConfig cfg, int src_h, int src_w, int src_c) {
    // Step 1: Validate raw source image dimensions.
    if (src_h <= 0 || src_w <= 0 || src_c <= 0) {
        return 0;
    }

    // Step 2: Validate boolean toggles and non-negative integer parameters.
    if (cfg.enabled != 0 && cfg.enabled != 1) {
        return 0;
    }
    if (cfg.random_hflip != 0 && cfg.random_hflip != 1) {
        return 0;
    }
    if (cfg.crop_pad < 0 || cfg.crop_h < 0 || cfg.crop_w < 0) {
        return 0;
    }

    // Step 3: When disabled, any valid non-negative fields are accepted cleanly.
    if (cfg.enabled == 0) {
        return 1;
    }

    // Step 4: Enforce mutually exclusive cropping modes (pad-and-crop vs. crop-from-larger).
    if (cfg.crop_pad > 0 && (cfg.crop_h > 0 || cfg.crop_w > 0)) {
        return 0;
    }
    if ((cfg.crop_h > 0 && cfg.crop_w == 0) || (cfg.crop_h == 0 && cfg.crop_w > 0)) {
        return 0;
    }
    if (cfg.crop_h > src_h || cfg.crop_w > src_w) {
        return 0;
    }

    return 1;
}

int augment_output_height(AugmentConfig cfg, int src_h) {
    if (cfg.enabled == 1 && cfg.crop_h > 0) {
        return cfg.crop_h;
    }
    return src_h;
}

int augment_output_width(AugmentConfig cfg, int src_w) {
    if (cfg.enabled == 1 && cfg.crop_w > 0) {
        return cfg.crop_w;
    }
    return src_w;
}

// File-local helper: resolves the output window (out_h, out_w), virtual pad,
// and maximum valid crop offsets (max_dy, max_dx) for a given config and source shape.
static void resolve_crop_geometry(AugmentConfig cfg, int src_h, int src_w,
                                  int *out_h, int *out_w,
                                  int *out_pad,
                                  int *out_max_dy, int *out_max_dx) {
    if (cfg.enabled == 0) {
        *out_h      = src_h;
        *out_w      = src_w;
        *out_pad    = 0;
        *out_max_dy = 0;
        *out_max_dx = 0;
        return;
    }

    if (cfg.crop_pad > 0) {
        *out_h      = src_h;
        *out_w      = src_w;
        *out_pad    = cfg.crop_pad;
        *out_max_dy = 2 * cfg.crop_pad;
        *out_max_dx = 2 * cfg.crop_pad;
    } else if (cfg.crop_h > 0 && cfg.crop_w > 0) {
        *out_h      = cfg.crop_h;
        *out_w      = cfg.crop_w;
        *out_pad    = 0;
        *out_max_dy = src_h - cfg.crop_h;
        *out_max_dx = src_w - cfg.crop_w;
    } else {
        *out_h      = src_h;
        *out_w      = src_w;
        *out_pad    = 0;
        *out_max_dy = 0;
        *out_max_dx = 0;
    }
}

int augment_eval_crop_count(AugmentConfig cfg, int src_h, int src_w) {
    // Step 1: When augmentation is disabled, evaluate 1 untouched view per image.
    if (cfg.enabled == 0) {
        return 1;
    }

    // Step 2: Check whether spatial cropping and/or horizontal flipping are active.
    int out_h = 0;
    int out_w = 0;
    int pad = 0;
    int max_dy = 0;
    int max_dx = 0;
    resolve_crop_geometry(cfg, src_h, src_w, &out_h, &out_w, &pad, &max_dy, &max_dx);

    int has_crop = 0;
    if (max_dy > 0 || max_dx > 0) {
        has_crop = 1;
    }

    // Step 3: Return the exact number of unique deterministic TTA views: 1, 2, 5, or 10.
    if (has_crop == 1 && cfg.random_hflip == 1) {
        return 10;
    } else if (has_crop == 1) {
        return 5;
    } else if (cfg.random_hflip == 1) {
        return 2;
    } else {
        return 1;
    }
}

// File-local core pixel kernel: extracts a single (out_h x out_w x C) view defined by
// (dy, dx, flip, pad) from src[sample_idx] into dst[dst_idx] in one pass with zero extra RAM.
// Out-of-bounds pixels in pad-and-crop mode are filled with 0.0f (neutral gray in [-0.5, 0.5]).
static void extract_crop_view(const Tensor *src, int sample_idx,
                              Tensor *dst, int dst_idx,
                              int dy, int dx, int flip, int pad,
                              int out_h, int out_w) {
    int src_h_limit = src->H;
    int src_w_limit = src->W;
    int C = src->C;

    for (int h = 0; h < out_h; h++) {
        int src_h = h + dy - pad;

        for (int w = 0; w < out_w; w++) {
            int w_eff;
            if (flip == 1) {
                w_eff = (out_w - 1) - w;
            } else {
                w_eff = w;
            }
            int src_w = w_eff + dx - pad;

            int in_bounds = 1;
            if (src_h < 0 || src_h >= src_h_limit || src_w < 0 || src_w >= src_w_limit) {
                in_bounds = 0;
            }

            for (int c = 0; c < C; c++) {
                size_t d_idx = tensor_idx(dst, dst_idx, h, w, c);
                if (in_bounds == 1) {
                    size_t s_idx = tensor_idx(src, sample_idx, src_h, src_w, c);
                    dst->data[d_idx] = src->data[s_idx];
                } else {
                    dst->data[d_idx] = 0.0f;
                }
            }
        }
    }
}

void augment_sample_train(const Tensor *src, int sample_idx,
                          Tensor *dst, int dst_idx,
                          AugmentConfig cfg) {
    // Step 1: Validate tensor pointers and sample/destination indices.
    if (src == NULL || dst == NULL) {
        return;
    }
    if (sample_idx < 0 || sample_idx >= src->N || dst_idx < 0 || dst_idx >= dst->N) {
        return;
    }

    // Step 2: Resolve output crop geometry and verify dst matches (out_h, out_w, C).
    int out_h = 0;
    int out_w = 0;
    int pad = 0;
    int max_dy = 0;
    int max_dx = 0;
    resolve_crop_geometry(cfg, src->H, src->W, &out_h, &out_w, &pad, &max_dy, &max_dx);

    if (dst->H != out_h || dst->W != out_w || dst->C != src->C) {
        return;
    }

    // Step 3: Roll fresh (flip, dy, dx) on the fly when augmentation is enabled.
    int flip = 0;
    int dy = 0;
    int dx = 0;

    if (cfg.enabled == 1) {
        if (cfg.random_hflip == 1) {
            flip = rand() % 2;
        }
        if (max_dy > 0) {
            dy = rand() % (max_dy + 1);
        }
        if (max_dx > 0) {
            dx = rand() % (max_dx + 1);
        }
    }

    // Step 4: Copy the transformed view into dst[dst_idx] in a single pass.
    extract_crop_view(src, sample_idx, dst, dst_idx, dy, dx, flip, pad, out_h, out_w);
}

void augment_sample_eval_crop(const Tensor *src, int sample_idx,
                              Tensor *dst, int dst_idx,
                              int crop_id,
                              AugmentConfig cfg) {
    // Step 1: Validate tensor pointers, indices, and crop_id range [0 .. num_crops - 1].
    if (src == NULL || dst == NULL) {
        return;
    }
    if (sample_idx < 0 || sample_idx >= src->N || dst_idx < 0 || dst_idx >= dst->N) {
        return;
    }

    int num_crops = augment_eval_crop_count(cfg, src->H, src->W);
    if (crop_id < 0 || crop_id >= num_crops) {
        return;
    }

    // Step 2: Resolve output crop geometry and verify dst matches (out_h, out_w, C).
    int out_h = 0;
    int out_w = 0;
    int pad = 0;
    int max_dy = 0;
    int max_dx = 0;
    resolve_crop_geometry(cfg, src->H, src->W, &out_h, &out_w, &pad, &max_dy, &max_dx);

    if (dst->H != out_h || dst->W != out_w || dst->C != src->C) {
        return;
    }

    // Step 3: Map crop_id deterministically to (dy, dx, flip):
    //   - K == 1: raw view (0, 0, 0)
    //   - K == 2: original (crop 0) and horizontally flipped (crop 1)
    //   - K == 5 or 10: 4 corners + center (pos = crop_id % 5), mirrored when crop_id >= 5
    int flip = 0;
    int dy = 0;
    int dx = 0;

    if (num_crops == 2) {
        if (crop_id == 1) {
            flip = 1;
        }
    } else if (num_crops == 5 || num_crops == 10) {
        int pos = crop_id % 5;
        if (pos == 0) {
            dy = 0;
            dx = 0;
        } else if (pos == 1) {
            dy = 0;
            dx = max_dx;
        } else if (pos == 2) {
            dy = max_dy;
            dx = 0;
        } else if (pos == 3) {
            dy = max_dy;
            dx = max_dx;
        } else {
            dy = max_dy / 2;
            dx = max_dx / 2;
        }

        if (num_crops == 10 && crop_id >= 5) {
            flip = 1;
        }
    }

    // Step 4: Copy the deterministic test view into dst[dst_idx].
    extract_crop_view(src, sample_idx, dst, dst_idx, dy, dx, flip, pad, out_h, out_w);
}
