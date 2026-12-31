#include <stdlib.h>
#include "tests/test_common.h"
#include "cnn/data_engine/augment.h"

// Helper: creates a 1-sample (H x W x C) tensor where every pixel (h, w, c) has a
// unique deterministic value so any flip or crop shift can be verified pixel-by-pixel.
static Tensor *make_tagged_image(int H, int W, int C) {
    Tensor *t = create_tensor(1, H, W, C);
    for (int h = 0; h < H; h++) {
        for (int w = 0; w < W; w++) {
            for (int c = 0; c < C; c++) {
                size_t idx = tensor_idx(t, 0, h, w, c);
                t->data[idx] = (real_t)(h * 100 + w * 10 + c + 1);
            }
        }
    }
    return t;
}

static void test_augment_config_guards_and_crop_counts(void) {
    // Step 1: Default config is all-zero OFF and yields 1 eval crop.
    AugmentConfig off = augment_config_none();
    TEST_CHECK(off.enabled == 0 && off.random_hflip == 0 &&
               off.crop_pad == 0 && off.crop_h == 0 && off.crop_w == 0,
               "augment_config_none returns all-zero OFF config");
    TEST_CHECK(augment_config_validate(off, 32, 32, 3) == 1, "OFF config is valid");
    TEST_CHECK(augment_eval_crop_count(off, 32, 32) == 1, "OFF config has 1 eval view");
    TEST_CHECK(augment_output_height(off, 32) == 32 && augment_output_width(off, 32) == 32,
               "OFF config preserves source H and W");

    // Step 2: Reject invalid source dims, non-boolean toggles, negative params, and ambiguous modes.
    AugmentConfig bad = augment_config_none();
    bad.enabled = 1;
    TEST_CHECK(augment_config_validate(bad, 0, 32, 3) == 0, "reject src_h == 0");
    TEST_CHECK(augment_config_validate(bad, 32, 32, 0) == 0, "reject src_c == 0");

    bad = augment_config_none();
    bad.enabled = 2;
    TEST_CHECK(augment_config_validate(bad, 32, 32, 3) == 0, "reject enabled == 2");

    bad = augment_config_none();
    bad.enabled = 1;
    bad.random_hflip = -1;
    TEST_CHECK(augment_config_validate(bad, 32, 32, 3) == 0, "reject random_hflip == -1");

    bad = augment_config_none();
    bad.enabled = 1;
    bad.crop_pad = -2;
    TEST_CHECK(augment_config_validate(bad, 32, 32, 3) == 0, "reject negative crop_pad");

    bad = augment_config_none();
    bad.enabled = 1;
    bad.crop_pad = 4;
    bad.crop_h = 28;
    bad.crop_w = 28;
    TEST_CHECK(augment_config_validate(bad, 32, 32, 3) == 0,
               "reject setting both crop_pad and crop_h/crop_w");

    bad = augment_config_none();
    bad.enabled = 1;
    bad.crop_h = 28;
    bad.crop_w = 0;
    TEST_CHECK(augment_config_validate(bad, 32, 32, 3) == 0,
               "reject crop_h > 0 with crop_w == 0");

    bad = augment_config_none();
    bad.enabled = 1;
    bad.crop_h = 33;
    bad.crop_w = 32;
    TEST_CHECK(augment_config_validate(bad, 32, 32, 3) == 0,
               "reject crop_h > src_h");

    // Step 3: Verify exact eval crop counts: 1, 2, 5, and 10.
    AugmentConfig hflip_only = augment_config_none();
    hflip_only.enabled = 1;
    hflip_only.random_hflip = 1;
    TEST_CHECK(augment_config_validate(hflip_only, 32, 32, 3) == 1, "hflip-only config valid");
    TEST_CHECK(augment_eval_crop_count(hflip_only, 32, 32) == 2, "hflip-only gives 2 eval views");

    AugmentConfig pad_only = augment_config_none();
    pad_only.enabled = 1;
    pad_only.crop_pad = 4;
    TEST_CHECK(augment_config_validate(pad_only, 32, 32, 3) == 1, "pad-only config valid");
    TEST_CHECK(augment_eval_crop_count(pad_only, 32, 32) == 5, "pad-only gives 5 eval views");

    AugmentConfig pad_and_flip = pad_only;
    pad_and_flip.random_hflip = 1;
    TEST_CHECK(augment_eval_crop_count(pad_and_flip, 32, 32) == 10, "pad+hflip gives 10 eval views");

    AugmentConfig alex = augment_config_none();
    alex.enabled = 1;
    alex.random_hflip = 1;
    alex.crop_h = 224;
    alex.crop_w = 224;
    TEST_CHECK(augment_config_validate(alex, 256, 256, 3) == 1, "AlexNet 256->224 config valid");
    TEST_CHECK(augment_output_height(alex, 256) == 224 && augment_output_width(alex, 256) == 224,
               "AlexNet 256->224 reports output shape 224x224");
    TEST_CHECK(augment_eval_crop_count(alex, 256, 256) == 10, "AlexNet 256->224 gives 10 eval views");
}

static void test_augment_hflip_and_pad_crop_exact(void) {
    // Step 1: Verify exact horizontal mirror (crop_id = 0 original, crop_id = 1 mirrored).
    Tensor *src = make_tagged_image(3, 4, 2);
    Tensor *dst = create_tensor(1, 3, 4, 2);

    AugmentConfig hflip = augment_config_none();
    hflip.enabled = 1;
    hflip.random_hflip = 1;

    augment_sample_eval_crop(src, 0, dst, 0, 0, hflip);
    for (int h = 0; h < 3; h++) {
        for (int w = 0; w < 4; w++) {
            for (int c = 0; c < 2; c++) {
                size_t idx = tensor_idx(src, 0, h, w, c);
                TEST_NEAR(dst->data[idx], src->data[idx], 1e-6f, "hflip crop 0 matches original");
            }
        }
    }

    augment_sample_eval_crop(src, 0, dst, 0, 1, hflip);
    for (int h = 0; h < 3; h++) {
        for (int w = 0; w < 4; w++) {
            for (int c = 0; c < 2; c++) {
                size_t d_idx = tensor_idx(dst, 0, h, w, c);
                size_t s_idx = tensor_idx(src, 0, h, 3 - w, c);
                TEST_NEAR(dst->data[d_idx], src->data[s_idx], 1e-6f, "hflip crop 1 mirrors columns");
            }
        }
    }

    // Step 2: Verify pad-and-crop (pad = 1 -> max_dy = 2, max_dx = 2).
    // Crop 0 (top-left, dy=0, dx=0): row 0 and col 0 are out-of-bounds -> 0.0f; (1,1) maps to src(0,0).
    // Crop 4 (center, dy=1, dx=1): exact identity copy of original image.
    // Crop 9 (flipped center, dy=1, dx=1, flip=1): exact horizontal mirror of original image.
    AugmentConfig pad_cfg = augment_config_none();
    pad_cfg.enabled = 1;
    pad_cfg.random_hflip = 1;
    pad_cfg.crop_pad = 1;

    augment_sample_eval_crop(src, 0, dst, 0, 0, pad_cfg);
    TEST_NEAR(dst->data[tensor_idx(dst, 0, 0, 0, 0)], 0.0f, 1e-6f, "pad crop 0 top-left corner is 0.0f");
    TEST_NEAR(dst->data[tensor_idx(dst, 0, 0, 2, 1)], 0.0f, 1e-6f, "pad crop 0 top border is 0.0f");
    TEST_NEAR(dst->data[tensor_idx(dst, 0, 2, 0, 0)], 0.0f, 1e-6f, "pad crop 0 left border is 0.0f");
    TEST_NEAR(dst->data[tensor_idx(dst, 0, 1, 1, 0)],
              src->data[tensor_idx(src, 0, 0, 0, 0)], 1e-6f,
              "pad crop 0 (1,1) maps to src(0,0)");

    // Crop 5 (flipped top-left): top row is 0.0f, RIGHT border (w = 3) is 0.0f!
    augment_sample_eval_crop(src, 0, dst, 0, 5, pad_cfg);
    TEST_NEAR(dst->data[tensor_idx(dst, 0, 1, 3, 0)], 0.0f, 1e-6f,
              "pad crop 5 mirrors left padding to right border");
    TEST_NEAR(dst->data[tensor_idx(dst, 0, 1, 2, 0)],
              src->data[tensor_idx(src, 0, 0, 0, 0)], 1e-6f,
              "pad crop 5 (1,2) maps to src(0,0)");

    // Crop 4 (center) == original; Crop 9 (flipped center) == mirrored original.
    augment_sample_eval_crop(src, 0, dst, 0, 4, pad_cfg);
    TEST_NEAR(dst->data[tensor_idx(dst, 0, 0, 0, 0)],
              src->data[tensor_idx(src, 0, 0, 0, 0)], 1e-6f,
              "pad crop 4 (center) equals original");
    augment_sample_eval_crop(src, 0, dst, 0, 9, pad_cfg);
    TEST_NEAR(dst->data[tensor_idx(dst, 0, 0, 0, 0)],
              src->data[tensor_idx(src, 0, 0, 3, 0)], 1e-6f,
              "pad crop 9 (flipped center) mirrors original");

    free_tensor(src);
    free_tensor(dst);
}

static void test_augment_crop_from_larger_10crop_and_train(void) {
    srand(42);

    // Step 1: 6x6x1 source -> 4x4x1 crop (max_dy = 2, max_dx = 2, exact AlexNet geometry).
    Tensor *src = make_tagged_image(6, 6, 1);
    Tensor *dst = create_tensor(1, 4, 4, 1);

    AugmentConfig cfg = augment_config_none();
    cfg.enabled = 1;
    cfg.random_hflip = 1;
    cfg.crop_h = 4;
    cfg.crop_w = 4;

    // Verify all 5 unflipped crops (0..4) top-left corner pixel matches expected (dy, dx):
    int exp_dy[5] = {0, 0, 2, 2, 1};
    int exp_dx[5] = {0, 2, 0, 2, 1};
    for (int pos = 0; pos < 5; pos++) {
        augment_sample_eval_crop(src, 0, dst, 0, pos, cfg);
        real_t got = dst->data[tensor_idx(dst, 0, 0, 0, 0)];
        real_t exp = src->data[tensor_idx(src, 0, exp_dy[pos], exp_dx[pos], 0)];
        TEST_NEAR(got, exp, 1e-6f, "crop-from-larger corner/center top-left matches (dy, dx)");

        // Flipped partner (pos + 5): dst(0, 0) must equal unflipped crop's dst(0, 3) = src(dy, dx + 3).
        augment_sample_eval_crop(src, 0, dst, 0, pos + 5, cfg);
        real_t got_f = dst->data[tensor_idx(dst, 0, 0, 0, 0)];
        real_t exp_f = src->data[tensor_idx(src, 0, exp_dy[pos], exp_dx[pos] + 3, 0)];
        TEST_NEAR(got_f, exp_f, 1e-6f, "flipped crop-from-larger mirrors patch horizontally");
    }

    // Step 2: Verify augment_sample_train produces multiple distinct random views over 64 rolls
    // and never mutates the source tensor.
    int saw_different = 0;
    augment_sample_train(src, 0, dst, 0, cfg);
    real_t first_px = dst->data[tensor_idx(dst, 0, 0, 0, 0)];
    for (int t = 0; t < 64; t++) {
        augment_sample_train(src, 0, dst, 0, cfg);
        if (dst->data[tensor_idx(dst, 0, 0, 0, 0)] != first_px) {
            saw_different = 1;
            break;
        }
    }
    TEST_CHECK(saw_different == 1, "augment_sample_train samples varied random crops/flips");
    TEST_NEAR(src->data[tensor_idx(src, 0, 0, 0, 0)], 1.0f, 1e-6f,
              "source tensor remains completely untouched");

    free_tensor(src);
    free_tensor(dst);
}

int main(void) {
    test_augment_config_guards_and_crop_counts();
    test_augment_hflip_and_pad_crop_exact();
    test_augment_crop_from_larger_10crop_and_train();
    return TEST_SUMMARY("Unit: Augment");
}
