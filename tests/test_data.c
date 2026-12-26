#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cnn/data_engine/dataset.h"

// ===========================================================================
// Minimal Test Framework Helpers
// ===========================================================================

static int g_tests_passed = 0;
static int g_tests_failed = 0;

static void check_cond(int cond, const char *msg, int line) {
    if (cond) {
        g_tests_passed += 1;
    } else {
        fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
        g_tests_failed += 1;
    }
}

#define CHECK(expr) check_cond((expr) != 0, #expr, __LINE__)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void join_path(char *out, size_t out_size, const char *dir, const char *name) {
    snprintf(out, out_size, "%s/%s", dir, name);
}

static int approx_eq(real_t a, real_t b, real_t tol) {
    real_t diff = a - b;
    if (diff < 0.0f) {
        diff = -diff;
    }
    if (diff <= tol) {
        return 1;
    }
    return 0;
}

// ===========================================================================
// Suite 1: Dataset* Unit Tests (load_cnnd_dataset, getters, shuffle, get_batch)
// ===========================================================================

static void test_dataset_valid_and_getters(const char *fixture_dir) {
    printf("[Suite 1] Dataset* loading, getters, pixel math, shuffle & get_batch...\n");
    char path[512];

    // 1A: Grayscale IDX-packed .cnnd with NO class names
    join_path(path, sizeof(path), fixture_dir, "idx_gray.cnnd");
    Dataset *gray = load_cnnd_dataset(path);
    CHECK(gray != NULL);
    if (gray != NULL) {
        CHECK(dataset_count(gray) == 4);
        CHECK(dataset_height(gray) == 4);
        CHECK(dataset_width(gray) == 4);
        CHECK(dataset_channels(gray) == 1);
        CHECK(dataset_num_classes(gray) == 3);
        CHECK(dataset_class_name(gray, 0) == NULL);
        CHECK(dataset_class_name(gray, -1) == NULL);
        CHECK(dataset_class_name(gray, 3) == NULL);

        // Verify exact pixel normalization (img0=0 -> -0.5, img1=128, img2=255 -> +0.5)
        Tensor *bx = create_tensor(4, 4, 4, 1);
        int by[4] = {-1, -1, -1, -1};
        get_batch(gray, 0, 4, bx, by);
        CHECK(by[0] == 0 && by[1] == 1 && by[2] == 2 && by[3] == 0);
        CHECK(approx_eq(bx->data[tensor_idx(bx, 0, 0, 0, 0)], -0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 1, 2, 3, 0)], (128.0f / 255.0f) - 0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 2, 3, 3, 0)], 0.5f, 1e-5f));
        free_tensor(bx);
        free_dataset(gray);
    }

    // 1B: Multi-file CIFAR RGB .cnnd (CHW -> NHWC verified per channel) + embedded class names
    join_path(path, sizeof(path), fixture_dir, "cifar_rgb.cnnd");
    Dataset *rgb = load_cnnd_dataset(path);
    CHECK(rgb != NULL);
    if (rgb != NULL) {
        CHECK(dataset_count(rgb) == 3);
        CHECK(dataset_height(rgb) == 32);
        CHECK(dataset_width(rgb) == 32);
        CHECK(dataset_channels(rgb) == 3);
        CHECK(dataset_num_classes(rgb) == 3);
        CHECK(dataset_class_name(rgb, 0) != NULL && strcmp(dataset_class_name(rgb, 0), "airplane") == 0);
        CHECK(dataset_class_name(rgb, 1) != NULL && strcmp(dataset_class_name(rgb, 1), "automobile") == 0);
        CHECK(dataset_class_name(rgb, 2) != NULL && strcmp(dataset_class_name(rgb, 2), "bird") == 0);
        CHECK(dataset_class_name(rgb, -1) == NULL);
        CHECK(dataset_class_name(rgb, 3) == NULL);

        Tensor *bx = create_tensor(3, 32, 32, 3);
        int by[3] = {-1, -1, -1};
        get_batch(rgb, 0, 3, bx, by);
        CHECK(by[0] == 1 && by[1] == 0 && by[2] == 2);

        // img 0: R=255, G=0, B=128 everywhere
        CHECK(approx_eq(bx->data[tensor_idx(bx, 0, 0, 0, 0)], 0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 0, 0, 0, 1)], -0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 0, 0, 0, 2)], (128.0f / 255.0f) - 0.5f, 1e-5f));
        // img 1: R=0, G=255, B=0 everywhere
        CHECK(approx_eq(bx->data[tensor_idx(bx, 1, 31, 31, 0)], -0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 1, 31, 31, 1)], 0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 1, 31, 31, 2)], -0.5f, 1e-5f));
        // img 2: R=10, G=20, B=30 everywhere
        CHECK(approx_eq(bx->data[tensor_idx(bx, 2, 15, 16, 0)], (10.0f / 255.0f) - 0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 2, 15, 16, 1)], (20.0f / 255.0f) - 0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 2, 15, 16, 2)], (30.0f / 255.0f) - 0.5f, 1e-5f));

        // Guard checks on get_batch (must safely no-op without modifying sentinel)
        int sentinel_lbl = 777;
        get_batch(rgb, -1, 1, bx, &sentinel_lbl);
        CHECK(sentinel_lbl == 777);
        get_batch(rgb, 0, 0, bx, &sentinel_lbl);
        CHECK(sentinel_lbl == 777);
        get_batch(rgb, 2, 2, bx, &sentinel_lbl);
        CHECK(sentinel_lbl == 777);
        get_batch(NULL, 0, 1, bx, &sentinel_lbl);
        CHECK(sentinel_lbl == 777);

        free_tensor(bx);
        free_dataset(rgb);
    }

    // 1C: IDX4 NCHW-packed -> NHWC verified + >256 classes (500 classes, big-endian int32)
    join_path(path, sizeof(path), fixture_dir, "idx4_nchw_500cls.cnnd");
    Dataset *hi = load_cnnd_dataset(path);
    CHECK(hi != NULL);
    if (hi != NULL) {
        CHECK(dataset_count(hi) == 4);
        CHECK(dataset_height(hi) == 4);
        CHECK(dataset_width(hi) == 4);
        CHECK(dataset_channels(hi) == 3);
        CHECK(dataset_num_classes(hi) == 500);

        Tensor *bx = create_tensor(4, 4, 4, 3);
        int by[4] = {-1, -1, -1, -1};
        get_batch(hi, 0, 4, bx, by);
        CHECK(by[0] == 0 && by[1] == 255 && by[2] == 256 && by[3] == 499);
        // img 0 was packed from planar CHW with R=200, G=100, B=50
        CHECK(approx_eq(bx->data[tensor_idx(bx, 0, 2, 1, 0)], (200.0f / 255.0f) - 0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 0, 2, 1, 1)], (100.0f / 255.0f) - 0.5f, 1e-5f));
        CHECK(approx_eq(bx->data[tensor_idx(bx, 0, 2, 1, 2)], (50.0f / 255.0f) - 0.5f, 1e-5f));
        free_tensor(bx);
        free_dataset(hi);
    }

    // 1D: NULL-safety across all Dataset getters & operations
    free_dataset(NULL);
    CHECK(dataset_count(NULL) == 0);
    CHECK(dataset_height(NULL) == 0);
    CHECK(dataset_width(NULL) == 0);
    CHECK(dataset_channels(NULL) == 0);
    CHECK(dataset_num_classes(NULL) == 0);
    CHECK(dataset_class_name(NULL, 0) == NULL);
    shuffle_dataset(NULL);
    shuffle_range(NULL, 0, 10);

    // 1E: shuffle_range isolation + permutation bijection + image/label pairing lock
    // Fixture has 100 samples where sample i has label == i and pixel value == i (0..99).
    join_path(path, sizeof(path), fixture_dir, "shuffle_100.cnnd");
    Dataset *shuf = load_cnnd_dataset(path);
    CHECK(shuf != NULL);
    if (shuf != NULL) {
        srand(12345);
        // Invalid ranges must safely no-op
        shuffle_range(shuf, -1, 10);
        shuffle_range(shuf, 95, 10);
        shuffle_range(shuf, 0, 1);

        // Shuffle ONLY [0..80), leaving validation slice [80..100) untouched
        shuffle_range(shuf, 0, 80);

        Tensor *bx = create_tensor(100, 2, 2, 1);
        int by[100];
        get_batch(shuf, 0, 100, bx, by);

        // Check validation slice [80..100) is 100% intact and in exact original order
        int val_intact = 1;
        for (int i = 80; i < 100; i++) {
            if (by[i] != i) {
                val_intact = 0;
            }
        }
        CHECK(val_intact == 1);

        // Check training slice [0..80) is a bijection of 0..79, actually moved, and image matches label
        int seen[80];
        memset(seen, 0, sizeof(seen));
        int moved = 0;
        int pairs_match = 1;
        for (int i = 0; i < 80; i++) {
            int lbl = by[i];
            if (lbl < 0 || lbl >= 80) {
                pairs_match = 0;
            } else {
                seen[lbl] += 1;
                real_t expected_px = ((real_t)lbl / 255.0f) - 0.5f;
                real_t actual_px = bx->data[tensor_idx(bx, i, 0, 0, 0)];
                if (!approx_eq(actual_px, expected_px, 1e-5f)) {
                    pairs_match = 0;
                }
            }
            if (lbl != i) {
                moved += 1;
            }
        }
        int all_once = 1;
        for (int i = 0; i < 80; i++) {
            if (seen[i] != 1) {
                all_once = 0;
            }
        }
        CHECK(all_once == 1);
        CHECK(moved > 0);
        CHECK(pairs_match == 1);

        // Full shuffle_dataset covers all 100 samples as a bijection
        shuffle_dataset(shuf);
        get_batch(shuf, 0, 100, bx, by);
        int seen_all[100];
        memset(seen_all, 0, sizeof(seen_all));
        int all100_ok = 1;
        for (int i = 0; i < 100; i++) {
            if (by[i] < 0 || by[i] >= 100) {
                all100_ok = 0;
            } else {
                seen_all[by[i]] += 1;
            }
        }
        for (int i = 0; i < 100; i++) {
            if (seen_all[i] != 1) {
                all100_ok = 0;
            }
        }
        CHECK(all100_ok == 1);

        free_tensor(bx);
        free_dataset(shuf);
    }
}

// ===========================================================================
// Suite 2: Sample* & preprocess_image Unit Tests
// ===========================================================================

static void test_sample_preprocess(void) {
    printf("[Suite 2] Sample* & preprocess_image (passthrough, polarity, letterbox, edges)...\n");

    // 2A: Direct passthrough (src == target, RGB 4x4x3, auto_invert = 0)
    unsigned char rgb_raw[4 * 4 * 3];
    for (int i = 0; i < 4 * 4; i++) {
        rgb_raw[i * 3 + 0] = 255;
        rgb_raw[i * 3 + 1] = 0;
        rgb_raw[i * 3 + 2] = 128;
    }
    Sample *s_rgb = preprocess_image(rgb_raw, sizeof(rgb_raw), 4, 4, 3, 4, 4, 0);
    CHECK(s_rgb != NULL);
    if (s_rgb != NULL) {
        CHECK(sample_height(s_rgb) == 4);
        CHECK(sample_width(s_rgb) == 4);
        CHECK(sample_channels(s_rgb) == 3);
        const Tensor *t = sample_tensor(s_rgb);
        CHECK(t != NULL && t->N == 1 && t->H == 4 && t->W == 4 && t->C == 3);
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 2, 1, 0)], 0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 2, 1, 1)], -0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 2, 1, 2)], (128.0f / 255.0f) - 0.5f, 1e-5f));
        free_sample(s_rgb);
    }

    // 2B: Polarity inversion (white bg=240, dark ink=10)
    unsigned char white_bg[16];
    memset(white_bg, 240, sizeof(white_bg));
    white_bg[5] = 10;

    // auto_invert = 1 -> flips to bg=15, ink=245
    Sample *s_inv = preprocess_image(white_bg, sizeof(white_bg), 4, 4, 1, 4, 4, 1);
    CHECK(s_inv != NULL);
    if (s_inv != NULL) {
        const Tensor *t = sample_tensor(s_inv);
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 0, 0, 0)], (15.0f / 255.0f) - 0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 1, 1, 0)], (245.0f / 255.0f) - 0.5f, 1e-5f));
        free_sample(s_inv);
    }

    // auto_invert = 5 (non-zero truthy) -> also flips!
    Sample *s_inv5 = preprocess_image(white_bg, sizeof(white_bg), 4, 4, 1, 4, 4, 5);
    CHECK(s_inv5 != NULL);
    if (s_inv5 != NULL) {
        const Tensor *t = sample_tensor(s_inv5);
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 0, 0, 0)], (15.0f / 255.0f) - 0.5f, 1e-5f));
        free_sample(s_inv5);
    }

    // auto_invert = 0 -> stays bright (240)
    Sample *s_noinv = preprocess_image(white_bg, sizeof(white_bg), 4, 4, 1, 4, 4, 0);
    CHECK(s_noinv != NULL);
    if (s_noinv != NULL) {
        const Tensor *t = sample_tensor(s_noinv);
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 0, 0, 0)], (240.0f / 255.0f) - 0.5f, 1e-5f));
        free_sample(s_noinv);
    }

    // Dark bg=10, white ink=240 with auto_invert = 1 -> untouched!
    unsigned char dark_bg[16];
    memset(dark_bg, 10, sizeof(dark_bg));
    dark_bg[5] = 240;
    Sample *s_dark = preprocess_image(dark_bg, sizeof(dark_bg), 4, 4, 1, 4, 4, 1);
    CHECK(s_dark != NULL);
    if (s_dark != NULL) {
        const Tensor *t = sample_tensor(s_dark);
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 0, 0, 0)], (10.0f / 255.0f) - 0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 1, 1, 0)], (240.0f / 255.0f) - 0.5f, 1e-5f));
        free_sample(s_dark);
    }

    // 2C: Pre-letterbox polarity check (narrow 100x20 white image -> 28x28)
    // Mean of original is 250 (>127), even though after letterboxing into 28x28 most pixels are black bars.
    unsigned char *tall_white = malloc(100 * 20);
    CHECK(tall_white != NULL);
    memset(tall_white, 250, 100 * 20);
    Sample *s_tall = preprocess_image(tall_white, 100 * 20, 100, 20, 1, 28, 28, 1);
    CHECK(s_tall != NULL);
    if (s_tall != NULL) {
        const Tensor *t = sample_tensor(s_tall);
        // Center pixel should be inverted to (255 - 250) = 5, NOT left at 250!
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 14, 14, 0)], (5.0f / 255.0f) - 0.5f, 1e-2f));
        // Left/right letterbox bars should remain pure black (-0.5f)
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 14, 0, 0)], -0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 14, 27, 0)], -0.5f, 1e-5f));
        free_sample(s_tall);
    }
    free(tall_white);

    // 2D: Landscape letterbox (40x80 solid 200 -> 28x28): top/bottom bars must be -0.5f, center ~200
    unsigned char *land = malloc(40 * 80);
    CHECK(land != NULL);
    memset(land, 200, 40 * 80);
    Sample *s_land = preprocess_image(land, 40 * 80, 40, 80, 1, 28, 28, 0);
    CHECK(s_land != NULL);
    if (s_land != NULL) {
        const Tensor *t = sample_tensor(s_land);
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 0, 14, 0)], -0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 27, 14, 0)], -0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 14, 14, 0)], (200.0f / 255.0f) - 0.5f, 1e-2f));
        free_sample(s_land);
    }
    free(land);

    // 2E: Portrait letterbox (80x40 solid 180 -> 28x28): left/right bars must be -0.5f, center ~180
    unsigned char *port = malloc(80 * 40);
    CHECK(port != NULL);
    memset(port, 180, 80 * 40);
    Sample *s_port = preprocess_image(port, 80 * 40, 80, 40, 1, 28, 28, 0);
    CHECK(s_port != NULL);
    if (s_port != NULL) {
        const Tensor *t = sample_tensor(s_port);
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 14, 0, 0)], -0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 14, 27, 0)], -0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 14, 14, 0)], (180.0f / 255.0f) - 0.5f, 1e-2f));
        free_sample(s_port);
    }
    free(port);

    // 2F: Extreme aspect ratios & 1x1 upscale (no divide-by-zero or OOB)
    unsigned char strip[100];
    memset(strip, 150, sizeof(strip));
    Sample *s_1x100 = preprocess_image(strip, 100, 1, 100, 1, 28, 28, 0);
    Sample *s_100x1 = preprocess_image(strip, 100, 100, 1, 1, 28, 28, 0);
    unsigned char one_px[3] = {100, 150, 200};
    Sample *s_1x1   = preprocess_image(one_px, 3, 1, 1, 3, 8, 8, 0);
    CHECK(s_1x100 != NULL);
    CHECK(s_100x1 != NULL);
    CHECK(s_1x1 != NULL);
    if (s_1x1 != NULL) {
        const Tensor *t = sample_tensor(s_1x1);
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 4, 4, 0)], (100.0f / 255.0f) - 0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 4, 4, 1)], (150.0f / 255.0f) - 0.5f, 1e-5f));
        CHECK(approx_eq(t->data[tensor_idx(t, 0, 4, 4, 2)], (200.0f / 255.0f) - 0.5f, 1e-5f));
    }
    free_sample(s_1x100);
    free_sample(s_100x1);
    free_sample(s_1x1);

    // 2G: Invalid inputs & NULL safety
    CHECK(preprocess_image(NULL, 16, 4, 4, 1, 4, 4, 0) == NULL);
    CHECK(preprocess_image(white_bg, 15, 4, 4, 1, 4, 4, 0) == NULL); // raw_len - 1
    CHECK(preprocess_image(white_bg, 17, 4, 4, 1, 4, 4, 0) == NULL); // raw_len + 1
    CHECK(preprocess_image(white_bg, 16, 0, 4, 1, 4, 4, 0) == NULL);
    CHECK(preprocess_image(white_bg, 16, 4, -4, 1, 4, 4, 0) == NULL);
    CHECK(preprocess_image(white_bg, 16, 4, 4, 1, 0, 4, 0) == NULL);
    CHECK(preprocess_image(white_bg, 16, 1000000, 1000000, 1000000, 4, 4, 0) == NULL);

    free_sample(NULL);
    CHECK(sample_height(NULL) == 0);
    CHECK(sample_width(NULL) == 0);
    CHECK(sample_channels(NULL) == 0);
    CHECK(sample_tensor(NULL) == NULL);
}

// ===========================================================================
// Suite 3: Adversarial & Malformed .cnnd Gatekeeper Tests
// ===========================================================================

static void test_corrupt_cnnd_rejections(const char *fixture_dir) {
    printf("[Suite 3] Adversarial & malformed .cnnd gatekeeper rejections...\n");
    char path[512];

    CHECK(load_cnnd_dataset(NULL) == NULL);
    join_path(path, sizeof(path), fixture_dir, "does_not_exist.cnnd");
    CHECK(load_cnnd_dataset(path) == NULL);

    const char *bad_files[] = {
        "bad_empty.cnnd",
        "bad_short_hdr.cnnd",
        "bad_magic.cnnd",
        "bad_version0.cnnd",
        "bad_version2.cnnd",
        "bad_layout1.cnnd",
        "bad_layout99.cnnd",
        "bad_pixel_type.cnnd",
        "bad_reserved.cnnd",
        "bad_zero_n.cnnd",
        "bad_neg_h.cnnd",
        "bad_zero_cls.cnnd",
        "bad_neg_names_bytes.cnnd",
        "bad_overflow_dims.cnnd",
        "bad_trunc_1b.cnnd",
        "bad_extra_1b.cnnd",
        "bad_names_no_nul.cnnd",
        "bad_names_empty.cnnd",
        "bad_names_too_few.cnnd",
        "bad_names_too_many.cnnd",
        "bad_label_neg.cnnd",
        "bad_label_eq_k.cnnd",
        "bad_label_huge.cnnd",
        "bad_label_highbit.cnnd"
    };

    int num_bad = (int)(sizeof(bad_files) / sizeof(bad_files[0]));
    for (int i = 0; i < num_bad; i++) {
        join_path(path, sizeof(path), fixture_dir, bad_files[i]);
        Dataset *ds = load_cnnd_dataset(path);
        if (ds != NULL) {
            fprintf(stderr, "FAIL: gatekeeper accepted corrupt file: %s\n", bad_files[i]);
            free_dataset(ds);
            g_tests_failed += 1;
        } else {
            g_tests_passed += 1;
        }
    }
}

// ===========================================================================
// Suite 4: Stress, Memory-Leak & Throughput Tests
// ===========================================================================

static void test_stress_and_throughput(const char *fixture_dir) {
    printf("[Suite 4] Stress, throughput & memory-safety tests...\n");
    char path[512];

    // 4A: Large 10,000 x 32x32x3 RGB .cnnd (~30.7 MB file -> ~122.9 MB float Tensor)
    join_path(path, sizeof(path), fixture_dir, "stress_10k_rgb.cnnd");
    double t0 = now_sec();
    Dataset *big = load_cnnd_dataset(path);
    double t1 = now_sec();
    CHECK(big != NULL);
    if (big != NULL) {
        CHECK(dataset_count(big) == 10000);
        CHECK(dataset_height(big) == 32);
        CHECK(dataset_width(big) == 32);
        CHECK(dataset_channels(big) == 3);
        CHECK(dataset_num_classes(big) == 10);

        double load_sec = t1 - t0;
        double file_mb = (double)(32 + 10000LL * 32 * 32 * 3 + 10000LL * 4) / (1024.0 * 1024.0);

        double s0 = now_sec();
        shuffle_dataset(big);
        Tensor *bx = create_tensor(32, 32, 32, 3);
        int by[32];
        int batches = dataset_count(big) / 32;
        for (int b = 0; b < batches; b++) {
            get_batch(big, b * 32, 32, bx, by);
        }
        double s1 = now_sec();

        // Spot-check finite pixels on last batch
        int all_finite = 1;
        for (int h = 0; h < 32; h++) {
            for (int w = 0; w < 32; w++) {
                for (int c = 0; c < 3; c++) {
                    real_t v = bx->data[tensor_idx(bx, 0, h, w, c)];
                    if (isnan(v) || isinf(v) || v < -0.5001f || v > 0.5001f) {
                        all_finite = 0;
                    }
                }
            }
        }
        CHECK(all_finite == 1);

        printf("  [Bench] Load 10k RGB (32x32x3): %.3f s (%.1f MB/s | %.0f imgs/s)\n",
               load_sec, file_mb / load_sec, 10000.0 / load_sec);
        printf("  [Bench] Shuffle + stream 10k imgs (batch=32): %.3f s (%.0f imgs/s)\n",
               s1 - s0, (double)(batches * 32) / (s1 - s0));

        free_tensor(bx);
        free_dataset(big);
    }

    // 4B: 1,000 embedded string class names stress
    join_path(path, sizeof(path), fixture_dir, "stress_1000_classes.cnnd");
    Dataset *cls1k = load_cnnd_dataset(path);
    CHECK(cls1k != NULL);
    if (cls1k != NULL) {
        CHECK(dataset_num_classes(cls1k) == 1000);
        int names_ok = 1;
        char expected[32];
        for (int c = 0; c < 1000; c++) {
            snprintf(expected, sizeof(expected), "class_%04d", c);
            const char *got = dataset_class_name(cls1k, c);
            if (got == NULL || strcmp(got, expected) != 0) {
                names_ok = 0;
                break;
            }
        }
        CHECK(names_ok == 1);
        CHECK(dataset_class_name(cls1k, 1000) == NULL);
        free_dataset(cls1k);
    }

    // 4C: Repeated alloc/free leak stress (200x load_cnnd_dataset + 1000x preprocess_image)
    join_path(path, sizeof(path), fixture_dir, "cifar_rgb.cnnd");
    int ds_cycles_ok = 1;
    for (int i = 0; i < 200; i++) {
        Dataset *tmp = load_cnnd_dataset(path);
        if (tmp == NULL) {
            ds_cycles_ok = 0;
            break;
        }
        free_dataset(tmp);
    }
    CHECK(ds_cycles_ok == 1);

    unsigned char buf_small[16 * 16 * 3];
    unsigned char buf_rect[48 * 24 * 1];
    memset(buf_small, 90, sizeof(buf_small));
    memset(buf_rect, 210, sizeof(buf_rect));

    int sample_cycles_ok = 1;
    for (int i = 0; i < 500; i++) {
        Sample *a = preprocess_image(buf_small, sizeof(buf_small), 16, 16, 3, 32, 32, 0);
        Sample *b = preprocess_image(buf_rect, sizeof(buf_rect), 48, 24, 1, 28, 28, 1);
        if (a == NULL || b == NULL) {
            sample_cycles_ok = 0;
            free_sample(a);
            free_sample(b);
            break;
        }
        free_sample(a);
        free_sample(b);
    }
    CHECK(sample_cycles_ok == 1);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <fixture_dir>\n", argv[0]);
        return 1;
    }

    const char *fixture_dir = argv[1];
    test_dataset_valid_and_getters(fixture_dir);
    test_sample_preprocess();
    test_corrupt_cnnd_rejections(fixture_dir);
    test_stress_and_throughput(fixture_dir);

    printf("\n=== C Data Suite Summary: %d passed, %d failed ===\n",
           g_tests_passed, g_tests_failed);

    if (g_tests_failed > 0) {
        return 1;
    }
    return 0;
}
