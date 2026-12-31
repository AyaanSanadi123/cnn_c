#include "dataset.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

// ===========================================================================
// CNND v1 Binary Format Constants (see data/CNND_SPEC.md)
// ===========================================================================

#define CNND_HEADER_BYTES  32
#define CNND_VERSION       1
#define CNND_LAYOUT_NHWC   0
#define CNND_PIXEL_UINT8   0

// ===========================================================================
// Private Struct Definitions (hidden from all external callers)
// ===========================================================================

struct Dataset {
    Tensor *images;      // shape: (count, H, W, C) in NHWC layout, normalized to [-0.5, 0.5]
    int    *labels;      // array of length count (integer class IDs: 0 .. num_classes - 1)
    int    *order;       // shuffled index map [0..count-1] so shuffling is instant
    int     count;       // total number of samples in this dataset
    int     num_classes; // number of distinct classes declared in the .cnnd header
    char   *names_buf;   // single flat buffer holding NUL-terminated class names (or NULL)
    char  **class_names; // array of num_classes pointers into names_buf (or NULL)
    AugmentConfig aug;   // opt-in augmentation policy (default: OFF)
};

struct Sample {
    Tensor *image;       // shape: (1, H, W, C) in NHWC layout, normalized to [-0.5, 0.5]
};

typedef struct {
    int num_images;
    int rows;
    int cols;
    int channels;
    int num_classes;
    int class_names_bytes;
} CnndHeader;

// ===========================================================================
// Shared Core Gatekeeper Helpers (used identically by Training & Prediction)
// ===========================================================================

// Validates (N, H, W, C) > 0 and guarantees H * W * C and N * H * W * C
// will not overflow size_t. Returns 1 if valid, 0 otherwise.
static int validate_image_dims(int N, int H, int W, int C, size_t *out_bytes_per_img) {
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) {
        return 0;
    }

    size_t s_h = (size_t)H;
    size_t s_w = (size_t)W;
    size_t s_c = (size_t)C;

    if (s_h > SIZE_MAX / s_w) {
        return 0;
    }
    size_t hw = s_h * s_w;

    if (hw > SIZE_MAX / s_c) {
        return 0;
    }
    size_t bytes_per_img = hw * s_c;

    if ((size_t)N > SIZE_MAX / bytes_per_img) {
        return 0;
    }

    if (out_bytes_per_img != NULL) {
        *out_bytes_per_img = bytes_per_img;
    }
    return 1;
}

// Single source of truth for pixel unpacking & normalization:
// Unpacks one raw HWC (interleaved) uint8 image into slot n of a canonical
// NHWC Tensor, normalizing each pixel from [0, 255] to [-0.5, 0.5].
// Because inputs are uint8, outputs are mathematically guaranteed finite.
static void unpack_nhwc_to_tensor(const unsigned char *raw_img, Tensor *dst,
                                  int n, int H, int W, int C) {
    for (int h = 0; h < H; h++) {
        for (int w = 0; w < W; w++) {
            for (int c = 0; c < C; c++) {
                size_t raw_pos = ((size_t)h * (size_t)W + (size_t)w) * (size_t)C + (size_t)c;
                unsigned char pixel = raw_img[raw_pos];
                size_t dst_idx = tensor_idx(dst, n, h, w, c);
                dst->data[dst_idx] = ((real_t)pixel / 255.0f) - 0.5f;
            }
        }
    }
}

// ===========================================================================
// CNND Binary Format Parsing Helpers (private to data/dataset.c)
// ===========================================================================

// Reads a 4-byte big-endian signed integer from a binary file without signed-shift UB.
// Returns 1 on success, 0 on read failure.
static int read_be32(FILE *fp, int *out) {
    unsigned char b[4];
    if (fread(b, 1, 4, fp) != 4) {
        return 0;
    }

    uint32_t u = ((uint32_t)b[0] << 24)
               | ((uint32_t)b[1] << 16)
               | ((uint32_t)b[2] << 8)
               | ((uint32_t)b[3]);
    *out = (int)u;
    return 1;
}

// Verifies the file's total byte size matches expected_bytes, then rewinds
// to data_offset so the caller can immediately read the payload.
static int verify_file_size(FILE *fp, long data_offset, size_t expected_bytes) {
    if (fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "CNND error: failed to seek to end of file.\n");
        return 0;
    }

    long actual_bytes = ftell(fp);
    if (actual_bytes < 0) {
        fprintf(stderr, "CNND error: failed to determine file size.\n");
        return 0;
    }

    if (fseek(fp, data_offset, SEEK_SET) != 0) {
        fprintf(stderr, "CNND error: failed to rewind past header.\n");
        return 0;
    }

    if ((size_t)actual_bytes != expected_bytes) {
        fprintf(stderr, "CNND error: file size mismatch (expected %zu bytes, got %ld bytes).\n",
                expected_bytes, actual_bytes);
        return 0;
    }
    return 1;
}

// Parses and validates the 32-byte .cnnd v1 header.
// Strictly enforces layout == 0 (NHWC) and exact file size.
// On success, leaves fp positioned right at byte 32 and returns 1.
static int parse_cnnd_header(FILE *fp, CnndHeader *hdr) {
    // Step 1: Read the first 8 control bytes (4-byte magic + 4 single-byte flags).
    unsigned char prefix[8];
    if (fread(prefix, 1, 8, fp) != 8) {
        fprintf(stderr, "CNND error: failed to read 8-byte header prefix.\n");
        return 0;
    }

    if (prefix[0] != 'C' || prefix[1] != 'N' || prefix[2] != 'N' || prefix[3] != 'D') {
        fprintf(stderr, "CNND error: invalid magic bytes (expected 'CNND').\n");
        return 0;
    }

    unsigned char version    = prefix[4];
    unsigned char layout     = prefix[5];
    unsigned char pixel_type = prefix[6];
    unsigned char reserved   = prefix[7];

    if (version != CNND_VERSION) {
        fprintf(stderr, "CNND error: unsupported version %u (expected %d).\n",
                (unsigned int)version, CNND_VERSION);
        return 0;
    }

    if (layout != CNND_LAYOUT_NHWC) {
        fprintf(stderr, "CNND error: unsupported layout %u (cnn_c strictly enforces layout 0 = NHWC).\n",
                (unsigned int)layout);
        return 0;
    }

    if (pixel_type != CNND_PIXEL_UINT8) {
        fprintf(stderr, "CNND error: unsupported pixel_type %u (expected 0 = uint8).\n",
                (unsigned int)pixel_type);
        return 0;
    }

    if (reserved != 0) {
        fprintf(stderr, "CNND error: non-zero reserved header byte (%u).\n",
                (unsigned int)reserved);
        return 0;
    }

    // Step 2: Read the 6 big-endian int32 metadata fields (24 bytes).
    if (!read_be32(fp, &hdr->num_images) ||
        !read_be32(fp, &hdr->rows) ||
        !read_be32(fp, &hdr->cols) ||
        !read_be32(fp, &hdr->channels) ||
        !read_be32(fp, &hdr->num_classes) ||
        !read_be32(fp, &hdr->class_names_bytes)) {
        fprintf(stderr, "CNND error: failed to read header metadata fields.\n");
        return 0;
    }

    // Step 3: Validate positive dimensions, class count, and overflow safety.
    size_t bytes_per_img = 0;
    if (validate_image_dims(hdr->num_images, hdr->rows, hdr->cols, hdr->channels,
                            &bytes_per_img) == 0) {
        fprintf(stderr, "CNND error: invalid dimensions (%d, %d, %d, %d).\n",
                hdr->num_images, hdr->rows, hdr->cols, hdr->channels);
        return 0;
    }

    if (hdr->num_classes <= 0) {
        fprintf(stderr, "CNND error: invalid num_classes (%d).\n", hdr->num_classes);
        return 0;
    }

    if (hdr->class_names_bytes < 0) {
        fprintf(stderr, "CNND error: invalid negative class_names_bytes (%d).\n",
                hdr->class_names_bytes);
        return 0;
    }

    // Step 4: Compute exact expected file size safely and verify against disk.
    size_t pixel_bytes = (size_t)hdr->num_images * bytes_per_img;
    size_t label_bytes = (size_t)hdr->num_images * 4;
    size_t names_bytes = (size_t)hdr->class_names_bytes;

    if (pixel_bytes > SIZE_MAX - CNND_HEADER_BYTES ||
        label_bytes > SIZE_MAX - (CNND_HEADER_BYTES + pixel_bytes) ||
        names_bytes > SIZE_MAX - (CNND_HEADER_BYTES + pixel_bytes + label_bytes)) {
        fprintf(stderr, "CNND error: file size calculation overflow.\n");
        return 0;
    }

    size_t expected_bytes = CNND_HEADER_BYTES + names_bytes + pixel_bytes + label_bytes;
    return verify_file_size(fp, CNND_HEADER_BYTES, expected_bytes);
}

// Reads and validates Section 2 (optional NUL-terminated class name table).
// Allocates one flat names_buf and one pointer array class_names[num_classes].
// Returns 1 on success, 0 on format/allocation error.
static int read_cnnd_class_names(FILE *fp, int num_classes, int class_names_bytes,
                                 char **out_names_buf, char ***out_class_names) {
    *out_names_buf = NULL;
    *out_class_names = NULL;

    // Step 1: If the file contains no class names, leave both pointers NULL.
    if (class_names_bytes == 0) {
        return 1;
    }

    // Step 2: Read the entire flat name block in one allocation and one fread.
    char *buf = malloc((size_t)class_names_bytes);
    if (buf == NULL) {
        return 0;
    }

    if (fread(buf, 1, (size_t)class_names_bytes, fp) != (size_t)class_names_bytes) {
        fprintf(stderr, "CNND error: unexpected EOF reading class name table.\n");
        free(buf);
        return 0;
    }

    // Step 3: Verify the table ends with a NUL terminator so C strings cannot overrun.
    if (buf[class_names_bytes - 1] != '\0') {
        fprintf(stderr, "CNND error: class name table is not NUL-terminated.\n");
        free(buf);
        return 0;
    }

    // Step 4: Index each NUL-terminated string into class_names[0 .. num_classes - 1]
    // and verify the table contains exactly num_classes non-empty strings.
    char **names = calloc((size_t)num_classes, sizeof(char *));
    if (names == NULL) {
        free(buf);
        return 0;
    }

    int count = 0;
    int pos = 0;
    while (pos < class_names_bytes) {
        if (count >= num_classes) {
            fprintf(stderr, "CNND error: class name table has more than %d entries.\n",
                    num_classes);
            free(names);
            free(buf);
            return 0;
        }

        if (buf[pos] == '\0') {
            fprintf(stderr, "CNND error: empty class name at index %d.\n", count);
            free(names);
            free(buf);
            return 0;
        }

        names[count] = &buf[pos];
        count += 1;

        while (pos < class_names_bytes && buf[pos] != '\0') {
            pos += 1;
        }
        pos += 1; // step past the NUL terminator to the start of the next string
    }

    if (count != num_classes) {
        fprintf(stderr, "CNND error: expected %d class names, found %d.\n",
                num_classes, count);
        free(names);
        free(buf);
        return 0;
    }

    *out_names_buf = buf;
    *out_class_names = names;
    return 1;
}

// Reads Section 3 (N * H * W * C raw NHWC uint8 pixels) into a canonical NHWC Tensor.
static Tensor *read_cnnd_images(FILE *fp, const CnndHeader *hdr) {
    // Step 1: Allocate destination NHWC Tensor and a reusable 1-image raw byte buffer.
    Tensor *images = create_tensor(hdr->num_images, hdr->rows, hdr->cols, hdr->channels);
    if (images == NULL) {
        return NULL;
    }

    size_t bytes_per_img = (size_t)hdr->rows * (size_t)hdr->cols * (size_t)hdr->channels;
    unsigned char *raw_img = malloc(bytes_per_img);
    if (raw_img == NULL) {
        free_tensor(images);
        return NULL;
    }

    // Step 2: Read each NHWC image and unpack it via the shared core normalizer.
    for (int n = 0; n < hdr->num_images; n++) {
        if (fread(raw_img, 1, bytes_per_img, fp) != bytes_per_img) {
            fprintf(stderr, "CNND error: unexpected EOF reading image %d.\n", n);
            free(raw_img);
            free_tensor(images);
            return NULL;
        }

        unpack_nhwc_to_tensor(raw_img, images, n, hdr->rows, hdr->cols, hdr->channels);
    }

    free(raw_img);
    return images;
}

// Reads Section 4 (N big-endian int32 labels) and validates every label lies
// strictly inside [0, num_classes - 1].
static int *read_cnnd_labels(FILE *fp, int count, int num_classes) {
    // Step 1: Allocate the integer label array.
    int *labels = calloc((size_t)count, sizeof(int));
    if (labels == NULL) {
        return NULL;
    }

    // Step 2: Read and range-check every big-endian int32 label.
    for (int n = 0; n < count; n++) {
        int label_val = 0;
        if (!read_be32(fp, &label_val)) {
            fprintf(stderr, "CNND error: unexpected EOF reading label %d.\n", n);
            free(labels);
            return NULL;
        }

        if (label_val < 0 || label_val >= num_classes) {
            fprintf(stderr, "CNND error: label %d at sample %d is outside [0, %d).\n",
                    label_val, n, num_classes);
            free(labels);
            return NULL;
        }

        labels[n] = label_val;
    }

    return labels;
}

// ===========================================================================
// Public Training / Evaluation Dataset API
// ===========================================================================

Dataset *load_cnnd_dataset(const char *cnnd_path) {
    // Step 1: Open the .cnnd file in binary read mode ("rb").
    if (cnnd_path == NULL) {
        fprintf(stderr, "CNND error: file path is NULL.\n");
        return NULL;
    }

    FILE *fp = fopen(cnnd_path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "CNND error: failed to open dataset file: %s\n", cnnd_path);
        return NULL;
    }

    // Step 2: Parse & validate the 32-byte header (magic, version, NHWC layout, exact size).
    CnndHeader hdr;
    if (parse_cnnd_header(fp, &hdr) == 0) {
        fclose(fp);
        return NULL;
    }

    // Step 3: Allocate the opaque Dataset struct and load sections 2, 3, and 4 in order.
    Dataset *ds = calloc(1, sizeof(Dataset));
    if (ds == NULL) {
        fclose(fp);
        return NULL;
    }

    ds->count       = hdr.num_images;
    ds->num_classes = hdr.num_classes;

    if (read_cnnd_class_names(fp, hdr.num_classes, hdr.class_names_bytes,
                              &ds->names_buf, &ds->class_names) == 0) {
        free_dataset(ds);
        fclose(fp);
        return NULL;
    }

    ds->images = read_cnnd_images(fp, &hdr);
    if (ds->images == NULL) {
        free_dataset(ds);
        fclose(fp);
        return NULL;
    }

    ds->labels = read_cnnd_labels(fp, hdr.num_images, hdr.num_classes);
    if (ds->labels == NULL) {
        free_dataset(ds);
        fclose(fp);
        return NULL;
    }

    fclose(fp);

    // Step 4: Initialize the shuffle index map order = [0, 1, ..., count - 1].
    ds->order = calloc((size_t)ds->count, sizeof(int));
    if (ds->order == NULL) {
        free_dataset(ds);
        return NULL;
    }

    for (int n = 0; n < ds->count; n++) {
        ds->order[n] = n;
    }

    // Step 5: Default augmentation policy to OFF (opt-in via dataset_set_augment).
    ds->aug = augment_config_none();

    return ds;
}

void free_dataset(Dataset *ds) {
    // Step 1: Guard against freeing a NULL pointer.
    if (ds == NULL) {
        return;
    }

    // Step 2: Free all buffers owned by the Dataset.
    free_tensor(ds->images);
    free(ds->labels);
    free(ds->order);
    free(ds->class_names);
    free(ds->names_buf);

    // Step 3: Free the Dataset struct itself.
    free(ds);
}

int dataset_count(const Dataset *ds) {
    if (ds == NULL) {
        return 0;
    }
    return ds->count;
}

int dataset_height(const Dataset *ds) {
    if (ds == NULL || ds->images == NULL) {
        return 0;
    }
    return augment_output_height(ds->aug, ds->images->H);
}

int dataset_width(const Dataset *ds) {
    if (ds == NULL || ds->images == NULL) {
        return 0;
    }
    return augment_output_width(ds->aug, ds->images->W);
}

int dataset_channels(const Dataset *ds) {
    if (ds == NULL || ds->images == NULL) {
        return 0;
    }
    return ds->images->C;
}

int dataset_num_classes(const Dataset *ds) {
    if (ds == NULL) {
        return 0;
    }
    return ds->num_classes;
}

const char *dataset_class_name(const Dataset *ds, int class_id) {
    if (ds == NULL || ds->class_names == NULL) {
        return NULL;
    }
    if (class_id < 0 || class_id >= ds->num_classes) {
        return NULL;
    }
    return ds->class_names[class_id];
}

void shuffle_range(Dataset *ds, int start_idx, int count) {
    // Step 1: Guard against NULL, tiny slices, or out-of-bounds ranges.
    if (ds == NULL || count <= 1) {
        return;
    }
    if (start_idx < 0 || start_idx + count > ds->count) {
        return;
    }

    // Step 2: Fisher-Yates shuffle ONLY inside ds->order[start_idx .. start_idx + count - 1],
    // leaving images, labels, and any other slices (such as a validation split) untouched.
    for (int i = count - 1; i > 0; i--) {
        // Combine two rand() calls because RAND_MAX is only 32767 on Windows,
        // which is smaller than datasets with > 32,767 samples.
        unsigned int r = ((unsigned int)rand() << 15) ^ (unsigned int)rand();
        int j = (int)(r % (unsigned int)(i + 1));

        int temp = ds->order[start_idx + i];
        ds->order[start_idx + i] = ds->order[start_idx + j];
        ds->order[start_idx + j] = temp;
    }
}

void shuffle_dataset(Dataset *ds) {
    if (ds == NULL) {
        return;
    }
    shuffle_range(ds, 0, ds->count);
}

void get_batch(const Dataset *ds, int start_idx, int batch_size,
               Tensor *batch_images, int *batch_labels) {
    // Step 1: Validate pointers and slice bounds so callers cannot read out of range.
    if (ds == NULL || batch_images == NULL || batch_labels == NULL) {
        return;
    }
    if (start_idx < 0 || batch_size <= 0 || start_idx + batch_size > ds->count) {
        return;
    }

    // Step 2: Grab the spatial dimensions of each image in the dataset.
    int H = ds->images->H;
    int W = ds->images->W;
    int C = ds->images->C;

    // Step 3: Fill each slot b in the batch by looking up the shuffled index order[].
    for (int b = 0; b < batch_size; b++) {
        int sample_idx = ds->order[start_idx + b];

        // Copy the matching true class label (0 .. num_classes - 1) for softmax_backprop.
        batch_labels[b] = ds->labels[sample_idx];

        // Copy all H x W x C pixels of image sample_idx into slot b of batch_images.
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                for (int c = 0; c < C; c++) {
                    size_t src_idx = tensor_idx(ds->images, sample_idx, h, w, c);
                    size_t dst_idx = tensor_idx(batch_images, b, h, w, c);
                    batch_images->data[dst_idx] = ds->images->data[src_idx];
                }
            }
        }
    }
}

int dataset_set_augment(Dataset *ds, AugmentConfig cfg) {
    // Step 1: Validate handle and check cfg against the raw stored image dimensions.
    if (ds == NULL || ds->images == NULL) {
        return 0;
    }
    if (augment_config_validate(cfg, ds->images->H, ds->images->W, ds->images->C) == 0) {
        fprintf(stderr, "Augment error: invalid AugmentConfig for dataset shape (%d, %d, %d).\n",
                ds->images->H, ds->images->W, ds->images->C);
        return 0;
    }

    // Step 2: Store the validated policy on the opaque Dataset.
    ds->aug = cfg;
    return 1;
}

int dataset_copy_augment(Dataset *dst, const Dataset *src) {
    if (dst == NULL || src == NULL) {
        return 0;
    }
    return dataset_set_augment(dst, src->aug);
}

int dataset_augment_enabled(const Dataset *ds) {
    if (ds == NULL) {
        return 0;
    }
    return ds->aug.enabled;
}

int dataset_eval_crop_count(const Dataset *ds) {
    if (ds == NULL || ds->images == NULL) {
        return 1;
    }
    return augment_eval_crop_count(ds->aug, ds->images->H, ds->images->W);
}

void get_batch_train(const Dataset *ds, int start_idx, int batch_size,
                     Tensor *batch_images, int *batch_labels) {
    // Step 1: Validate pointers and slice bounds.
    if (ds == NULL || batch_images == NULL || batch_labels == NULL) {
        return;
    }
    if (start_idx < 0 || batch_size <= 0 || start_idx + batch_size > ds->count) {
        return;
    }

    // Step 2: Fill each slot b with label + on-the-fly training view from augment.c.
    for (int b = 0; b < batch_size; b++) {
        int sample_idx = ds->order[start_idx + b];
        batch_labels[b] = ds->labels[sample_idx];
        augment_sample_train(ds->images, sample_idx, batch_images, b, ds->aug);
    }
}

void get_batch_eval_crop(const Dataset *ds, int start_idx, int batch_size,
                         int crop_id,
                         Tensor *batch_images, int *batch_labels) {
    // Step 1: Validate pointers and slice bounds.
    if (ds == NULL || batch_images == NULL || batch_labels == NULL) {
        return;
    }
    if (start_idx < 0 || batch_size <= 0 || start_idx + batch_size > ds->count) {
        return;
    }

    // Step 2: Fill each slot b with label + deterministic TTA view crop_id from augment.c.
    for (int b = 0; b < batch_size; b++) {
        int sample_idx = ds->order[start_idx + b];
        batch_labels[b] = ds->labels[sample_idx];
        augment_sample_eval_crop(ds->images, sample_idx, batch_images, b, crop_id, ds->aug);
    }
}

// ===========================================================================
// Single-Image Inference Preprocessing Helpers & Public API
// ===========================================================================

// Aspect-preserving letterbox bilinear resize of a uint8 HWC image.
// Scales the image uniformly so its longest side fits inside (dst_h, dst_w),
// centers it, and leaves the letterbox margins at 0 (black background).
static void resize_letterbox_uint8(const unsigned char *src, int src_h, int src_w, int C,
                                   unsigned char *dst, int dst_h, int dst_w) {
    // Step 1: Compute the uniform scale factor so aspect ratio is never distorted.
    double scale_h = (double)dst_h / (double)src_h;
    double scale_w = (double)dst_w / (double)src_w;
    double scale = 0.0;
    if (scale_h < scale_w) {
        scale = scale_h;
    } else {
        scale = scale_w;
    }

    int new_h = (int)((double)src_h * scale + 0.5);
    int new_w = (int)((double)src_w * scale + 0.5);
    if (new_h < 1) {
        new_h = 1;
    }
    if (new_w < 1) {
        new_w = 1;
    }
    if (new_h > dst_h) {
        new_h = dst_h;
    }
    if (new_w > dst_w) {
        new_w = dst_w;
    }

    // Step 2: Center the scaled image inside (dst_h, dst_w).
    int pad_top  = (dst_h - new_h) / 2;
    int pad_left = (dst_w - new_w) / 2;

    // Step 3: Bilinearly interpolate each pixel inside the centered target region.
    for (int dh = 0; dh < new_h; dh++) {
        double sy = 0.0;
        if (new_h == 1) {
            sy = (double)(src_h - 1) * 0.5;
        } else {
            sy = ((double)dh + 0.5) * ((double)src_h / (double)new_h) - 0.5;
        }
        if (sy < 0.0) {
            sy = 0.0;
        }
        if (sy > (double)(src_h - 1)) {
            sy = (double)(src_h - 1);
        }

        int y0 = (int)sy;
        int y1 = y0 + 1;
        if (y1 >= src_h) {
            y1 = src_h - 1;
        }
        double dy = sy - (double)y0;

        for (int dw = 0; dw < new_w; dw++) {
            double sx = 0.0;
            if (new_w == 1) {
                sx = (double)(src_w - 1) * 0.5;
            } else {
                sx = ((double)dw + 0.5) * ((double)src_w / (double)new_w) - 0.5;
            }
            if (sx < 0.0) {
                sx = 0.0;
            }
            if (sx > (double)(src_w - 1)) {
                sx = (double)(src_w - 1);
            }

            int x0 = (int)sx;
            int x1 = x0 + 1;
            if (x1 >= src_w) {
                x1 = src_w - 1;
            }
            double dx = sx - (double)x0;

            for (int c = 0; c < C; c++) {
                size_t i00 = ((size_t)y0 * (size_t)src_w + (size_t)x0) * (size_t)C + (size_t)c;
                size_t i01 = ((size_t)y0 * (size_t)src_w + (size_t)x1) * (size_t)C + (size_t)c;
                size_t i10 = ((size_t)y1 * (size_t)src_w + (size_t)x0) * (size_t)C + (size_t)c;
                size_t i11 = ((size_t)y1 * (size_t)src_w + (size_t)x1) * (size_t)C + (size_t)c;

                double top = (double)src[i00] * (1.0 - dx) + (double)src[i01] * dx;
                double bot = (double)src[i10] * (1.0 - dx) + (double)src[i11] * dx;
                double val = top * (1.0 - dy) + bot * dy;

                int rounded = (int)(val + 0.5);
                if (rounded < 0) {
                    rounded = 0;
                }
                if (rounded > 255) {
                    rounded = 255;
                }

                size_t dst_pos = ((size_t)(pad_top + dh) * (size_t)dst_w
                                + (size_t)(pad_left + dw)) * (size_t)C + (size_t)c;
                dst[dst_pos] = (unsigned char)rounded;
            }
        }
    }
}

Sample *preprocess_image(const unsigned char *raw_pixels, size_t raw_len,
                         int src_h, int src_w, int src_c,
                         int target_h, int target_w,
                         int auto_invert) {
    // Step 1: Validate incoming pointer, dimensions, overflow safety, and exact buffer length.
    if (raw_pixels == NULL) {
        fprintf(stderr, "preprocess_image: raw_pixels is NULL.\n");
        return NULL;
    }

    size_t expected_src_bytes = 0;
    if (validate_image_dims(1, src_h, src_w, src_c, &expected_src_bytes) == 0) {
        fprintf(stderr, "preprocess_image: invalid source dimensions (%d, %d, %d).\n",
                src_h, src_w, src_c);
        return NULL;
    }

    if (raw_len != expected_src_bytes) {
        fprintf(stderr, "preprocess_image: buffer size mismatch (expected %zu bytes, got %zu).\n",
                expected_src_bytes, raw_len);
        return NULL;
    }

    size_t target_bytes = 0;
    if (validate_image_dims(1, target_h, target_w, src_c, &target_bytes) == 0) {
        fprintf(stderr, "preprocess_image: invalid target dimensions (%d, %d, %d).\n",
                target_h, target_w, src_c);
        return NULL;
    }

    // Step 2: Optionally check polarity on the ORIGINAL pixels BEFORE padding/resizing
    // so black letterbox margins cannot skew the mean brightness check.
    const unsigned char *working_src = raw_pixels;
    unsigned char *inverted_buf = NULL;

    if (auto_invert != 0) {
        double sum = 0.0;
        for (size_t i = 0; i < expected_src_bytes; i++) {
            sum += (double)raw_pixels[i];
        }
        double mean_brightness = sum / (double)expected_src_bytes;

        if (mean_brightness > 127.0) {
            inverted_buf = malloc(expected_src_bytes);
            if (inverted_buf == NULL) {
                return NULL;
            }
            for (size_t i = 0; i < expected_src_bytes; i++) {
                inverted_buf[i] = (unsigned char)(255 - raw_pixels[i]);
            }
            working_src = inverted_buf;
        }
    }

    // Step 3: Apply aspect-preserving letterbox resize only if dimensions differ.
    const unsigned char *ready_pixels = working_src;
    unsigned char *resized_buf = NULL;

    if (src_h != target_h || src_w != target_w) {
        // calloc fills margins with 0 (black background).
        resized_buf = calloc(target_bytes, 1);
        if (resized_buf == NULL) {
            free(inverted_buf);
            return NULL;
        }
        resize_letterbox_uint8(working_src, src_h, src_w, src_c,
                               resized_buf, target_h, target_w);
        ready_pixels = resized_buf;
    }

    // Step 4: Allocate the opaque Sample and unpack via the EXACT SAME shared normalizer
    // used by load_cnnd_dataset (guarantees zero training-serving skew).
    Sample *sample = calloc(1, sizeof(Sample));
    if (sample == NULL) {
        free(resized_buf);
        free(inverted_buf);
        return NULL;
    }

    sample->image = create_tensor(1, target_h, target_w, src_c);
    if (sample->image == NULL) {
        free_sample(sample);
        free(resized_buf);
        free(inverted_buf);
        return NULL;
    }

    unpack_nhwc_to_tensor(ready_pixels, sample->image, 0, target_h, target_w, src_c);

    // Step 5: Free any temporary buffers and return the validated opaque Sample.
    free(resized_buf);
    free(inverted_buf);
    return sample;
}

void free_sample(Sample *sample) {
    if (sample == NULL) {
        return;
    }
    free_tensor(sample->image);
    free(sample);
}

int sample_height(const Sample *s) {
    if (s == NULL || s->image == NULL) {
        return 0;
    }
    return s->image->H;
}

int sample_width(const Sample *s) {
    if (s == NULL || s->image == NULL) {
        return 0;
    }
    return s->image->W;
}

int sample_channels(const Sample *s) {
    if (s == NULL || s->image == NULL) {
        return 0;
    }
    return s->image->C;
}

const Tensor *sample_tensor(const Sample *s) {
    if (s == NULL) {
        return NULL;
    }
    return s->image;
}



