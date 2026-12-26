#include "dataset.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

// ===========================================================================
// Private Struct Definitions (hidden from all external callers)
// ===========================================================================

struct Dataset {
    Tensor *images;      // shape: (count, H, W, C) in NHWC layout, normalized to [-0.5, 0.5]
    int    *labels;      // array of length count (integer class IDs: 0 .. num_classes - 1)
    int    *order;       // shuffled index map [0..count-1] so shuffling is instant
    int     count;       // total number of samples in this dataset
    int     num_classes; // inferred as (max_label + 1) while loading labels
};

struct Sample {
    Tensor *image;       // shape: (1, H, W, C) in NHWC layout, normalized to [-0.5, 0.5]
};

typedef struct {
    int  num_images;
    int  rows;
    int  cols;
    int  channels;
    long header_bytes;
} IdxImageHeader;

typedef struct {
    int    magic;
    int    num_labels;
    size_t label_bytes;
} IdxLabelHeader;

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
// IDX Binary Format Parsing Helpers (private to data/dataset.c)
// ===========================================================================

// Reads a 4-byte big-endian integer from a binary file.
// Returns 1 on success, 0 on read failure.
static int read_be32(FILE *fp, int *out) {
    unsigned char b[4];
    if (fread(b, 1, 4, fp) != 4) {
        return 0;
    }

    *out = ((int)b[0] << 24)
         | ((int)b[1] << 16)
         | ((int)b[2] << 8)
         | ((int)b[3]);
    return 1;
}

// Verifies the file's total byte size matches expected_bytes, then rewinds
// to data_offset so the caller can immediately read the payload.
static int verify_file_size(FILE *fp, long data_offset, size_t expected_bytes,
                            const char *label) {
    fseek(fp, 0, SEEK_END);
    long actual_bytes = ftell(fp);
    fseek(fp, data_offset, SEEK_SET);

    if (actual_bytes >= 0 && (size_t)actual_bytes != expected_bytes) {
        fprintf(stderr, "%s file size mismatch: expected %zu bytes, got %ld bytes.\n",
                label, expected_bytes, actual_bytes);
        return 0;
    }
    return 1;
}

// Parses and validates an IDX3 (2051) or IDX4-NHWC (2052) image header.
// On success, leaves fp positioned at the first pixel byte and returns 1.
static int parse_idx_image_header(FILE *fp, IdxImageHeader *hdr) {
    // Step 1: Read magic number and the first 3 dimensions (N, H, W).
    int magic = 0;
    if (!read_be32(fp, &magic) ||
        !read_be32(fp, &hdr->num_images) ||
        !read_be32(fp, &hdr->rows) ||
        !read_be32(fp, &hdr->cols)) {
        fprintf(stderr, "Failed to read IDX image header.\n");
        return 0;
    }

    // Step 2: Decode channel count from IDX3 (grayscale) vs IDX4 (multi-channel NHWC).
    if (magic == 2051) {
        hdr->channels = 1;
        hdr->header_bytes = 16;
    } else if (magic == 2052) {
        if (!read_be32(fp, &hdr->channels)) {
            fprintf(stderr, "Failed to read channel count from 4D IDX image header.\n");
            return 0;
        }
        hdr->header_bytes = 20;
    } else {
        fprintf(stderr, "Unsupported IDX image magic %d (expected 2051 or 2052).\n", magic);
        return 0;
    }

    // Step 3: Run shared dimension & overflow validation, then verify exact file size.
    size_t bytes_per_img = 0;
    if (validate_image_dims(hdr->num_images, hdr->rows, hdr->cols, hdr->channels,
                            &bytes_per_img) == 0) {
        fprintf(stderr, "Invalid IDX dimensions: (%d, %d, %d, %d).\n",
                hdr->num_images, hdr->rows, hdr->cols, hdr->channels);
        return 0;
    }

    size_t expected_bytes = (size_t)hdr->header_bytes + (size_t)hdr->num_images * bytes_per_img;
    return verify_file_size(fp, hdr->header_bytes, expected_bytes, "Image");
}

// Parses and validates an IDX1 uint8 (2049) or int32 (3073) label header.
// On success, leaves fp positioned at the first label byte and returns 1.
static int parse_idx_label_header(FILE *fp, IdxLabelHeader *hdr) {
    // Step 1: Read magic number and label count.
    if (!read_be32(fp, &hdr->magic) || !read_be32(fp, &hdr->num_labels)) {
        fprintf(stderr, "Failed to read IDX label header.\n");
        return 0;
    }

    // Step 2: Decode bytes per label from magic number.
    if (hdr->magic == 2049) {
        hdr->label_bytes = 1;
    } else if (hdr->magic == 3073) {
        hdr->label_bytes = 4;
    } else {
        fprintf(stderr, "Unsupported IDX label magic %d (expected 2049 or 3073).\n", hdr->magic);
        return 0;
    }

    // Step 3: Validate positive count and verify exact file size.
    if (hdr->num_labels <= 0) {
        fprintf(stderr, "Invalid IDX label count: %d.\n", hdr->num_labels);
        return 0;
    }

    size_t expected_bytes = 8 + (size_t)hdr->num_labels * hdr->label_bytes;
    return verify_file_size(fp, 8, expected_bytes, "Label");
}

// Reads all images described by hdr into a newly allocated canonical NHWC Tensor.
static Tensor *read_idx_images(FILE *fp, const IdxImageHeader *hdr) {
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

    // Step 2: Read each image and unpack it via the shared core normalizer.
    for (int n = 0; n < hdr->num_images; n++) {
        if (fread(raw_img, 1, bytes_per_img, fp) != bytes_per_img) {
            fprintf(stderr, "Unexpected EOF reading image %d.\n", n);
            free(raw_img);
            free_tensor(images);
            return NULL;
        }

        unpack_nhwc_to_tensor(raw_img, images, n, hdr->rows, hdr->cols, hdr->channels);
    }

    free(raw_img);
    return images;
}

// Reads all integer labels described by hdr, validates they are non-negative,
// and writes the inferred class count (max_label + 1) into *out_num_classes.
static int *read_idx_labels(FILE *fp, const IdxLabelHeader *hdr, int *out_num_classes) {
    // Step 1: Allocate the integer label array.
    int *labels = calloc((size_t)hdr->num_labels, sizeof(int));
    if (labels == NULL) {
        return NULL;
    }

    // Step 2: Read and validate every label, tracking max_label.
    int max_label = -1;
    for (int n = 0; n < hdr->num_labels; n++) {
        int label_val = 0;

        if (hdr->magic == 2049) {
            unsigned char raw_label = 0;
            if (fread(&raw_label, 1, 1, fp) != 1) {
                fprintf(stderr, "Unexpected EOF reading uint8 label %d.\n", n);
                free(labels);
                return NULL;
            }
            label_val = (int)raw_label;
        } else {
            if (!read_be32(fp, &label_val)) {
                fprintf(stderr, "Unexpected EOF reading int32 label %d.\n", n);
                free(labels);
                return NULL;
            }
        }

        if (label_val < 0) {
            fprintf(stderr, "Invalid negative label (%d) at sample %d.\n", label_val, n);
            free(labels);
            return NULL;
        }

        if (label_val > max_label) {
            max_label = label_val;
        }
        labels[n] = label_val;
    }

    *out_num_classes = max_label + 1;
    return labels;
}

// ===========================================================================
// Public Training / Evaluation Dataset API
// ===========================================================================

Dataset *load_idx_dataset(const char *images_path, const char *labels_path) {
    // Step 1: Open both files in binary read mode ("rb").
    FILE *img_fp = fopen(images_path, "rb");
    if (img_fp == NULL) {
        fprintf(stderr, "Failed to open images file: %s\n", images_path);
        return NULL;
    }

    FILE *lbl_fp = fopen(labels_path, "rb");
    if (lbl_fp == NULL) {
        fprintf(stderr, "Failed to open labels file: %s\n", labels_path);
        fclose(img_fp);
        return NULL;
    }

    // Step 2: Parse & validate both IDX headers and confirm sample counts match 1-to-1.
    IdxImageHeader img_hdr;
    IdxLabelHeader lbl_hdr;
    if (parse_idx_image_header(img_fp, &img_hdr) == 0 ||
        parse_idx_label_header(lbl_fp, &lbl_hdr) == 0) {
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    if (img_hdr.num_images != lbl_hdr.num_labels) {
        fprintf(stderr, "Image count (%d) does not match label count (%d).\n",
                img_hdr.num_images, lbl_hdr.num_labels);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    // Step 3: Allocate Dataset and populate images, labels, and the shuffle index map.
    Dataset *ds = calloc(1, sizeof(Dataset));
    if (ds == NULL) {
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    ds->count  = img_hdr.num_images;
    ds->images = read_idx_images(img_fp, &img_hdr);
    ds->labels = read_idx_labels(lbl_fp, &lbl_hdr, &ds->num_classes);
    ds->order  = calloc((size_t)ds->count, sizeof(int));

    fclose(img_fp);
    fclose(lbl_fp);

    if (ds->images == NULL || ds->labels == NULL || ds->order == NULL) {
        free_dataset(ds);
        return NULL;
    }

    for (int n = 0; n < ds->count; n++) {
        ds->order[n] = n;
    }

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
    return ds->images->H;
}

int dataset_width(const Dataset *ds) {
    if (ds == NULL || ds->images == NULL) {
        return 0;
    }
    return ds->images->W;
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

    if (auto_invert == 1) {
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
    // used by load_idx_dataset (guarantees zero training-serving skew).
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
