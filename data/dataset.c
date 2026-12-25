#include "dataset.h"
#include <stdio.h>
#include <stdlib.h>

// Private definition of Dataset — completely hidden from external callers.
// Every field here is guaranteed by our Data Layer loaders to be valid NHWC data.
struct Dataset {
    Tensor *images;      // shape: (count, H, W, C) in NHWC layout, normalized to [-0.5, 0.5]
    int    *labels;      // array of length count (integer class IDs: 0 .. num_classes - 1)
    int    *order;       // shuffled index map [0..count-1] so shuffling is instant
    int     count;       // total number of samples in this dataset
    int     num_classes; // inferred as (max_label + 1) while loading labels
};

// File-local helper: reads a 4-byte big-endian integer from a binary IDX file.
// IDX headers store the most-significant byte first, while x86/ARM CPUs are
// little-endian, so we assemble the 4 bytes explicitly in big-endian order.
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

// File-local helper: unpacks one raw HWC (interleaved) uint8 image into slot n
// of our canonical NHWC Tensor, normalizing each pixel from [0, 255] to [-0.5, 0.5].
// Future format-specific loaders whose spec is planar CHW (such as CIFAR-10 .bin)
// will use a sibling unpack_nchw_image(...) helper right alongside this one.
static void unpack_nhwc_image(const unsigned char *raw_img, Tensor *dst,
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

Dataset *load_idx_dataset(const char *images_path, const char *labels_path) {
    // Step 1: Open both files in binary read mode ("rb").
    // ("rb" is required on Windows so raw bytes aren't altered as text.)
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

    // Step 2: Read and decode the image header according to the definite IDX contract.
    // IDX magic 2051 (0x0803) = 3D uint8 (N, H, W)       -> grayscale, C = 1.
    // IDX magic 2052 (0x0804) = 4D uint8 (N, H, W, C)    -> multi-channel NHWC.
    int img_magic = 0, num_images = 0, rows = 0, cols = 0, channels = 1;
    long img_header_bytes = 0;

    if (!read_be32(img_fp, &img_magic) ||
        !read_be32(img_fp, &num_images) ||
        !read_be32(img_fp, &rows) ||
        !read_be32(img_fp, &cols)) {
        fprintf(stderr, "Failed to read IDX image header.\n");
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    if (img_magic == 2051) {
        channels = 1;
        img_header_bytes = 16;
    } else if (img_magic == 2052) {
        if (!read_be32(img_fp, &channels)) {
            fprintf(stderr, "Failed to read channel count from 4D IDX image header.\n");
            fclose(img_fp);
            fclose(lbl_fp);
            return NULL;
        }
        img_header_bytes = 20;
    } else {
        fprintf(stderr, "Unsupported IDX image magic %d (expected 2051 for IDX3 or 2052 for IDX4).\n",
                img_magic);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    // Step 3: Read and decode the label header.
    // IDX magic 2049 (0x0801) = 1D uint8 labels (1 byte each, up to 256 classes).
    // IDX magic 3073 (0x0C01) = 1D int32 labels (4 bytes each, > 256 classes).
    int lbl_magic = 0, num_labels = 0;
    size_t label_bytes = 0;

    if (!read_be32(lbl_fp, &lbl_magic) || !read_be32(lbl_fp, &num_labels)) {
        fprintf(stderr, "Failed to read IDX label header.\n");
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    if (lbl_magic == 2049) {
        label_bytes = 1;
    } else if (lbl_magic == 3073) {
        label_bytes = 4;
    } else {
        fprintf(stderr, "Unsupported IDX label magic %d (expected 2049 for uint8 or 3073 for int32).\n",
                lbl_magic);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    // Step 4: Validate dimensions and verify both file sizes match their headers exactly.
    if (num_images <= 0 || rows <= 0 || cols <= 0 || channels <= 0) {
        fprintf(stderr, "Invalid IDX dimensions: (%d, %d, %d, %d).\n",
                num_images, rows, cols, channels);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    if (num_images != num_labels) {
        fprintf(stderr, "Image count (%d) does not match label count (%d).\n",
                num_images, num_labels);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    size_t bytes_per_img = (size_t)rows * (size_t)cols * (size_t)channels;
    size_t expected_img_file_bytes = (size_t)img_header_bytes + (size_t)num_images * bytes_per_img;
    size_t expected_lbl_file_bytes = 8 + (size_t)num_labels * label_bytes;

    fseek(img_fp, 0, SEEK_END);
    long actual_img_file_bytes = ftell(img_fp);
    fseek(img_fp, img_header_bytes, SEEK_SET);

    fseek(lbl_fp, 0, SEEK_END);
    long actual_lbl_file_bytes = ftell(lbl_fp);
    fseek(lbl_fp, 8, SEEK_SET);

    if (actual_img_file_bytes >= 0 && (size_t)actual_img_file_bytes != expected_img_file_bytes) {
        fprintf(stderr, "Image file size mismatch: expected %zu bytes, got %ld bytes.\n",
                expected_img_file_bytes, actual_img_file_bytes);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    if (actual_lbl_file_bytes >= 0 && (size_t)actual_lbl_file_bytes != expected_lbl_file_bytes) {
        fprintf(stderr, "Label file size mismatch: expected %zu bytes, got %ld bytes.\n",
                expected_lbl_file_bytes, actual_lbl_file_bytes);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    // Step 5: Allocate the private Dataset struct and its buffers (images, labels, order).
    Dataset *ds = calloc(1, sizeof(Dataset));
    if (ds == NULL) {
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    ds->count  = num_images;
    ds->images = create_tensor(num_images, rows, cols, channels);
    ds->labels = calloc((size_t)num_images, sizeof(int));
    ds->order  = calloc((size_t)num_images, sizeof(int));

    if (ds->images == NULL || ds->labels == NULL || ds->order == NULL) {
        free_dataset(ds);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    // Step 6: Read each image into a temporary 1-image buffer and unpack it into
    // ds->images in canonical NHWC layout.
    unsigned char *raw_img = malloc(bytes_per_img);
    if (raw_img == NULL) {
        free_dataset(ds);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    for (int n = 0; n < num_images; n++) {
        if (fread(raw_img, 1, bytes_per_img, img_fp) != bytes_per_img) {
            fprintf(stderr, "Unexpected EOF reading image %d.\n", n);
            free(raw_img);
            free_dataset(ds);
            fclose(img_fp);
            fclose(lbl_fp);
            return NULL;
        }

        unpack_nhwc_image(raw_img, ds->images, n, rows, cols, channels);
    }
    free(raw_img);

    // Step 7: Read all integer labels, track max_label to infer num_classes,
    // and initialize order = [0, 1, ..., count - 1].
    int max_label = -1;
    for (int n = 0; n < num_images; n++) {
        int label_val = 0;

        if (lbl_magic == 2049) {
            unsigned char raw_label = 0;
            if (fread(&raw_label, 1, 1, lbl_fp) != 1) {
                fprintf(stderr, "Unexpected EOF reading uint8 label %d.\n", n);
                free_dataset(ds);
                fclose(img_fp);
                fclose(lbl_fp);
                return NULL;
            }
            label_val = (int)raw_label;
        } else {
            if (!read_be32(lbl_fp, &label_val)) {
                fprintf(stderr, "Unexpected EOF reading int32 label %d.\n", n);
                free_dataset(ds);
                fclose(img_fp);
                fclose(lbl_fp);
                return NULL;
            }
        }

        if (label_val < 0) {
            fprintf(stderr, "Invalid negative label (%d) at sample %d.\n", label_val, n);
            free_dataset(ds);
            fclose(img_fp);
            fclose(lbl_fp);
            return NULL;
        }

        if (label_val > max_label) {
            max_label = label_val;
        }

        ds->labels[n] = label_val;
        ds->order[n]  = n;
    }

    ds->num_classes = max_label + 1;

    // Step 8: Close both files and return the validated, opaque Dataset handle.
    fclose(img_fp);
    fclose(lbl_fp);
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
