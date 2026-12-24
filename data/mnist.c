#include "mnist.h"
#include <stdio.h>
#include <stdlib.h>

// File-local helper: reads a 4-byte big-endian integer from a binary MNIST IDX file.
// MNIST headers store the most-significant byte first, while Windows/x86 CPUs are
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

Dataset *load_mnist(const char *images_path, const char *labels_path) {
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

    // Step 2: Read and validate the 16-byte image header and 8-byte label header.
    int img_magic = 0, num_images = 0, rows = 0, cols = 0;
    int lbl_magic = 0, num_labels = 0;

    if (!read_be32(img_fp, &img_magic) ||
        !read_be32(img_fp, &num_images) ||
        !read_be32(img_fp, &rows) ||
        !read_be32(img_fp, &cols) ||
        !read_be32(lbl_fp, &lbl_magic) ||
        !read_be32(lbl_fp, &num_labels)) {
        fprintf(stderr, "Failed to read MNIST headers.\n");
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    if (img_magic != 2051 || lbl_magic != 2049 || num_images != num_labels) {
        fprintf(stderr, "Invalid MNIST header or mismatched image/label counts.\n");
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    // Step 3: Allocate the Dataset struct and its buffers (images, labels, order).
    Dataset *ds = calloc(1, sizeof(Dataset));
    if (ds == NULL) {
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    ds->count  = num_images;
    ds->images = create_tensor(num_images, rows, cols, 1);
    ds->labels = calloc((size_t)num_images, sizeof(int));
    ds->order  = calloc((size_t)num_images, sizeof(int));

    if (ds->images == NULL || ds->labels == NULL || ds->order == NULL) {
        free_dataset(ds);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    // Step 4: Read every image's raw 0..255 bytes, normalize each pixel to [-0.5, 0.5],
    // and store it into ds->images using explicit NHWC tensor_idx(...) indexing.
    size_t pixels_per_img = (size_t)rows * (size_t)cols;
    unsigned char *raw_img = malloc(pixels_per_img);
    if (raw_img == NULL) {
        free_dataset(ds);
        fclose(img_fp);
        fclose(lbl_fp);
        return NULL;
    }

    for (int n = 0; n < num_images; n++) {
        if (fread(raw_img, 1, pixels_per_img, img_fp) != pixels_per_img) {
            fprintf(stderr, "Unexpected EOF reading image %d.\n", n);
            free(raw_img);
            free_dataset(ds);
            fclose(img_fp);
            fclose(lbl_fp);
            return NULL;
        }

        for (int h = 0; h < rows; h++) {
            for (int w = 0; w < cols; w++) {
                unsigned char pixel = raw_img[h * cols + w];
                size_t idx = tensor_idx(ds->images, n, h, w, 0);
                ds->images->data[idx] = ((real_t)pixel / 255.0f) - 0.5f;
            }
        }
    }
    free(raw_img);

    // Step 5: Read all raw label bytes (0..9) and initialize order = [0, 1, ..., count-1].
    for (int n = 0; n < num_images; n++) {
        unsigned char raw_label = 0;
        if (fread(&raw_label, 1, 1, lbl_fp) != 1) {
            fprintf(stderr, "Unexpected EOF reading label %d.\n", n);
            free_dataset(ds);
            fclose(img_fp);
            fclose(lbl_fp);
            return NULL;
        }
        ds->labels[n] = (int)raw_label;
        ds->order[n]  = n;
    }

    // Step 6: Close both files and return the loaded Dataset.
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
        // which is smaller than MNIST's 60,000 training images.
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
    // Step 1: Grab the spatial dimensions of each image in the dataset.
    int H = ds->images->H;
    int W = ds->images->W;
    int C = ds->images->C;

    // Step 2: Fill each slot b in the batch by looking up the shuffled index order[].
    for (int b = 0; b < batch_size; b++) {
        int sample_idx = ds->order[start_idx + b];

        // Copy the matching true digit label (0..9) for softmax_backprop.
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
