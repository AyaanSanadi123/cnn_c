#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "cnn/tensor/tensor.h"

typedef struct {
    Tensor *out;  // shape: (N, 1, 1, num_classes) -> predicted probabilities
    Tensor *d_in; // shape: (N, 1, 1, num_classes) -> gradient w.r.t. logits
    real_t  loss; // mean cross-entropy loss from the last backprop pass
} Softmax;

Softmax *create_softmax(int N, int num_classes);
void free_softmax(Softmax *layer);
Tensor *softmax_forward(Softmax *layer, const Tensor *in);
Tensor *softmax_backprop(Softmax *layer, const int *targets);

#endif
