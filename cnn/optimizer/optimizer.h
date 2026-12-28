#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "cnn/tensor/tensor.h"

#define MAX_OPT_PARAMS 128

typedef enum {
    OPT_SGD
} OptimizerType;

// One registered learnable tensor (e.g., conv1->kernels or dense1->biases).
typedef struct {
    Tensor       *param;              // borrowed pointer to layer's weights/kernels/biases
    const Tensor *grad;               // borrowed pointer to layer's d_weights/d_kernels/d_biases
    Tensor       *velocity;           // owned by Optimizer (NULL when momentum == 0.0f)
    int           apply_weight_decay; // 1 for weights/kernels, 0 for biases
} ParamSlot;

typedef struct {
    OptimizerType type;

    // Core SGD hyperparameters
    real_t lr;            // current learning rate
    real_t momentum;      // e.g. 0.9f (0.0f = vanilla SGD)
    real_t weight_decay;  // e.g. 5e-4f (0.0f = disabled)

    // Step LR Decay schedule (disabled when lr_step_size == 0)
    int    lr_step_size;  // decay lr every N completed epochs (e.g. 30)
    real_t lr_gamma;      // multiplier applied on each decay step (e.g. 0.1f)
    int    epoch;         // completed epochs counter

    // Registered parameter slots
    ParamSlot params[MAX_OPT_PARAMS];
    int       num_params;
} Optimizer;

// Lifecycle & parameter registration
Optimizer *create_sgd_optimizer(real_t lr, real_t momentum, real_t weight_decay,
                                int lr_step_size, real_t lr_gamma);
int        optimizer_add_param(Optimizer *opt, Tensor *param, const Tensor *grad,
                               int apply_weight_decay);
void       free_optimizer(Optimizer *opt);

// Training updates
void       optimizer_step(Optimizer *opt);     // call once per batch (after backprop)
void       optimizer_step_lr(Optimizer *opt);  // call once per epoch (Step LR Decay)

#endif
