#include "optimizer.h"
#include <stdlib.h>
#include <math.h>

Optimizer *create_sgd_optimizer(real_t lr, real_t momentum, real_t weight_decay,
                                int lr_step_size, real_t lr_gamma) {
    // Step 1: Validate all hyperparameters (including isfinite checks, since NaN
    // comparisons like NaN <= 0.0f evaluate to false in IEEE 754 floating point).
    if (!isfinite(lr) || lr <= 0.0f) {
        return NULL;
    }
    if (!isfinite(momentum) || momentum < 0.0f || momentum >= 1.0f) {
        return NULL;
    }
    if (!isfinite(weight_decay) || weight_decay < 0.0f) {
        return NULL;
    }
    if (lr_step_size < 0) {
        return NULL;
    }
    if (lr_step_size > 0 && (!isfinite(lr_gamma) || lr_gamma <= 0.0f)) {
        return NULL;
    }

    // Step 2: Allocate the Optimizer struct with calloc so all pointers start as NULL
    // and counters start at 0.
    Optimizer *opt = calloc(1, sizeof(Optimizer));
    if (opt == NULL) {
        return NULL;
    }

    // Step 3: Store the SGD configuration and Step LR schedule.
    opt->type         = OPT_SGD;
    opt->lr           = lr;
    opt->momentum     = momentum;
    opt->weight_decay = weight_decay;
    opt->lr_step_size = lr_step_size;
    opt->lr_gamma     = lr_gamma;
    opt->epoch        = 0;
    opt->num_params   = 0;

    return opt;
}

int optimizer_add_param(Optimizer *opt, Tensor *param, const Tensor *grad,
                        int apply_weight_decay) {
    // Step 1: Validate pointers, decay flag, and slot capacity.
    if (opt == NULL || param == NULL || grad == NULL) {
        return 0;
    }
    if (apply_weight_decay != 0 && apply_weight_decay != 1) {
        return 0;
    }
    if (opt->num_params >= MAX_OPT_PARAMS) {
        return 0;
    }

    // Step 2: Verify that param and grad have identical NHWC shapes so
    // elementwise indexing never reads or writes out of bounds.
    if (param->N != grad->N || param->H != grad->H ||
        param->W != grad->W || param->C != grad->C) {
        return 0;
    }

    // Step 3: Reject duplicate registration of the same parameter tensor so
    // weights are never updated twice in a single optimizer_step().
    for (int i = 0; i < opt->num_params; i++) {
        if (opt->params[i].param == param) {
            return 0;
        }
    }

    // Step 4: Pre-allocate a matching velocity buffer when momentum is enabled.
    // create_tensor uses calloc so velocity starts at 0.0f, matching PyTorch's
    // t == 0 initialization (v_0 = g_0) automatically on the first step.
    Tensor *velocity = NULL;
    if (opt->momentum > 0.0f) {
        velocity = create_tensor(param->N, param->H, param->W, param->C);
        if (velocity == NULL) {
            return 0;
        }
    }

    // Step 5: Record the parameter slot inside the optimizer.
    ParamSlot *slot = &opt->params[opt->num_params];
    slot->param              = param;
    slot->grad               = grad;
    slot->velocity           = velocity;
    slot->apply_weight_decay = apply_weight_decay;
    opt->num_params += 1;

    return 1;
}

void free_optimizer(Optimizer *opt) {
    // Step 1: Guard against freeing a NULL pointer.
    if (opt == NULL) {
        return;
    }

    // Step 2: Free only the velocity tensors owned by the optimizer.
    // Note: do NOT free param or grad; those are owned by Conv2D / Dense layers.
    for (int i = 0; i < opt->num_params; i++) {
        free_tensor(opt->params[i].velocity);
    }

    // Step 3: Free the Optimizer struct itself.
    free(opt);
}

void optimizer_step(Optimizer *opt) {
    // Step 1: Guard against NULL optimizer pointer.
    if (opt == NULL) {
        return;
    }

    // Step 2: Update every registered learnable tensor using PyTorch's SGD + Momentum
    // + L2 Weight Decay rule:
    //   g_eff = grad + weight_decay * w   (when apply_weight_decay == 1)
    //   v     = momentum * v + g_eff      (when momentum > 0)
    //   w     = w - lr * v                (or w - lr * g_eff when momentum == 0)
    for (int p = 0; p < opt->num_params; p++) {
        ParamSlot *slot = &opt->params[p];
        Tensor *w       = slot->param;
        const Tensor *g = slot->grad;
        Tensor *v       = slot->velocity;

        for (int n = 0; n < w->N; n++) {
            for (int h = 0; h < w->H; h++) {
                for (int wi = 0; wi < w->W; wi++) {
                    for (int c = 0; c < w->C; c++) {
                        size_t idx = tensor_idx(w, n, h, wi, c);

                        // Step 2a: Read the raw gradient computed by backprop.
                        real_t grad_val = g->data[idx];

                        // Step 2b: Apply L2 weight decay to weights/kernels only (never biases).
                        if (slot->apply_weight_decay == 1 && opt->weight_decay > 0.0f) {
                            grad_val = grad_val + opt->weight_decay * w->data[idx];
                        }

                        // Step 2c: Compute the update direction with or without momentum.
                        real_t step_dir;
                        if (opt->momentum > 0.0f) {
                            v->data[idx] = opt->momentum * v->data[idx] + grad_val;
                            step_dir = v->data[idx];
                        } else {
                            step_dir = grad_val;
                        }

                        // Step 2d: Update the parameter tensor in place.
                        w->data[idx] = w->data[idx] - opt->lr * step_dir;
                    }
                }
            }
        }
    }
}

void optimizer_step_lr(Optimizer *opt) {
    // Step 1: Guard against NULL optimizer pointer.
    if (opt == NULL) {
        return;
    }

    // Step 2: Increment the completed epoch counter and apply Step LR Decay
    // whenever lr_step_size > 0 and we hit a step boundary (matching PyTorch StepLR).
    opt->epoch += 1;
    if (opt->lr_step_size > 0 && opt->epoch % opt->lr_step_size == 0) {
        opt->lr = opt->lr * opt->lr_gamma;
    }
}
