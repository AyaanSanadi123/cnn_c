#include "tests/test_common.h"
#include "cnn/optimizer/optimizer.h"

static void test_optimizer_guards(void) {
    // Step 1: Reject invalid hyperparameters, including IEEE 754 NaN/Inf.
    TEST_CHECK(create_sgd_optimizer(0.0f, 0.9f, 5e-4f, 30, 0.1f) == NULL, "reject lr == 0");
    TEST_CHECK(create_sgd_optimizer(-0.01f, 0.9f, 5e-4f, 30, 0.1f) == NULL, "reject lr < 0");
    TEST_CHECK(create_sgd_optimizer(NAN, 0.9f, 5e-4f, 30, 0.1f) == NULL, "reject lr == NAN");
    TEST_CHECK(create_sgd_optimizer(INFINITY, 0.9f, 5e-4f, 30, 0.1f) == NULL, "reject lr == INF");
    TEST_CHECK(create_sgd_optimizer(0.01f, NAN, 5e-4f, 30, 0.1f) == NULL, "reject momentum == NAN");
    TEST_CHECK(create_sgd_optimizer(0.01f, -0.1f, 5e-4f, 30, 0.1f) == NULL, "reject momentum < 0");
    TEST_CHECK(create_sgd_optimizer(0.01f, 1.0f, 5e-4f, 30, 0.1f) == NULL, "reject momentum == 1");
    TEST_CHECK(create_sgd_optimizer(0.01f, 0.9f, -1e-4f, 30, 0.1f) == NULL, "reject weight_decay < 0");
    TEST_CHECK(create_sgd_optimizer(0.01f, 0.9f, NAN, 30, 0.1f) == NULL, "reject weight_decay == NAN");
    TEST_CHECK(create_sgd_optimizer(0.01f, 0.9f, 5e-4f, -1, 0.1f) == NULL, "reject lr_step_size < 0");
    TEST_CHECK(create_sgd_optimizer(0.01f, 0.9f, 5e-4f, 10, 0.0f) == NULL, "reject lr_gamma <= 0 when step > 0");
    TEST_CHECK(create_sgd_optimizer(0.01f, 0.9f, 5e-4f, 10, NAN) == NULL, "reject lr_gamma == NAN when step > 0");

    // Step 2: Disabled StepLR allows lr_gamma == 0.0f.
    Optimizer *opt = create_sgd_optimizer(0.01f, 0.0f, 0.0f, 0, 0.0f);
    TEST_CHECK(opt != NULL, "accept disabled StepLR with lr_gamma == 0");

    // Step 3: optimizer_add_param guards (NULL, decay flag, shape mismatch, duplicate).
    Tensor *w = create_tensor(1, 1, 2, 3);
    Tensor *g = create_tensor(1, 1, 2, 3);
    Tensor *bad_g = create_tensor(1, 1, 2, 4);

    TEST_CHECK(optimizer_add_param(NULL, w, g, 1) == 0, "reject NULL optimizer");
    TEST_CHECK(optimizer_add_param(opt, NULL, g, 1) == 0, "reject NULL param");
    TEST_CHECK(optimizer_add_param(opt, w, NULL, 1) == 0, "reject NULL grad");
    TEST_CHECK(optimizer_add_param(opt, w, g, 2) == 0, "reject invalid apply_weight_decay=2");
    TEST_CHECK(optimizer_add_param(opt, w, g, -1) == 0, "reject invalid apply_weight_decay=-1");
    TEST_CHECK(optimizer_add_param(opt, w, bad_g, 1) == 0, "reject mismatched param/grad shape");

    TEST_CHECK(optimizer_add_param(opt, w, g, 1) == 1, "accept valid param registration");
    TEST_CHECK(opt->params[0].velocity == NULL, "vanilla SGD skips velocity allocation");
    TEST_CHECK(optimizer_add_param(opt, w, g, 1) == 0, "reject duplicate param registration");

    // Step 4: Capacity limit check (MAX_OPT_PARAMS).
    Optimizer *cap = create_sgd_optimizer(0.01f, 0.0f, 0.0f, 0, 1.0f);
    Tensor *slots[MAX_OPT_PARAMS + 1];
    int all_ok = 1;
    for (int i = 0; i <= MAX_OPT_PARAMS; i++) {
        slots[i] = create_tensor(1, 1, 1, 1);
    }
    for (int i = 0; i < MAX_OPT_PARAMS; i++) {
        if (optimizer_add_param(cap, slots[i], slots[i], 0) != 1) {
            all_ok = 0;
        }
    }
    TEST_CHECK(all_ok == 1, "fill all MAX_OPT_PARAMS slots");
    TEST_CHECK(optimizer_add_param(cap, slots[MAX_OPT_PARAMS], slots[MAX_OPT_PARAMS], 0) == 0,
               "reject slot beyond MAX_OPT_PARAMS");

    for (int i = 0; i <= MAX_OPT_PARAMS; i++) {
        free_tensor(slots[i]);
    }
    free_optimizer(cap);
    free_optimizer(opt);
    free_tensor(w);
    free_tensor(g);
    free_tensor(bad_g);

    optimizer_step(NULL);
    optimizer_step_lr(NULL);
    free_optimizer(NULL);
    TEST_CHECK(1, "NULL-safe step/step_lr/free");
}

static void test_pytorch_sgd_momentum_wd_steplr(void) {
    // Matches PyTorch: torch.optim.SGD(lr=0.1, momentum=0.9, weight_decay=0.01) + StepLR(step_size=2, gamma=0.5)
    real_t lr = 0.1f;
    real_t mu = 0.9f;
    real_t wd = 0.01f;

    Optimizer *opt = create_sgd_optimizer(lr, mu, wd, 2, 0.5f);
    Tensor *w  = create_tensor(1, 1, 1, 2);
    Tensor *gw = create_tensor(1, 1, 1, 2);
    Tensor *b  = create_tensor(1, 1, 1, 2);
    Tensor *gb = create_tensor(1, 1, 1, 2);

    w->data[tensor_idx(w, 0, 0, 0, 0)] = 1.5f;
    w->data[tensor_idx(w, 0, 0, 0, 1)] = -2.0f;
    b->data[tensor_idx(b, 0, 0, 0, 0)] = 0.5f;
    b->data[tensor_idx(b, 0, 0, 0, 1)] = -0.25f;

    TEST_CHECK(optimizer_add_param(opt, w, gw, 1) == 1, "register weight with decay");
    TEST_CHECK(optimizer_add_param(opt, b, gb, 0) == 1, "register bias without decay");
    TEST_CHECK(opt->params[0].velocity != NULL && opt->params[1].velocity != NULL,
               "momentum allocates velocity buffers");

    real_t ref_w[2]  = {1.5f, -2.0f};
    real_t ref_vw[2] = {0.0f, 0.0f};
    real_t ref_b[2]  = {0.5f, -0.25f};
    real_t ref_vb[2] = {0.0f, 0.0f};
    real_t cur_lr = lr;

    real_t grads_w[5][2] = {
        { 0.4f, -0.3f}, {-0.2f, 0.5f}, { 0.7f, 0.1f}, {-0.6f, -0.8f}, { 0.3f, 0.2f}
    };
    real_t grads_b[5][2] = {
        { 0.1f, -0.2f}, { 0.3f, 0.4f}, {-0.5f, 0.2f}, { 0.2f, -0.1f}, {-0.4f, 0.6f}
    };

    for (int step = 0; step < 5; step++) {
        for (int k = 0; k < 2; k++) {
            gw->data[tensor_idx(gw, 0, 0, 0, k)] = grads_w[step][k];
            gb->data[tensor_idx(gb, 0, 0, 0, k)] = grads_b[step][k];
        }

        optimizer_step(opt);

        for (int k = 0; k < 2; k++) {
            real_t g_eff_w = grads_w[step][k] + wd * ref_w[k];
            ref_vw[k] = mu * ref_vw[k] + g_eff_w;
            ref_w[k]  = ref_w[k] - cur_lr * ref_vw[k];

            real_t g_eff_b = grads_b[step][k];
            ref_vb[k] = mu * ref_vb[k] + g_eff_b;
            ref_b[k]  = ref_b[k] - cur_lr * ref_vb[k];

            TEST_NEAR(w->data[tensor_idx(w, 0, 0, 0, k)], ref_w[k], 1e-6f, "weight trajectory matches PyTorch");
            TEST_NEAR(b->data[tensor_idx(b, 0, 0, 0, k)], ref_b[k], 1e-6f, "bias trajectory matches PyTorch (no WD)");
        }

        optimizer_step_lr(opt);
        if ((step + 1) % 2 == 0) {
            cur_lr = cur_lr * 0.5f;
        }
        TEST_NEAR(opt->lr, cur_lr, 1e-7f, "StepLR decays lr on exact epoch boundary");
    }

    free_optimizer(opt);
    free_tensor(w);
    free_tensor(gw);
    free_tensor(b);
    free_tensor(gb);
}

int main(void) {
    test_optimizer_guards();
    test_pytorch_sgd_momentum_wd_steplr();
    return TEST_SUMMARY("Unit: Optimizer");
}
