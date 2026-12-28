#ifndef TEST_COMMON_H
#define TEST_COMMON_H

#include <stdio.h>
#include <math.h>
#include "cnn/tensor/tensor.h"

static int g_test_passed = 0;
static int g_test_failed = 0;

// Records a boolean assertion and prints the exact file and line on failure.
static void test_check_impl(int cond, const char *desc, const char *file, int line) {
    if (cond) {
        g_test_passed += 1;
    } else {
        g_test_failed += 1;
        fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, desc);
    }
}

// Records a floating-point proximity check and prints both values on failure.
static void test_near_impl(real_t actual, real_t expected, real_t tol,
                           const char *desc, const char *file, int line) {
    if (isfinite(actual) && isfinite(expected) && fabsf(actual - expected) <= tol) {
        g_test_passed += 1;
    } else {
        g_test_failed += 1;
        fprintf(stderr, "  [FAIL] %s:%d: %s (actual=%.6g, expected=%.6g, tol=%.6g)\n",
                file, line, desc, (double)actual, (double)expected, (double)tol);
    }
}

// Prints the suite summary and returns 0 when all checks passed, 1 otherwise.
static int test_summary_impl(const char *suite_name) {
    if (g_test_failed == 0) {
        printf("[PASS] %s: %d passed, 0 failed\n", suite_name, g_test_passed);
        return 0;
    } else {
        printf("[FAIL] %s: %d passed, %d failed\n", suite_name, g_test_passed, g_test_failed);
        return 1;
    }
}

#define TEST_CHECK(cond, desc) \
    test_check_impl((cond) != 0, (desc), __FILE__, __LINE__)

#define TEST_NEAR(actual, expected, tol, desc) \
    test_near_impl((actual), (expected), (tol), (desc), __FILE__, __LINE__)

#define TEST_SUMMARY(suite_name) \
    test_summary_impl((suite_name))

#endif
