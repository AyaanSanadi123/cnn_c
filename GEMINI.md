# Project Rules (`cnn_c`)

## Workflow
- I am handwriting most of this codebase to learn. Do not edit or create files unless I explicitly ask you to.
- Discuss design and `.h` interfaces first before writing implementation code.
- Don't set unsolicited milestones or roadmaps — follow my pace.

## Architecture Conventions
- Fundamental data unit: `Tensor` in **NHWC** layout (`N, H, W, C`) with `real_t`.
- Every layer keeps a uniform 4-function API:
  - `create_<layer>`, `free_<layer>`
  - `<layer>_forward`, `<layer>_backprop` (strictly one forward and one backward function)
- Pre-allocate `out` and `d_in` once inside `create_<layer>` (no `malloc`/`free` per pass).

## C Coding Style
- Prioritize readability and beginner-friendly explicitness over clever tricks.
- Always index tensors explicitly via `tensor_idx(...)` instead of pointer-offset aliases (`x[k]`, `p[k]`).
- Always use explicit `if / else` statements instead of ternary operators (`? :`).
- Write math formulas directly as written on paper instead of branchless shortcuts.
- Break functions into clearly numbered step comments (`// Step 1: ...`) explaining *why* each step is there.
