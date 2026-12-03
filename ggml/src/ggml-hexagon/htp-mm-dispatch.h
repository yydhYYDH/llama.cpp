#ifndef HTP_MM_DISPATCH_H
#define HTP_MM_DISPATCH_H

// Pure decision logic for the dense (MUL_MAT) narrow-batch dispatch.
//
// Kept header-only and dependency-free so it can be unit tested on the host
// (see tests/test-hexagon-mm-dispatch.cpp) instead of only on the DSP.
//
// The two dense kernels scale differently with the activation row count m:
//   - HVX dots the quantised weight tiles straight from DDR and issues one row
//     group at a time, so its cost grows with m but it has no VTCM dequantise
//     step to pay for.
//   - HMX first dequantises every weight tile to f16 in VTCM, which costs almost
//     the same no matter how many rows follow, so it wins once m is large enough.
//
// Measured on SM8850 / Hexagon v81 and SM8750 / v79, same binary,
// GGML_HEXAGON_MM_SELECT=2 (HMX) vs =1 (HVX), q6_K. HVX wins for the narrow
// batches and HMX takes over once the row count is large:
//
//   2048x8192   v81 : m=5 HVX 511 us vs HMX 637 us; m=6 545 vs 647;
//                     m=7 609 vs 645; m=8 642 vs 641; m=12 851 vs 641
//   2048x248144 v81 : m=5 HVX 9601 us vs HMX 13858 us; m=7 12589 vs 13943;
//                     m=8 13900 vs 13872; m=18 29440 vs 14046
//   2048x8192   v79 : m=5 587 vs 819; m=6 642 vs 820; m=7 717 vs 820;
//                     m=8 770 vs 821; m=12 1052 vs 822
//
// The limit is 12 rather than 8 because the crossover moves with the shape and the
// device: the m=8 tie is within the run-to-run spread, and HVX stays ahead on the
// wider projection shape up to m=7 on both devices. The band m=8..11 is a deliberate
// tolerance rather than a measured win on every shape, and HMX takes over sharply
// from m=12 (2048x248144 v81: m=11 HVX 18779 vs HMX 18827, m=12 HVX 20221 vs 14001).

// Smallest number of activation rows that the HMX path accepts
// (HTP_MM_HMX_MIN_NROWS). This is a feasibility bound, not a cost one: below it
// the tensor core cannot be fed, so it applies to MUL_MAT_ID as well. It stays a
// separate constant because the same value also sizes the HMX prefetch depth.
#define HTP_MM_DISPATCH_HMX_MIN_NROWS 4

// Rows below which the dense HVX path is cheaper than HMX. At this value and
// above, HMX is faster for every measured shape. This is a cost bound only and
// does not apply to MUL_MAT_ID.
#define HTP_MM_DISPATCH_HVX_MAX_ROWS 12

// Should the dense HVX path be preferred over HMX for this many activation rows?
//
// m            : activation rows (n_tokens of the batch)
// env_override : -1 = use the default row limit, >0 = explicit limit
//
// Returns false for m >= the limit, and also for m <= HTP_MM_DISPATCH_HMX_MIN_NROWS
// because those rows never reach HMX in the first place. The override is clamped
// so that it can only lower the limit, and a limit at the gate disables the rule.
// The caller checks the feasibility bound separately, since it applies to every op.
static inline bool htp_mm_dispatch_dense_prefer_hvx(int m, int env_override) {
    int max_rows = env_override > 0 ? env_override : HTP_MM_DISPATCH_HVX_MAX_ROWS;
    if (max_rows > HTP_MM_DISPATCH_HVX_MAX_ROWS) {
        max_rows = HTP_MM_DISPATCH_HVX_MAX_ROWS;
    }
    if (m <= HTP_MM_DISPATCH_HMX_MIN_NROWS) {
        return false;
    }
    return m < max_rows;
}

#endif  // HTP_MM_DISPATCH_H
