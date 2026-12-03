#include "ggml-hexagon/htp-mm-dispatch.h"

#include <cstdio>

static int n_fail = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++n_fail;
    }
}

int main() {
    // m <= 4 never reaches HMX, so the rule must stay out of the way there.
    expect(!htp_mm_dispatch_dense_prefer_hvx(0, -1), "m=0 is invalid");
    expect(!htp_mm_dispatch_dense_prefer_hvx(1, -1), "m=1 is below the HMX gate");
    expect(!htp_mm_dispatch_dense_prefer_hvx(4, -1), "m=4 is at the HMX gate");

    // Narrow batches stay on HVX, HMX takes over at the limit.
    expect(htp_mm_dispatch_dense_prefer_hvx(5, -1), "m=5 prefers HVX");
    expect(htp_mm_dispatch_dense_prefer_hvx(6, -1), "m=6 prefers HVX");
    expect(htp_mm_dispatch_dense_prefer_hvx(7, -1), "m=7 prefers HVX");
    expect(htp_mm_dispatch_dense_prefer_hvx(11, -1), "m=11 prefers HVX");
    expect(!htp_mm_dispatch_dense_prefer_hvx(12, -1), "m=12 does not prefer HVX");
    expect(!htp_mm_dispatch_dense_prefer_hvx(13, -1), "m=13 does not prefer HVX");
    expect(!htp_mm_dispatch_dense_prefer_hvx(32, -1), "m=32 does not prefer HVX");

    // Override: a positive value lowers the limit, 0 and -1 keep the default.
    expect(htp_mm_dispatch_dense_prefer_hvx(6, 8), "override 8 keeps m=6 on HVX");
    expect(!htp_mm_dispatch_dense_prefer_hvx(8, 8), "override 8 sends m=8 to HMX");
    expect(htp_mm_dispatch_dense_prefer_hvx(11, 0), "override 0 keeps the default");
    expect(htp_mm_dispatch_dense_prefer_hvx(11, -1), "override -1 keeps the default");

    // The override cannot push the limit above the measured crossover.
    expect(!htp_mm_dispatch_dense_prefer_hvx(12, 64), "override is clamped at the limit");
    expect(htp_mm_dispatch_dense_prefer_hvx(11, 64), "clamped override still covers m=11");

    // A limit at the HMX gate turns the rule off, it cannot re-enable m <= 4.
    expect(!htp_mm_dispatch_dense_prefer_hvx(4, 4), "override 4 does not affect m=4");
    expect(!htp_mm_dispatch_dense_prefer_hvx(5, 4), "override 4 disables the rule");

    if (n_fail == 0) {
        std::printf("test-hexagon-mm-dispatch: all checks passed\n");
        return 0;
    }
    std::printf("test-hexagon-mm-dispatch: %d check(s) failed\n", n_fail);
    return 1;
}
