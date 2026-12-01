#include "ggml-hexagon/htp-repack.h"

#include <cstring>
#include <vector>

struct pack_case {
    ggml_type type;
    int64_t ne0;
    int64_t ne1;
    size_t raw;
    size_t tiled;
    uint64_t digest;
};

// The expected hashes are from v0.4.7's host repacker for these GGUF bytes.
static const pack_case pack_cases[] = {
    { GGML_TYPE_Q2_K, 2048,  512, 344064, 344064, UINT64_C(0x1f470a9070d2bf5d) },
    { GGML_TYPE_Q2_K,  512, 2048, 344064, 344064, UINT64_C(0xa1a37527a3dcb421) },
    { GGML_TYPE_Q3_K, 2048,  512, 450560, 524288, UINT64_C(0xd9e5a31871df6441) },
    { GGML_TYPE_Q3_K,  512, 2048, 450560, 524288, UINT64_C(0xc4b37e2b6e63f931) },
    { GGML_TYPE_Q2_K,  256,   33,   2772,   5376, UINT64_C(0xedca86509a26ded5) },
    { GGML_TYPE_Q3_K,  256,   33,   3630,   8192, UINT64_C(0xb238ab629805e5bc) },
};

static std::vector<uint8_t> make_raw(const pack_case & test) {
    std::vector<uint8_t> raw(test.raw);
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = (uint8_t) (i * 29 + i / 17);
    }

    // Use exact binary16 fractions for the scale fields at the end of each block.
    const uint16_t scales[] = { 0x3400, 0x3000 };
    const size_t scale_bytes = test.type == GGML_TYPE_Q2_K ? sizeof(scales) : sizeof(scales[0]);
    const size_t block_size = ggml_type_size(test.type);
    for (size_t end = block_size; end <= raw.size(); end += block_size) {
        memcpy(raw.data() + end - scale_bytes, scales, scale_bytes);
    }
    return raw;
}

static uint64_t hash_packed_bytes(const uint8_t * data, size_t size) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; ++i) {
        hash = (hash ^ data[i]) * UINT64_C(1099511628211);
    }
    return hash;
}

int main() {
    const uint16_t endian = 1;
    const bool little_endian = *(const uint8_t *) &endian == 1;
    for (const auto & test : pack_cases) {
        const auto raw = make_raw(test);
        std::vector<uint8_t> tiled(test.tiled + 1, 0xff);

        const auto sizes = htp_get_tiled_expert_sizes(test.type, test.ne0, test.ne1);
        GGML_ASSERT(sizes.raw == test.raw);
        GGML_ASSERT(sizes.tiled == test.tiled);
        GGML_ASSERT(htp_pack_tiled_expert(tiled.data(), tiled.size(), raw.data(), raw.size(),
                                        test.type, test.ne0, test.ne1) == test.tiled);
        GGML_ASSERT(tiled.back() == 0xff);
        if (little_endian) {
            GGML_ASSERT(hash_packed_bytes(tiled.data(), test.tiled) == test.digest);
        }
    }

    GGML_ASSERT(htp_get_tiled_expert_sizes(GGML_TYPE_Q4_K, 256, 1).tiled == 0);
    GGML_ASSERT(htp_get_tiled_expert_sizes(GGML_TYPE_Q2_K, 255, 1).tiled == 0);
    GGML_ASSERT(htp_get_tiled_expert_sizes(GGML_TYPE_Q3_K, 256, INT64_MAX).tiled == 0);

    const auto sizes = htp_get_tiled_expert_sizes(GGML_TYPE_Q2_K, 256, 1);
    std::vector<uint8_t> raw(sizes.raw + 2, 0);
    std::vector<uint8_t> tiled(sizes.tiled, 0xff);
    GGML_ASSERT(htp_pack_tiled_expert(tiled.data(), sizes.tiled - 1, raw.data(), sizes.raw, GGML_TYPE_Q2_K, 256, 1) == 0);
    GGML_ASSERT(htp_pack_tiled_expert(tiled.data(), sizes.tiled, raw.data(), sizes.raw - 1, GGML_TYPE_Q2_K, 256, 1) == 0);
    GGML_ASSERT(htp_pack_tiled_expert(tiled.data(), sizes.tiled, tiled.data(), sizes.raw, GGML_TYPE_Q2_K, 256, 1) == 0);
    GGML_ASSERT(htp_pack_tiled_expert(tiled.data(), sizes.tiled, raw.data() + 2, sizes.raw, GGML_TYPE_Q2_K, 256, 1) == 0);
    GGML_ASSERT(tiled == std::vector<uint8_t>(sizes.tiled, 0xff));
    return 0;
}
