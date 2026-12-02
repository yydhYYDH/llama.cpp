#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_hexagon_init(void);

GGML_BACKEND_API bool ggml_backend_is_hexagon(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_hexagon_reg(void);

// Registry procedure "ggml_backend_hexagon_get_arch" returns the configured HTP skel architecture.
typedef int (*ggml_backend_hexagon_get_arch_t)(ggml_backend_reg_t reg);

// Registry procedures for pre-tiled Q2_K/Q3_K expert banks on one HTP device.
// Allocate contiguous whole-bank tensors [K, N, slots, 1] with the returned type.
typedef ggml_backend_buffer_type_t (*ggml_backend_hexagon_expert_buft_t)(ggml_backend_dev_t dev);
// Returns the physical bytes in one slot, or zero for an invalid bank.
typedef size_t (*ggml_backend_hexagon_expert_slot_size_t)(const struct ggml_tensor * bank);
// The caller must serialize uploads with graph submission and publish slots after success.
typedef bool (*ggml_backend_hexagon_set_tiled_expert_t)(struct ggml_tensor * bank, int64_t slot, const void * data, size_t size);

#ifdef  __cplusplus
}
#endif
