#include "arg.h"
#include "common.h"
#include "log.h"

#include "cli-context.h"
#include "../../src/llama-ext.h" // staging API: llama_model_check_moe_experts

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <signal.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
static void signal_handler(int) {
    if (cli_context::interrupted().load()) {
        // second Ctrl+C - exit immediately
        // make sure to clear colors before exiting (not using LOG or console.cpp here to avoid deadlock)
        fprintf(stdout, "\033[0m\n");
        fflush(stdout);
        std::exit(130);
    }
    cli_context::interrupted().store(true);
}
#endif

// satisfies -Wmissing-declarations
int llama_cli(int argc, char ** argv);

int llama_cli(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--check-moe-experts") == 0) {
        if (argc != 4) {
            fprintf(stderr, "usage: llama-cli --check-moe-experts GGUF PACK\n");
            return 1;
        }
        try {
            llama_model_check_moe_experts(argv[2], argv[3]);
            printf("MoE expert pack matches model metadata\n");
            return 0;
        } catch (const std::exception & e) {
            fprintf(stderr, "MoE expert pack check failed: %s\n", e.what());
            return 1;
        }
    }

    common_params params;

    params.verbosity = LOG_LEVEL_ERROR; // by default, less verbose logs

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CLI)) {
        return 1;
    }

    if (params.moe_experts_path.empty()) {
        if (const char * packed_dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR")) {
            params.moe_experts_path = packed_dir;
        }
    }
    if (params.moe_experts_path.empty() && params.moe_slot_bank) {
        fprintf(stderr, "--moe-slot-bank requires --moe-experts\n");
        return 1;
    }
    if (!params.moe_experts_path.empty()) {
        const bool speculative = std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
                [](auto type) { return type != COMMON_SPECULATIVE_TYPE_NONE; });
        if (!params.server_base.empty() || params.n_parallel != 1 || params.moe_cache_size ||
                params.load_mtp || params.speculative.has_dft() || params.speculative.has_synth()) {
            fprintf(stderr, "external MoE experts require local single-sequence inference without the GGUF MoE cache\n");
            return 1;
        }
        // a speculative step verifies the draft tokens in one ubatch, and the bank caps the
        // ubatch at slots / top-k, so the default bank of top-k slots cannot hold that batch
        if (speculative && params.moe_slot_bank == 0) {
            fprintf(stderr, "speculative decoding with external MoE experts needs --moe-slot-bank of at least "
                    "top-k * (n_max + 1); the default bank of top-k slots holds one row per layer\n");
            return 1;
        }
        if (params.fit_params_print) {
            fprintf(stderr, "--fit-print does not account for the external MoE bank\n");
            return 1;
        }
        if (params.fit_params) {
            fprintf(stderr, "external MoE experts disable automatic memory fitting\n");
            params.fit_params = false;
        }
    }

    llama_backend_init();
    llama_numa_init(params.numa);

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    cli_context ctx_cli(params);

    if (!ctx_cli.init()) {
        return 1;
    }

    return ctx_cli.run();
}
