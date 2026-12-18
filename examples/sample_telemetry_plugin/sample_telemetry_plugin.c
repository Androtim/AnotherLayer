/* AnotherLayer Reference C11 Telemetry Plugin (ABI v1)
 *
 * Pure C11 with zero external libraries. Demonstrates:
 *   - al_plugin_describe_v1 handshake
 *   - init / on_frame_end / shutdown lifecycle
 *   - host logging via AlHostServices::log_fn
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#include "al_plugin_api.h"

#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

_Static_assert(
    sizeof(AlHostServices) == 8u + 6u * sizeof(uintptr_t),
    "AlHostServices C ABI layout mismatch"
);
_Static_assert(
    sizeof(AlPluginInfo) == 16u + 4u * sizeof(uintptr_t),
    "AlPluginInfo C ABI layout mismatch"
);
_Static_assert(
    sizeof(AlPluginVtable) == 5u * sizeof(uintptr_t),
    "AlPluginVtable C ABI layout mismatch"
);

static AlHostLogFn g_log = NULL;
static uint64_t g_frame_count = 0;
static uint64_t g_total_delta_us = 0;
static uint64_t g_last_frame_index = 0;

static int32_t sample_init(const AlHostServices* host) {
    char msg[192];
    if (!host || host->abi_version != AL_PLUGIN_ABI_VERSION ||
        host->struct_size < (uint32_t)sizeof(AlHostServices)) {
        return -1;
    }

    g_log = host->log_fn;
    g_frame_count = 0;
    g_total_delta_us = 0;
    g_last_frame_index = 0;

    if (g_log) {
        snprintf(
            msg,
            sizeof(msg),
            "sample-telemetry initialized (host=%s, abi=v%u)",
            host->host_version ? host->host_version : "unknown",
            (unsigned)host->abi_version
        );
        g_log(AL_LOG_INFO, msg);
    }
    return 0;
}

static void sample_on_frame_end(uint64_t frame_index, uint64_t delta_us) {
    char msg[192];
    g_frame_count += 1;
    g_total_delta_us += delta_us;
    g_last_frame_index = frame_index;

    if (g_log && (g_frame_count == 1u || (g_frame_count % 60u) == 0u)) {
        snprintf(
            msg,
            sizeof(msg),
            "sample-telemetry frame=%" PRIu64 " count=%" PRIu64 " delta_us=%" PRIu64,
            frame_index,
            g_frame_count,
            delta_us
        );
        g_log(AL_LOG_INFO, msg);
    }
}

static void sample_shutdown(void) {
    char msg[192];
    if (g_log) {
        snprintf(
            msg,
            sizeof(msg),
            "sample-telemetry shutdown (frames=%" PRIu64 ", last_frame=%" PRIu64
            ", total_delta_us=%" PRIu64 ")",
            g_frame_count,
            g_last_frame_index,
            g_total_delta_us
        );
        g_log(AL_LOG_INFO, msg);
    }
    g_log = NULL;
}

AL_PLUGIN_EXPORT int32_t al_plugin_describe_v1(
    AlPluginInfo* out_info,
    AlPluginVtable* out_vtable
) {
    if (!out_info || !out_vtable) {
        return -1;
    }

    *out_info = (AlPluginInfo){
        .abi_version = AL_PLUGIN_ABI_VERSION,
        .magic = AL_PLUGIN_MAGIC,
        .struct_size = (uint32_t)sizeof(AlPluginInfo),
        .capabilities = AL_PLUGIN_CAP_TELEMETRY,
        .name = "Sample Telemetry Plugin",
        .version = "1.0.0",
        .author = "AnotherLayer Contributors",
        .license = "MIT OR Apache-2.0",
    };

    *out_vtable = (AlPluginVtable){
        .struct_size = (uint32_t)sizeof(AlPluginVtable),
        .init = sample_init,
        .shutdown = sample_shutdown,
        .on_frame_end = sample_on_frame_end,
        .poll_input = NULL,
    };

    return 0;
}
