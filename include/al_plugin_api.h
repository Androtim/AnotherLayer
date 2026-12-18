/* AnotherLayer Plugin C-ABI Header (ABI v1)
 *
 * Generic, opt-in extension contract for out-of-tree upscalers, HUD/diagnostic
 * overlays, input mappers, and telemetry sinks.
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 */

#ifndef ANOTHERLAYER_PLUGIN_API_H
#define ANOTHERLAYER_PLUGIN_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AL_PLUGIN_ABI_VERSION 1u
#define AL_PLUGIN_MAGIC       0x414C5047u /* "ALPG" */

/* Capability bitmask flags (AlPluginInfo.capabilities) */
#define AL_PLUGIN_CAP_UPSCALER  (1u << 0)
#define AL_PLUGIN_CAP_OVERLAY   (1u << 1)
#define AL_PLUGIN_CAP_INPUT     (1u << 2)
#define AL_PLUGIN_CAP_TELEMETRY (1u << 3)

/* Host log levels (AlHostLogFn) */
#define AL_LOG_ERROR 1u
#define AL_LOG_WARN  2u
#define AL_LOG_INFO  3u
#define AL_LOG_DEBUG 4u

#if defined(_WIN32)
#define AL_PLUGIN_EXPORT __declspec(dllexport)
#else
#define AL_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

typedef void (*AlHostLogFn)(uint32_t level, const char* message_utf8);

typedef struct AlHostServices {
    uint32_t    abi_version;
    uint32_t    struct_size;
    const char* host_version;
    AlHostLogFn log_fn;
    uintptr_t   reserved[4];
} AlHostServices;

typedef struct AlPluginInfo {
    uint32_t    abi_version;
    uint32_t    magic;
    uint32_t    struct_size;
    uint32_t    capabilities;
    const char* name;
    const char* version;
    const char* author;
    const char* license;
} AlPluginInfo;

typedef int32_t (*AlPluginInitFn)(const AlHostServices* host);
typedef void    (*AlPluginShutdownFn)(void);
typedef void    (*AlPluginOnFrameEndFn)(uint64_t frame_index, uint64_t delta_us);
typedef int32_t (*AlPluginPollInputFn)(void);

typedef struct AlPluginVtable {
    uint32_t             struct_size;
    AlPluginInitFn       init;
    AlPluginShutdownFn   shutdown;
    AlPluginOnFrameEndFn on_frame_end;
    AlPluginPollInputFn  poll_input;
} AlPluginVtable;

/* Every v1 plugin shared library exports this symbol.
 * Return 0 on success after filling out_info and out_vtable.
 */
typedef int32_t (*AlPluginDescribeV1Fn)(AlPluginInfo* out_info, AlPluginVtable* out_vtable);

AL_PLUGIN_EXPORT int32_t al_plugin_describe_v1(
    AlPluginInfo* out_info,
    AlPluginVtable* out_vtable
);

#ifdef __cplusplus
}
#endif

#endif /* ANOTHERLAYER_PLUGIN_API_H */
