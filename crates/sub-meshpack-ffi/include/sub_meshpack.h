/*
 * SubMeshPack C99 API
 * Copyright (c) 2026 Sub-Net e.U. and SubMeshPack contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef SUB_MESHPACK_H
#define SUB_MESHPACK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_MESHPACK_VERSION_MAJOR 0
#define SUB_MESHPACK_VERSION_MINOR 1
#define SUB_MESHPACK_VERSION_PATCH 0
#define SUB_MESHPACK_VERSION_STRING "0.1.0"

#define SUB_MESHPACK_OK 0
#define SUB_MESHPACK_ERR_NULL -1
#define SUB_MESHPACK_ERR_ARG -2
#define SUB_MESHPACK_ERR_CODEC -3
#define SUB_MESHPACK_ERR_PANIC -4

/* NUL-terminated crate version. Does not change the last error. */
const char *sub_meshpack_version(void);

/*
 * Thread-local message from the last failed call on this thread, or "".
 * The pointer stays valid until the next fallible call on the same thread.
 */
const char *sub_meshpack_error(void);

/* Last integer status from a fallible call on this thread. */
int32_t sub_meshpack_error_code(void);

/*
 * Pack GLB bytes into a newly allocated SMP buffer.
 * On success, `*out` and `*out_len` describe a buffer the caller must release
 * with sub_meshpack_free(). Returns SUB_MESHPACK_OK or a negative error code.
 */
int32_t sub_meshpack_pack(
    const uint8_t *glb,
    size_t glb_len,
    uint8_t **out,
    size_t *out_len
);

/*
 * Unpack SMP bytes into a newly allocated GLB buffer.
 * On success, `*out` and `*out_len` describe a buffer the caller must release
 * with sub_meshpack_free(). Returns SUB_MESHPACK_OK or a negative error code.
 */
int32_t sub_meshpack_unpack(
    const uint8_t *smp,
    size_t smp_len,
    uint8_t **out,
    size_t *out_len
);

/* Release a buffer returned by pack or unpack. NULL is ignored. */
void sub_meshpack_free(uint8_t *buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* SUB_MESHPACK_H */
