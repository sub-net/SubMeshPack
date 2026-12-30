/*
 * C99 smoke test for libsub_meshpack.
 *
 * cc -std=c99 -Wall -Wextra -Werror -pedantic smoke_c_ffi.c \
 *    -Icrates/sub-meshpack-ffi/include -L<libdir> -Wl,-rpath,<libdir> -lsub_meshpack
 *
 * Usage: smoke_c_ffi <sample.glb>
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_meshpack.h"

static uint8_t *slurp(const char *path, size_t *len_out) {
    FILE *fp = fopen(path, "rb");
    long n;
    uint8_t *buf;
    if (!fp) {
        fprintf(stderr, "smoke: cannot open %s\n", path);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    n = ftell(fp);
    if (n <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, fp) != (size_t)n) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = (size_t)n;
    return buf;
}

int main(int argc, char **argv) {
    const char *ver = sub_meshpack_version();
    size_t glb_len = 0;
    uint8_t *glb;
    uint8_t *smp = NULL;
    size_t smp_len = 0;
    uint8_t *out = NULL;
    size_t out_len = 0;
    int32_t rc;

    if (!ver || strcmp(ver, SUB_MESHPACK_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke: version mismatch\n");
        return 1;
    }
    printf("version %s\n", ver);

    rc = sub_meshpack_pack(NULL, 8, &smp, &smp_len);
    if (rc != SUB_MESHPACK_ERR_NULL) {
        fprintf(stderr, "smoke: expected NULL pack error, got %d\n", rc);
        return 1;
    }
    if (!sub_meshpack_error() || sub_meshpack_error()[0] == '\0') {
        fprintf(stderr, "smoke: expected error text after NULL pack\n");
        return 1;
    }

    if (argc < 2) {
        fprintf(stderr, "usage: smoke_c_ffi <sample.glb>\n");
        return 1;
    }

    glb = slurp(argv[1], &glb_len);
    if (!glb) {
        return 1;
    }

    rc = sub_meshpack_pack(glb, glb_len, &smp, &smp_len);
    if (rc != SUB_MESHPACK_OK || !smp || smp_len < 32) {
        fprintf(stderr, "smoke: pack failed: %s\n", sub_meshpack_error());
        free(glb);
        return 1;
    }
    if (memcmp(smp, "SMP4", 4) != 0) {
        fprintf(stderr, "smoke: packed magic is not SMP4\n");
        sub_meshpack_free(smp, smp_len);
        free(glb);
        return 1;
    }
    printf("packed %zu bytes\n", smp_len);

    rc = sub_meshpack_unpack(smp, smp_len, &out, &out_len);
    sub_meshpack_free(smp, smp_len);
    if (rc != SUB_MESHPACK_OK || !out || out_len < 12) {
        fprintf(stderr, "smoke: unpack failed: %s\n", sub_meshpack_error());
        free(glb);
        return 1;
    }
    if (memcmp(out, "glTF", 4) != 0) {
        fprintf(stderr, "smoke: unpack did not write a GLB\n");
        sub_meshpack_free(out, out_len);
        free(glb);
        return 1;
    }
    printf("unpacked glb %zu bytes\n", out_len);
    sub_meshpack_free(out, out_len);
    out = NULL;
    out_len = 0;

    smp = NULL;
    smp_len = 0;
    rc = sub_meshpack_pack_profile(glb, glb_len, 14, 8, 1, 1, &smp, &smp_len);
    if (rc != SUB_MESHPACK_OK || !smp || smp_len < 32) {
        fprintf(stderr, "smoke: pack_profile failed: %s\n", sub_meshpack_error());
        free(glb);
        return 1;
    }
    if (memcmp(smp, "SMP4", 4) != 0 || smp[6] != 14 || smp[7] != 8) {
        fprintf(stderr, "smoke: pack_profile header mismatch\n");
        sub_meshpack_free(smp, smp_len);
        free(glb);
        return 1;
    }
    rc = sub_meshpack_unpack(smp, smp_len, &out, &out_len);
    sub_meshpack_free(smp, smp_len);
    if (rc != SUB_MESHPACK_OK || !out || out_len < 12 || memcmp(out, "glTF", 4) != 0) {
        fprintf(stderr, "smoke: unpack profile failed: %s\n", sub_meshpack_error());
        sub_meshpack_free(out, out_len);
        free(glb);
        return 1;
    }
    printf("packed profile %zu bytes -> unpacked %zu bytes\n", smp_len, out_len);

    sub_meshpack_free(out, out_len);
    free(glb);
    printf("smoke_c_ffi: PASS\n");
    return 0;
}
