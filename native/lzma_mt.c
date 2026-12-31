#include <lzma.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LZMA_MT_DEFAULT_BLOCK_SIZE (4ULL << 20)
#define LZMA_MT_MAX_DEFAULT_THREADS 24U
#define LZMA_MT_MAX_EXPLICIT_THREADS 256U
#define LZMA_MT_MEMLIMIT_THREADING (2ULL << 30)
#define LZMA_MT_MEMLIMIT_STOP (8ULL << 30)
#define LZMA_MT_MAX_INITIAL_OUT (256ULL << 20)

static uint32_t resolve_threads(uint32_t threads) {
    if (threads == 0) {
        uint32_t n = lzma_cputhreads();
        if (n == 0) {
            return 1;
        }
        return n > LZMA_MT_MAX_DEFAULT_THREADS ? LZMA_MT_MAX_DEFAULT_THREADS : n;
    }
    if (threads > LZMA_MT_MAX_EXPLICIT_THREADS) {
        return LZMA_MT_MAX_EXPLICIT_THREADS;
    }
    return threads;
}

static int grow_buffer(uint8_t **buf, size_t *cap) {
    if (*cap > SIZE_MAX / 2) {
        return -1;
    }
    size_t new_cap = (*cap) * 2;
    uint8_t *tmp = (uint8_t *)realloc(*buf, new_cap);
    if (!tmp) {
        return -1;
    }
    *buf = tmp;
    *cap = new_cap;
    return 0;
}

static void shrink_buffer(uint8_t **buf, size_t used, size_t cap) {
    if (used == 0) {
        free(*buf);
        *buf = NULL;
        return;
    }
    if (cap > used && (cap - used) > (cap >> 3)) {
        uint8_t *tmp = (uint8_t *)realloc(*buf, used);
        if (tmp) {
            *buf = tmp;
        }
    }
}

static int run_stream_to_buf(lzma_stream *strm,
                             const uint8_t *in,
                             size_t in_len,
                             size_t init_cap,
                             uint8_t **out_ptr,
                             size_t *out_len) {
    static const uint8_t empty_byte = 0;
    size_t cap = init_cap > 0 ? init_cap : 4096;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) {
        return (int)LZMA_MEM_ERROR;
    }

    strm->next_in = (in != NULL) ? in : &empty_byte;
    strm->avail_in = in_len;
    strm->next_out = buf;
    strm->avail_out = cap;

    lzma_ret ret = LZMA_OK;
    for (;;) {
        ret = lzma_code(strm, LZMA_FINISH);
        if (ret == LZMA_STREAM_END) {
            break;
        }
        if (ret == LZMA_OK) {
            if (strm->avail_out == 0) {
                size_t used = (size_t)(strm->next_out - buf);
                if (grow_buffer(&buf, &cap) != 0) {
                    free(buf);
                    return (int)LZMA_MEM_ERROR;
                }
                strm->next_out = buf + used;
                strm->avail_out = cap - used;
            }
            continue;
        }
        if (ret == LZMA_BUF_ERROR && strm->avail_out == 0) {
            size_t used = (size_t)(strm->next_out - buf);
            if (grow_buffer(&buf, &cap) != 0) {
                free(buf);
                return (int)LZMA_MEM_ERROR;
            }
            strm->next_out = buf + used;
            strm->avail_out = cap - used;
            continue;
        }
        free(buf);
        return (int)ret;
    }

    size_t used = (size_t)(strm->next_out - buf);
    shrink_buffer(&buf, used, cap);
    *out_ptr = buf;
    *out_len = used;
    return (int)LZMA_OK;
}

int lzma_mt_compress(const uint8_t *in,
                     size_t in_len,
                     uint8_t **out_ptr,
                     size_t *out_len,
                     uint32_t preset,
                     uint32_t threads,
                     uint64_t block_size) {
    if (!out_ptr || !out_len) {
        return (int)LZMA_PROG_ERROR;
    }
    if (!in && in_len > 0) {
        return (int)LZMA_PROG_ERROR;
    }
    *out_ptr = NULL;
    *out_len = 0;

    lzma_mt mt;
    memset(&mt, 0, sizeof(mt));
    mt.flags = 0;
    mt.threads = resolve_threads(threads);
    mt.block_size = (block_size == 0) ? LZMA_MT_DEFAULT_BLOCK_SIZE : block_size;
    mt.timeout = 0;
    mt.preset = preset;
    mt.filters = NULL;
    mt.check = LZMA_CHECK_CRC64;

    lzma_stream strm = LZMA_STREAM_INIT;
    lzma_ret ret = lzma_stream_encoder_mt(&strm, &mt);
    if (ret != LZMA_OK) {
        return (int)ret;
    }

    size_t init_cap;
    if (in_len == 0) {
        init_cap = 128;
    } else if (in_len < 65536) {
        init_cap = in_len + 1024;
    } else {
        init_cap = (in_len / 2) + 65536;
        if (init_cap > LZMA_MT_MAX_INITIAL_OUT) {
            init_cap = LZMA_MT_MAX_INITIAL_OUT;
        }
    }

    int rc = run_stream_to_buf(&strm, in, in_len, init_cap, out_ptr, out_len);
    lzma_end(&strm);
    return rc;
}

static int decompress_st(const uint8_t *in,
                         size_t in_len,
                         uint32_t flags,
                         size_t init_cap,
                         uint8_t **out_ptr,
                         size_t *out_len) {
    lzma_stream strm = LZMA_STREAM_INIT;
    lzma_ret ret = lzma_stream_decoder(&strm, LZMA_MT_MEMLIMIT_STOP, flags);
    if (ret != LZMA_OK) {
        return (int)ret;
    }
    int rc = run_stream_to_buf(&strm, in, in_len, init_cap, out_ptr, out_len);
    lzma_end(&strm);
    return rc;
}

int lzma_mt_decompress(const uint8_t *in,
                       size_t in_len,
                       uint8_t **out_ptr,
                       size_t *out_len,
                       uint32_t threads) {
    if (!out_ptr || !out_len) {
        return (int)LZMA_PROG_ERROR;
    }
    *out_ptr = NULL;
    *out_len = 0;

    if (!in || in_len == 0) {
        return (int)LZMA_DATA_ERROR;
    }

    const uint32_t flags = LZMA_CONCATENATED;

    size_t init_cap;
    if (in_len < 16384) {
        init_cap = 4096;
    } else if (in_len > (LZMA_MT_MAX_INITIAL_OUT / 4)) {
        init_cap = LZMA_MT_MAX_INITIAL_OUT;
    } else {
        init_cap = in_len * 4;
    }

    lzma_mt mt;
    memset(&mt, 0, sizeof(mt));
    mt.flags = flags;
    mt.threads = resolve_threads(threads);
    mt.memlimit_threading = LZMA_MT_MEMLIMIT_THREADING;
    mt.memlimit_stop = LZMA_MT_MEMLIMIT_STOP;

    lzma_stream strm = LZMA_STREAM_INIT;
    lzma_ret ret = lzma_stream_decoder_mt(&strm, &mt);
    if (ret != LZMA_OK) {
        if (ret == LZMA_FORMAT_ERROR || ret == LZMA_OPTIONS_ERROR ||
            ret == LZMA_UNSUPPORTED_CHECK) {
            return decompress_st(in, in_len, flags, init_cap, out_ptr, out_len);
        }
        return (int)ret;
    }

    int rc = run_stream_to_buf(&strm, in, in_len, init_cap, out_ptr, out_len);
    lzma_end(&strm);

    if (rc == (int)LZMA_FORMAT_ERROR || rc == (int)LZMA_OPTIONS_ERROR) {
        return decompress_st(in, in_len, flags, init_cap, out_ptr, out_len);
    }
    return rc;
}

void lzma_mt_free(void *ptr) {
    free(ptr);
}
