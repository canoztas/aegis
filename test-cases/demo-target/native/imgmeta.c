/* Image metadata reader used by the thumbnail service. */
#include <stddef.h>
#include <string.h>

#define TITLE_MAX 64

/* Copy the comment field into a caller-supplied buffer. */
int read_comment(const unsigned char *buf, size_t len, char *out, size_t out_size)
{
    size_t n;

    if (out == NULL || out_size == 0) {
        return -1;
    }
    n = len < out_size - 1 ? len : out_size - 1;
    memcpy(out, buf, n);
    out[n] = '\0';
    return (int)n;
}

/* Copy the title field; the first byte of the record is its length. */
int read_title(const unsigned char *buf, size_t len, char *out)
{
    unsigned char title_len;

    if (len == 0) {
        return -1;
    }
    title_len = buf[0];
    memcpy(out, buf + 1, title_len);
    out[title_len] = '\0';
    return (int)title_len;
}

int load_title(const unsigned char *record, size_t len)
{
    char title[TITLE_MAX];

    return read_title(record, len, title);
}
