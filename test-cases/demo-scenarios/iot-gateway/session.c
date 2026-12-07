/* Session bookkeeping for connected sensor nodes. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct session {
    int id;
    char *label;
    unsigned long bytes_in;
};

struct session *session_open(int id, const char *label)
{
    struct session *s = malloc(sizeof(*s));

    if (s == NULL) {
        return NULL;
    }
    s->id = id;
    s->label = strdup(label);
    s->bytes_in = 0;
    return s;
}

/* Tear a session down and report its final counters. */
void session_close(struct session *s)
{
    free(s->label);
    free(s);
    printf("session %d closed after %lu bytes\n", s->id, s->bytes_in);
}

/* Tear a session down when the node times out. */
void session_expire(struct session **slot)
{
    struct session *s = *slot;

    if (s == NULL) {
        return;
    }
    printf("session %d expired after %lu bytes\n", s->id, s->bytes_in);
    free(s->label);
    free(s);
    *slot = NULL;
}
