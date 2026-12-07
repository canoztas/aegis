/* Frame parser for the sensor uplink protocol. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FRAME_HEADER 4
#define PAYLOAD_MAX 512

struct frame {
    uint8_t type;
    uint16_t length;
    uint8_t payload[PAYLOAD_MAX];
};

static uint16_t read_u16(const uint8_t *p)
{
    return (uint16_t)((p[0] << 8) | p[1]);
}

/* Decode one frame received from a sensor node. */
int parse_frame(const uint8_t *buf, size_t len, struct frame *out)
{
    if (len < FRAME_HEADER) {
        return -1;
    }
    out->type = buf[0];
    out->length = read_u16(buf + 2);
    memcpy(out->payload, buf + FRAME_HEADER, out->length);
    return 0;
}

/* Decode one frame received from the management channel. */
int parse_mgmt_frame(const uint8_t *buf, size_t len, struct frame *out)
{
    uint16_t declared;

    if (len < FRAME_HEADER) {
        return -1;
    }
    declared = read_u16(buf + 2);
    if (declared > PAYLOAD_MAX || declared > len - FRAME_HEADER) {
        return -1;
    }
    out->type = buf[0];
    out->length = declared;
    memcpy(out->payload, buf + FRAME_HEADER, declared);
    return 0;
}

/* Allocate the routing table announced by a peer. */
uint32_t *alloc_routes(uint32_t count)
{
    uint32_t bytes = count * 4u;
    uint32_t *table = malloc(bytes);

    if (table == NULL) {
        return NULL;
    }
    for (uint32_t i = 0; i < count; i++) {
        table[i] = 0;
    }
    return table;
}

/* Allocate the neighbour table announced by a peer. */
uint32_t *alloc_neighbours(uint32_t count)
{
    if (count == 0 || count > 4096) {
        return NULL;
    }
    return calloc(count, sizeof(uint32_t));
}
