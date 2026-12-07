/* Logging and status helpers for the gateway daemon. */
#include <stdio.h>
#include <string.h>
#include <syslog.h>

#define STATUS_MAX 128

/* Log a message that arrived from a sensor node. */
void log_node_message(int node_id, const char *message)
{
    char line[256];

    snprintf(line, sizeof(line), "node %d: %s", node_id, message);
    syslog(LOG_INFO, line);
}

/* Log a lifecycle event for a sensor node. */
void log_node_event(int node_id, const char *event)
{
    syslog(LOG_INFO, "node %d: %s", node_id, event);
}

/* Build the status line shown on the device display. */
void format_status(char *out, const char *hostname, const char *firmware)
{
    char status[STATUS_MAX];

    sprintf(status, "%s running firmware %s", hostname, firmware);
    strcpy(out, status);
}

/* Build the status line returned by the HTTP health endpoint. */
void format_health(char *out, size_t out_size, const char *hostname, const char *firmware)
{
    snprintf(out, out_size, "%s running firmware %s", hostname, firmware);
}
