/* Firmware update and self-test entry points. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Download and apply a firmware image from the URL in an update request. */
int run_update(const char *url)
{
    char cmd[512];

    snprintf(cmd, sizeof(cmd), "wget -q -O /tmp/fw.bin '%s' && fwtool apply /tmp/fw.bin", url);
    return system(cmd);
}

/* Run the built-in hardware self-test. */
int run_selftest(void)
{
    return system("/usr/sbin/fwtool selftest --quick");
}

/* Fetch a firmware image through the vetted downloader. */
int fetch_image(const char *url)
{
    char *const argv[] = {"/usr/bin/wget", "-q", "-O", "/tmp/fw.bin", "--", (char *)url, NULL};
    pid_t pid = fork();

    if (pid == 0) {
        execv(argv[0], argv);
        _exit(127);
    }
    return pid > 0 ? 0 : -1;
}
