#ifndef GATOINO_UTIL_PLATFORM_H_
#define GATOINO_UTIL_PLATFORM_H_

/*
 * The handful of POSIX calls the shared code and the desktop simulator use
 * (usleep, mkdir, localtime_r, strtok_r, strcasecmp), so the simulator also
 * builds natively on Windows with MSVC. On Linux this only pulls in the usual
 * headers. Include it instead of <unistd.h> / <strings.h>.
 *
 * replace_file() is rename() with POSIX semantics everywhere: it replaces an
 * existing destination, which plain rename() refuses to do on Windows.
 *
 * platform_desktop_work_area() gives the usable desktop size (screen minus
 * taskbar) that windows must fit in, or returns false where it is unknown
 * (Linux: the window manager deals with oversized windows).
 */

#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifdef _WIN32

#include <direct.h>  // _mkdir

#include <chrono>
#include <thread>

static inline int usleep(unsigned int usec) {
    std::this_thread::sleep_for(std::chrono::microseconds(usec));
    return 0;
}

// The permission bits have no meaning on Windows and are ignored.
static inline int gatoino_mkdir(const char *path, int mode) {
    (void)mode;
    return _mkdir(path);
}
#define mkdir(path, mode) gatoino_mkdir((path), (mode))

static inline struct tm *localtime_r(const time_t *when, struct tm *out) {
    return localtime_s(out, when) == 0 ? out : NULL;
}

#define strtok_r strtok_s
#define strcasecmp _stricmp
#define strncasecmp _strnicmp

int replace_file(const char *from, const char *to);  // util/platform_win32.cpp

bool platform_desktop_work_area(int *width, int *height);  // util/platform_win32.cpp

#else

#include <strings.h>
#include <unistd.h>

static inline int replace_file(const char *from, const char *to) {
    return rename(from, to);
}

static inline bool platform_desktop_work_area(int *width, int *height) {
    (void)width;
    (void)height;
    return false;
}

#endif

#endif
