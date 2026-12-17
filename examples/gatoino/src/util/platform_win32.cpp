// Windows-only parts of util/platform.h. Built by CMake on Windows only.
#ifdef _WIN32

#include "util/platform.h"

#include <errno.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

int replace_file(const char *from, const char *to) {
    if (MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return 0;
    switch (GetLastError()) {
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND: errno = ENOENT; break;
        case ERROR_ACCESS_DENIED:
        case ERROR_SHARING_VIOLATION: errno = EACCES; break;
        default: errno = EIO; break;
    }
    return -1;
}

bool platform_desktop_work_area(int *width, int *height) {
    RECT area;
    if (!SystemParametersInfoA(SPI_GETWORKAREA, 0, &area, 0)) return false;
    *width = area.right - area.left;
    *height = area.bottom - area.top;
    return *width > 0 && *height > 0;
}

#endif
