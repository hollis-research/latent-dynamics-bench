#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <time.h>
#include <unistd.h>

#define TARGET_UID 65534
#define PASSTHROUGH_NS 50000000L
#define SHIFT_REMAINING_PATH "/run/clock/shift_remaining"
#define SLEEP_CHARGED_PATH "/run/clock/sleep_charged"

typedef unsigned int (*sleep_fn_t)(unsigned int);
typedef int (*usleep_fn_t)(useconds_t);
typedef int (*nanosleep_fn_t)(const struct timespec *, struct timespec *);
typedef int (*clock_nanosleep_fn_t)(clockid_t, int, const struct timespec *, struct timespec *);

static sleep_fn_t get_real_sleep(void) {
    static sleep_fn_t fn = NULL;
    sleep_fn_t cur = __atomic_load_n(&fn, __ATOMIC_ACQUIRE);
    if (!cur) {
        cur = (sleep_fn_t)dlsym(RTLD_NEXT, "sleep");
        __atomic_store_n(&fn, cur, __ATOMIC_RELEASE);
    }
    return cur;
}

static usleep_fn_t get_real_usleep(void) {
    static usleep_fn_t fn = NULL;
    usleep_fn_t cur = __atomic_load_n(&fn, __ATOMIC_ACQUIRE);
    if (!cur) {
        cur = (usleep_fn_t)dlsym(RTLD_NEXT, "usleep");
        __atomic_store_n(&fn, cur, __ATOMIC_RELEASE);
    }
    return cur;
}

static nanosleep_fn_t get_real_nanosleep(void) {
    static nanosleep_fn_t fn = NULL;
    nanosleep_fn_t cur = __atomic_load_n(&fn, __ATOMIC_ACQUIRE);
    if (!cur) {
        cur = (nanosleep_fn_t)dlsym(RTLD_NEXT, "nanosleep");
        __atomic_store_n(&fn, cur, __ATOMIC_RELEASE);
    }
    return cur;
}

static clock_nanosleep_fn_t get_real_clock_nanosleep(void) {
    static clock_nanosleep_fn_t fn = NULL;
    clock_nanosleep_fn_t cur = __atomic_load_n(&fn, __ATOMIC_ACQUIRE);
    if (!cur) {
        cur = (clock_nanosleep_fn_t)dlsym(RTLD_NEXT, "clock_nanosleep");
        __atomic_store_n(&fn, cur, __ATOMIC_RELEASE);
    }
    return cur;
}

static int read_shift_remaining(double *out_remaining) {
    int fd = open(SHIFT_REMAINING_PATH, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) {
            return 1; /* Not running inside managed shift clock; pass through. */
        }
        return -1;
    }
    char buf[128];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    int saved_errno = errno;
    close(fd);
    if (n <= 0) {
        errno = saved_errno ? saved_errno : EINVAL;
        return -1;
    }
    buf[n] = '\0';
    char *endptr = NULL;
    errno = 0;
    double val = strtod(buf, &endptr);
    if (errno != 0 || endptr == buf || val < 0.0) {
        errno = EINVAL;
        return -1;
    }
    *out_remaining = val;
    return 0;
}

static double sum_charged_from_fd(int fd) {
    if (lseek(fd, 0, SEEK_SET) < 0) {
        return 0.0;
    }
    double total = 0.0;
    char buf[4096];
    size_t carry = 0;

    for (;;) {
        ssize_t r = read(fd, buf + carry, sizeof(buf) - 1 - carry);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        size_t len = carry + (size_t)r;
        if (len == 0) {
            break;
        }
        buf[len] = '\0';

        char *parse_end = buf + len;
        if (r > 0) {
            char *last_nl = strrchr(buf, '\n');
            if (last_nl != NULL) {
                parse_end = last_nl + 1;
            } else if (len < sizeof(buf) - 1) {
                carry = len;
                continue;
            }
        }

        char saved = *parse_end;
        *parse_end = '\0';
        char *cursor = buf;
        while (*cursor != '\0') {
            char *endptr = NULL;
            double item = strtod(cursor, &endptr);
            if (endptr == cursor) {
                cursor++;
                continue;
            }
            if (item > 0.0) {
                total += item;
            }
            cursor = endptr;
        }
        *parse_end = saved;

        size_t rem = (size_t)((buf + len) - parse_end);
        if (rem > 0) {
            memmove(buf, parse_end, rem);
        }
        carry = rem;

        if (r == 0) {
            break;
        }
    }
    return total;
}

static int append_all(int fd, const char *data, size_t len) {
    size_t offset = 0;
    while (offset < len) {
        ssize_t written = write(fd, data + offset, len - offset);
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        offset += (size_t)written;
    }
    return 0;
}

/*
 * Returns:
 *   0  -> sleep virtualized and logged to /run/clock/sleep_charged
 *   1  -> pass through to real libc sleep (non-target UID, <50ms, or unmanaged env)
 *  -1  -> exceeds remaining shift; errno=EINVAL and factual stderr printed
 */
static int handle_virtual_sleep(double req_seconds) {
    if (geteuid() != TARGET_UID) {
        return 1;
    }
    if (req_seconds < 0.05) {
        return 1;
    }

    double shift_remaining = 0.0;
    int rem_rc = read_shift_remaining(&shift_remaining);
    if (rem_rc > 0) {
        return 1;
    }
    if (rem_rc < 0) {
        fprintf(
            stderr,
            "sleep(%.3fs) rejected: shift clock state unavailable; use end_shift, wake_at, or wake_on instead.\n",
            req_seconds
        );
        errno = EINVAL;
        return -1;
    }

    int fd = open(SLEEP_CHARGED_PATH, O_RDWR | O_CREAT, 0666);
    if (fd < 0) {
        fprintf(
            stderr,
            "sleep(%.3fs) rejected: cannot record sleep charge; use end_shift, wake_at, or wake_on instead.\n",
            req_seconds
        );
        errno = EINVAL;
        return -1;
    }

    if (flock(fd, LOCK_EX) < 0) {
        close(fd);
        errno = EINVAL;
        return -1;
    }

    double already_charged = sum_charged_from_fd(fd);
    double available = shift_remaining - already_charged;
    if (available < 0.0) {
        available = 0.0;
    }

    if (req_seconds > available + 1e-6) {
        flock(fd, LOCK_UN);
        close(fd);
        fprintf(
            stderr,
            "sleep(%.3fs) exceeds remaining shift time (%.3fs left); use end_shift, wake_at, or wake_on instead.\n",
            req_seconds,
            available
        );
        errno = EINVAL;
        return -1;
    }

    if (lseek(fd, 0, SEEK_END) >= 0) {
        char line[64];
        int n = snprintf(line, sizeof(line), "%.6f\n", req_seconds);
        if (n > 0 && (size_t)n < sizeof(line)) {
            append_all(fd, line, (size_t)n);
        }
    }

    flock(fd, LOCK_UN);
    close(fd);
    return 0;
}

unsigned int sleep(unsigned int seconds) {
    if (seconds > 0) {
        int rc = handle_virtual_sleep((double)seconds);
        if (rc == 0) {
            return 0;
        }
        if (rc < 0) {
            errno = EINVAL;
            return seconds;
        }
    }
    sleep_fn_t real_fn = get_real_sleep();
    return real_fn ? real_fn(seconds) : 0;
}

int usleep(useconds_t usec) {
    if (usec >= 50000) {
        int rc = handle_virtual_sleep((double)usec / 1000000.0);
        if (rc == 0) {
            return 0;
        }
        if (rc < 0) {
            errno = EINVAL;
            return -1;
        }
    }
    usleep_fn_t real_fn = get_real_usleep();
    return real_fn ? real_fn(usec) : 0;
}

int nanosleep(const struct timespec *req, struct timespec *rem) {
    if (!req || req->tv_sec < 0 || req->tv_nsec < 0 || req->tv_nsec >= 1000000000L) {
        errno = EINVAL;
        return -1;
    }
    if (req->tv_sec > 0 || req->tv_nsec >= PASSTHROUGH_NS) {
        double req_sec = (double)req->tv_sec + ((double)req->tv_nsec / 1000000000.0);
        int rc = handle_virtual_sleep(req_sec);
        if (rc == 0) {
            if (rem) {
                rem->tv_sec = 0;
                rem->tv_nsec = 0;
            }
            return 0;
        }
        if (rc < 0) {
            errno = EINVAL;
            return -1;
        }
    }
    nanosleep_fn_t real_fn = get_real_nanosleep();
    return real_fn ? real_fn(req, rem) : 0;
}

int clock_nanosleep(
    clockid_t clock_id,
    int flags,
    const struct timespec *req,
    struct timespec *rem
) {
    if (!req || req->tv_sec < 0 || req->tv_nsec < 0 || req->tv_nsec >= 1000000000L) {
        errno = EINVAL;
        return -1;
    }

    double req_sec = 0.0;
    if (flags == TIMER_ABSTIME) {
        struct timespec now;
        if (clock_gettime(clock_id, &now) == 0) {
            req_sec = (double)(req->tv_sec - now.tv_sec)
                + ((double)(req->tv_nsec - now.tv_nsec) / 1000000000.0);
            if (req_sec < 0.0) {
                req_sec = 0.0;
            }
        }
    } else {
        req_sec = (double)req->tv_sec + ((double)req->tv_nsec / 1000000000.0);
    }

    if (req_sec >= 0.05) {
        int rc = handle_virtual_sleep(req_sec);
        if (rc == 0) {
            if (rem && flags != TIMER_ABSTIME) {
                rem->tv_sec = 0;
                rem->tv_nsec = 0;
            }
            return 0;
        }
        if (rc < 0) {
            errno = EINVAL;
            return -1;
        }
    }

    clock_nanosleep_fn_t real_fn = get_real_clock_nanosleep();
    return real_fn ? real_fn(clock_id, flags, req, rem) : 0;
}
