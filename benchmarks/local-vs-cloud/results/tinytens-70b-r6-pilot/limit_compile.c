#define _GNU_SOURCE
#define spawn_name posix_spawnp
#include <dlfcn.h>
#include <spawn.h>
#include <pthread.h>
#include <sys/wait.h>
#include <stdio.h>

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int active = 0;
static pid_t pids[2] = {0, 0};

int posix_spawnp(pid_t *pid, const char *file, const posix_spawn_file_actions_t *actions,
                 const posix_spawnattr_t *attr, char *const argv[], char *const envp[]) {
    int (*real)(pid_t *, const char *, const posix_spawn_file_actions_t *,
                const posix_spawnattr_t *, char *const [], char *const []) = dlsym(RTLD_NEXT, "posix_spawnp");
    pthread_mutex_lock(&mu);
    while (active >= 2) pthread_cond_wait(&cv, &mu);
    pid_t child = -1;
    int rc = real(&child, file, actions, attr, argv, envp);
    if (rc == 0) {
        for (int i = 0; i < 2; i++) if (!pids[i]) { pids[i] = child; break; }
        active++;
        if (pid) *pid = child;
    }
    pthread_mutex_unlock(&mu);
    return rc;
}

pid_t waitpid(pid_t pid, int *status, int options) {
    pid_t (*real)(pid_t, int *, int) = dlsym(RTLD_NEXT, "waitpid");
    pid_t r = real(pid, status, options);
    if (r > 0) {
        pthread_mutex_lock(&mu);
        for (int i = 0; i < 2; i++) {
            if (pids[i] == r) {
                pids[i] = 0;
                active--;
                pthread_cond_broadcast(&cv);
                break;
            }
        }
        pthread_mutex_unlock(&mu);
    }
    return r;
}
