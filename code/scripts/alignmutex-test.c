/* Build-time compatibility check. No game, network or credentials are used. */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t *shared_mutex;
static int counter;

static void *increment(void *unused) {
    (void)unused;
    for (int i = 0; i < 10000; ++i) {
        assert(pthread_mutex_lock(shared_mutex) == 0);
        ++counter;
        assert(pthread_mutex_unlock(shared_mutex) == 0);
    }
    return NULL;
}

int main(void) {
    /* Address +14 makes the first 4-byte word cross a 16-byte boundary. */
    const size_t count = 100000;
    const size_t stride = 128;
    void *storage = NULL;
    assert(sizeof(pthread_mutex_t) + 14 <= stride);
    assert(posix_memalign(&storage, 64, count * stride) == 0);
    memset(storage, 0, count * stride);
    pthread_mutexattr_t attributes;
    assert(pthread_mutexattr_init(&attributes) == 0);
    assert(pthread_mutexattr_settype(&attributes, PTHREAD_MUTEX_RECURSIVE) == 0);
    for (size_t i = 0; i < count; ++i) {
        pthread_mutex_t *mutex = (pthread_mutex_t *)((char *)storage + i * stride + 14);
        assert(pthread_mutex_init(mutex, &attributes) == 0);
        assert(pthread_mutex_lock(mutex) == 0);
        assert(pthread_mutex_trylock(mutex) == 0);
        assert(pthread_mutex_unlock(mutex) == 0);
        assert(pthread_mutex_unlock(mutex) == 0);
        assert(pthread_mutex_destroy(mutex) == 0);
    }
    assert(pthread_mutexattr_destroy(&attributes) == 0);
    shared_mutex = (pthread_mutex_t *)((char *)storage + 14);
    assert(pthread_mutex_init(shared_mutex, NULL) == 0);
    pthread_t first, second;
    assert(pthread_create(&first, NULL, increment, NULL) == 0);
    assert(pthread_create(&second, NULL, increment, NULL) == 0);
    assert(pthread_join(first, NULL) == 0);
    assert(pthread_join(second, NULL) == 0);
    assert(counter == 20000);
    assert(pthread_mutex_destroy(shared_mutex) == 0);
    free(storage);
    puts("alignmutex: 100000 misaligned mutex lifetimes and threaded counter passed");
    return 0;
}
