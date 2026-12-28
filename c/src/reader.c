#include "reader.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

enum { MAX_RUN = 64 };

typedef struct {
    int64_t row;
    size_t position;
} request;

static int by_row(const void *a, const void *b) {
    const request *x = a, *y = b;
    return (x->row > y->row) - (x->row < y->row);
}

static int read_run(io_job *job, int64_t row, struct iovec *iov, int count) {
    off_t off = (off_t)(job->base + row * job->row_bytes);
    while (count) {
        ssize_t n = count == 1 ? pread(job->fd, iov->iov_base, iov->iov_len, off)
                               : preadv(job->fd, iov, count, off);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) return errno;
        if (!n) return EIO;
        job->pread_calls++;
        job->bytes_read += n;
        off += n;
        while (count && (size_t)n >= iov->iov_len) {
            n -= (ssize_t)iov->iov_len;
            iov++;
            count--;
        }
        if (n) {
            iov->iov_base = (uint8_t *)iov->iov_base + n;
            iov->iov_len -= (size_t)n;
        }
    }
    return 0;
}

int io_read_rows(io_job *job) {
    job->pread_calls = job->bytes_read = 0;
    size_t n = job->nrows, width = job->row_bytes;
    if (!n || !width) return 0;
    if (n == 1) {
        struct iovec one = {job->out, width};
        return read_run(job, job->rows[0], &one, 1);
    }

    request local[MAX_RUN];
    request *order = n <= MAX_RUN ? local : malloc(n * sizeof(*order));
    if (!order) return ENOMEM;
    int sorted = 1;
    for (size_t i = 0; i < n; i++) {
        order[i] = (request){job->rows[i], i};
        if (i && job->rows[i] < job->rows[i - 1]) sorted = 0;
    }
    if (!sorted) qsort(order, n, sizeof(*order), by_row);

    int status = 0;
    for (size_t at = 0; at < n && !status;) {
        struct iovec iov[MAX_RUN];
        int count = 0;
        size_t first = at;
        while (at < n && count < MAX_RUN && order[at].row == order[first].row + count) {
            iov[count++] = (struct iovec){job->out + order[at].position * width, width};
            do at++; while (at < n && order[at].row == order[at - 1].row);
        }
        status = read_run(job, order[first].row, iov, count);
        for (size_t i = first + 1; !status && i < at; i++) {
            if (order[i].row == order[i - 1].row)
                memcpy(job->out + order[i].position * width,
                       job->out + order[i - 1].position * width, width);
        }
    }
    if (order != local) free(order);
    return status;
}

static void *worker_main(void *arg) {
    io_pool *p = arg;
    for (;;) {
        pthread_mutex_lock(&p->lock);
        while (p->head == p->tail && !p->stop) {
            pthread_cond_wait(&p->cv_jobs, &p->lock);
        }
        if (p->stop && p->head == p->tail) {
            pthread_mutex_unlock(&p->lock);
            return NULL;
        }
        io_job *job = p->queue[p->head];
        p->head = (p->head + 1) % p->cap;
        pthread_mutex_unlock(&p->lock);

        job->status = io_read_rows(job);

        pthread_mutex_lock(&job->lock);
        job->done = 1;
        pthread_cond_broadcast(&job->cv);
        pthread_mutex_unlock(&job->lock);
    }
}

int io_pool_init(io_pool *p, int nthreads) {
    memset(p, 0, sizeof(*p));
    if (nthreads < 1) nthreads = 1;
    p->cap = 256;
    p->queue = calloc(p->cap, sizeof(io_job *));
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->cv_jobs, NULL);
    p->threads = calloc(nthreads, sizeof(pthread_t));
    if (!p->queue || !p->threads) {
        io_pool_destroy(p);
        return ENOMEM;
    }
    while (p->nthreads < nthreads) {
        int rc = pthread_create(&p->threads[p->nthreads], NULL, worker_main, p);
        if (rc) {
            io_pool_destroy(p);
            return rc;
        }
        p->nthreads++;
    }
    return 0;
}

void io_pool_submit(io_pool *p, io_job *job) {
    job->done = 0;
    job->status = 0;
    pthread_mutex_init(&job->lock, NULL);
    pthread_cond_init(&job->cv, NULL);
    pthread_mutex_lock(&p->lock);
    if ((p->tail + 1) % p->cap == p->head) {
        // grow ring
        int ncap = p->cap * 2;
        io_job **nq = calloc(ncap, sizeof(io_job *));
        int n = 0;
        for (int i = p->head; i != p->tail; i = (i + 1) % p->cap) nq[n++] = p->queue[i];
        p->head = 0;
        p->tail = n;
        p->cap = ncap;
        free(p->queue);
        p->queue = nq;
    }
    p->queue[p->tail] = job;
    p->tail = (p->tail + 1) % p->cap;
    pthread_cond_signal(&p->cv_jobs);
    pthread_mutex_unlock(&p->lock);
}

int io_job_wait(io_job *job) {
    pthread_mutex_lock(&job->lock);
    while (!job->done) pthread_cond_wait(&job->cv, &job->lock);
    pthread_mutex_unlock(&job->lock);
    pthread_cond_destroy(&job->cv);
    pthread_mutex_destroy(&job->lock);
    return job->status;
}

int io_job_done(io_job *job) {
    pthread_mutex_lock(&job->lock);
    int done = job->done;
    pthread_mutex_unlock(&job->lock);
    return done;
}

void io_pool_destroy(io_pool *p) {
    pthread_mutex_lock(&p->lock);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_jobs);
    pthread_mutex_unlock(&p->lock);
    for (int i = 0; i < p->nthreads; i++) pthread_join(p->threads[i], NULL);
    free(p->threads);
    free(p->queue);
    pthread_mutex_destroy(&p->lock);
    pthread_cond_destroy(&p->cv_jobs);
    p->nthreads = 0;
}
