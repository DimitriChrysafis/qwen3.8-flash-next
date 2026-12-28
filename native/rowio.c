#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint64_t row;
    Py_ssize_t output_index;
} row_request;

static int compare_rows(const void *left, const void *right) {
    const row_request *a = (const row_request *)left;
    const row_request *b = (const row_request *)right;
    if (a->row < b->row) {
        return -1;
    }
    if (a->row > b->row) {
        return 1;
    }
    if (a->output_index < b->output_index) {
        return -1;
    }
    if (a->output_index > b->output_index) {
        return 1;
    }
    return 0;
}

static int checked_offset(uint64_t base, uint64_t row, uint64_t row_bytes,
                          uint64_t *result) {
    if (row != 0 && row_bytes > UINT64_MAX / row) {
        return 0;
    }
    uint64_t relative = row * row_bytes;
    if (base > UINT64_MAX - relative) {
        return 0;
    }
    *result = base + relative;
    return *result <= (uint64_t)LLONG_MAX;
}

static int read_fully(int fd, char *buffer, size_t length, uint64_t offset,
                      unsigned long long *call_count, int *saved_errno) {
    if (length != 0 && offset > (uint64_t)LLONG_MAX - (length - 1)) {
        *saved_errno = EOVERFLOW;
        return 0;
    }
    size_t complete = 0;
    while (complete < length) {
        ssize_t count = pread(fd, buffer + complete, length - complete,
                              (off_t)(offset + complete));
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            *saved_errno = errno;
            return 0;
        }
        ++*call_count;
        if (count == 0) {
            *saved_errno = EIO;
            return 0;
        }
        complete += (size_t)count;
    }
    return 1;
}

static PyObject *read_rows(PyObject *Py_UNUSED(module), PyObject *args) {
    int fd;
    unsigned long long base_offset;
    Py_ssize_t row_bytes;
    PyObject *rows_object;
    unsigned long long total_rows;

    if (!PyArg_ParseTuple(args, "iKnOK", &fd, &base_offset, &row_bytes,
                          &rows_object, &total_rows)) {
        return NULL;
    }
    if (row_bytes < 0) {
        PyErr_SetString(PyExc_ValueError, "row_bytes must be nonnegative");
        return NULL;
    }
    if (total_rows > (unsigned long long)PY_SSIZE_T_MAX) {
        PyErr_SetString(PyExc_OverflowError, "row count is too large");
        return NULL;
    }

    PyObject *rows = PySequence_Fast(rows_object, "rows must be iterable");
    if (rows == NULL) {
        return NULL;
    }
    Py_ssize_t count = PySequence_Fast_GET_SIZE(rows);
    if (count == 0) {
        Py_DECREF(rows);
        return Py_BuildValue("(yKK)", "", (unsigned long long)0,
                             (unsigned long long)0);
    }

    if (row_bytes > PY_SSIZE_T_MAX / count) {
        Py_DECREF(rows);
        PyErr_SetString(PyExc_OverflowError, "requested row data is too large");
        return NULL;
    }
    Py_ssize_t output_size = count * row_bytes;
    row_request *requests = PyMem_Malloc((size_t)count * sizeof(*requests));
    if (requests == NULL) {
        Py_DECREF(rows);
        return PyErr_NoMemory();
    }

    int sorted = 1;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *item = PySequence_Fast_GET_ITEM(rows, i);
        int overflow = 0;
        long long value = PyLong_AsLongLongAndOverflow(item, &overflow);
        if (overflow || (value < 0 && PyErr_Occurred())) {
            PyMem_Free(requests);
            Py_DECREF(rows);
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_OverflowError, "row index is too large");
            }
            return NULL;
        }
        if (value < 0 || (unsigned long long)value >= total_rows) {
            PyMem_Free(requests);
            Py_DECREF(rows);
            PyErr_SetString(PyExc_IndexError, "row outside tensor shape");
            return NULL;
        }
        requests[i].row = (uint64_t)value;
        requests[i].output_index = i;
        if (i > 0 && requests[i - 1].row > requests[i].row) {
            sorted = 0;
        }
    }
    Py_DECREF(rows);
    if (!sorted) {
        Py_BEGIN_ALLOW_THREADS
        qsort(requests, (size_t)count, sizeof(*requests), compare_rows);
        Py_END_ALLOW_THREADS
    }

    PyObject *output = PyBytes_FromStringAndSize(NULL, output_size);
    if (output == NULL) {
        PyMem_Free(requests);
        return NULL;
    }
    char *output_buffer = PyBytes_AS_STRING(output);
    uint64_t bytes_read = 0;
    unsigned long long pread_calls = 0;
    int read_errno = 0;
    int failed = 0;
    char *block = NULL;
    size_t block_cap = 0;

    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t start = 0;
    while (start < count) {
        Py_ssize_t end = start + 1;
        while (end < count &&
               (requests[end].row == requests[end - 1].row ||
                requests[end].row == requests[end - 1].row + 1)) {
            ++end;
        }

        Py_ssize_t unique_rows = 1;
        int direct = 1;
        Py_ssize_t base_out = requests[start].output_index;
        for (Py_ssize_t i = start + 1; i < end; ++i) {
            if (requests[i].row != requests[i - 1].row) {
                ++unique_rows;
            } else {
                direct = 0;
            }
            if (requests[i].output_index != base_out + (i - start)) {
                direct = 0;
            }
        }
        size_t block_size = (size_t)unique_rows * (size_t)row_bytes;
        uint64_t offset = 0;
        if (!checked_offset(base_offset, requests[start].row,
                            (uint64_t)row_bytes, &offset)) {
            read_errno = EOVERFLOW;
            failed = 1;
            break;
        }
        if (row_bytes == 0) {
            ++pread_calls;
            start = end;
            continue;
        }
        if (direct) {
            if (!read_fully(fd, output_buffer + base_out * row_bytes,
                            block_size, offset, &pread_calls, &read_errno)) {
                failed = 1;
                break;
            }
            bytes_read += block_size;
            start = end;
            continue;
        }
        if (block_size > block_cap) {
            char *next = realloc(block, block_size);
            if (next == NULL) {
                read_errno = ENOMEM;
                failed = 1;
                break;
            }
            block = next;
            block_cap = block_size;
        }
        if (!read_fully(fd, block, block_size, offset, &pread_calls,
                        &read_errno)) {
            failed = 1;
            break;
        }
        bytes_read += block_size;
        for (Py_ssize_t i = start; i < end; ++i) {
            uint64_t row_delta = requests[i].row - requests[start].row;
            memcpy(output_buffer + requests[i].output_index * row_bytes,
                   block + row_delta * (uint64_t)row_bytes, (size_t)row_bytes);
        }
        start = end;
    }
    Py_END_ALLOW_THREADS

    free(block);
    PyMem_Free(requests);
    if (failed) {
        Py_DECREF(output);
        errno = read_errno;
        if (read_errno == ENOMEM) {
            return PyErr_NoMemory();
        }
        return PyErr_SetFromErrno(PyExc_OSError);
    }
    return Py_BuildValue("(NKK)", output, pread_calls, bytes_read);
}

#define MAX_RUN 64

typedef struct {
    int fd;
    int buffer;
    uint64_t file_base;
    uint64_t row_bytes;
    uint64_t rows;
    uint64_t dest_base;
    uint64_t dest_stride;
} segment;

typedef struct {
    segment *items;
    Py_ssize_t count;
} group;

typedef struct ticket_state {
    Py_ssize_t remaining;
    int refs;
    int error;
} ticket_state;

typedef struct job {
    struct job *next;
    ticket_state *ticket;
    int fd;
    int iov_count;
    uint64_t offset;
    size_t length;
    struct iovec iov[];
} job;

typedef struct {
    job *head;
    job *tail;
} job_queue;

typedef struct {
    PyObject_HEAD
    pthread_mutex_t lock;
    pthread_cond_t work;
    pthread_cond_t finished;
    pthread_t *threads;
    int thread_count;
    int stopping;
    int ready;
    job_queue demand;
    job_queue speculative;
    Py_buffer *buffers;
    Py_ssize_t buffer_count;
    group *groups;
    Py_ssize_t group_count;
    unsigned long long pread_calls;
    unsigned long long bytes_read;
    double read_seconds;
} pool_object;

typedef struct {
    PyObject_HEAD
    pool_object *pool;
    ticket_state *state;
} ticket_object;

static PyTypeObject ticket_type;

static double now_seconds(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static void queue_push(job_queue *queue, job *item) {
    item->next = NULL;
    if (queue->tail == NULL) {
        queue->head = item;
    } else {
        queue->tail->next = item;
    }
    queue->tail = item;
}

static job *queue_pop(job_queue *queue) {
    job *item = queue->head;
    if (item != NULL) {
        queue->head = item->next;
        if (queue->head == NULL) {
            queue->tail = NULL;
        }
    }
    return item;
}

static void ticket_release(ticket_state *state) {
    if (--state->refs == 0) {
        free(state);
    }
}

static int run_job(job *item, unsigned long long *calls) {
    struct iovec *iov = item->iov;
    int count = item->iov_count;
    uint64_t offset = item->offset;
    size_t left = item->length;
    while (left > 0) {
        ssize_t got = count == 1
                          ? pread(item->fd, iov->iov_base, iov->iov_len, (off_t)offset)
                          : preadv(item->fd, iov, count, (off_t)offset);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            return errno;
        }
        ++*calls;
        if (got == 0) {
            return EIO;
        }
        left -= (size_t)got;
        offset += (uint64_t)got;
        while (got > 0 && (size_t)got >= iov->iov_len) {
            got -= (ssize_t)iov->iov_len;
            ++iov;
            --count;
        }
        if (got > 0) {
            iov->iov_base = (char *)iov->iov_base + got;
            iov->iov_len -= (size_t)got;
        }
    }
    return 0;
}

static void *pool_worker(void *argument) {
    pool_object *pool = argument;
    pthread_mutex_lock(&pool->lock);
    for (;;) {
        job *item = NULL;
        while (!pool->stopping && (item = queue_pop(&pool->demand)) == NULL &&
               (item = queue_pop(&pool->speculative)) == NULL) {
            pthread_cond_wait(&pool->work, &pool->lock);
        }
        if (item == NULL) {
            break;
        }
        pthread_mutex_unlock(&pool->lock);
        unsigned long long calls = 0;
        size_t length = item->length;
        double started = now_seconds();
        int error = run_job(item, &calls);
        double elapsed = now_seconds() - started;
        pthread_mutex_lock(&pool->lock);
        ticket_state *state = item->ticket;
        free(item);
        pool->pread_calls += calls;
        pool->read_seconds += elapsed;
        if (error) {
            state->error = error;
        } else {
            pool->bytes_read += length;
        }
        if (--state->remaining == 0) {
            pthread_cond_broadcast(&pool->finished);
        }
        ticket_release(state);
    }
    pthread_mutex_unlock(&pool->lock);
    return NULL;
}

static void drop_queue(job_queue *queue) {
    job *item;
    while ((item = queue_pop(queue)) != NULL) {
        item->ticket->error = ECANCELED;
        --item->ticket->remaining;
        ticket_release(item->ticket);
        free(item);
    }
}

static void pool_shutdown(pool_object *pool) {
    if (!pool->ready || pool->stopping) {
        return;
    }
    pthread_mutex_lock(&pool->lock);
    pool->stopping = 1;
    Py_BEGIN_ALLOW_THREADS
    drop_queue(&pool->demand);
    drop_queue(&pool->speculative);
    pthread_cond_broadcast(&pool->work);
    pthread_cond_broadcast(&pool->finished);
    pthread_mutex_unlock(&pool->lock);
    for (int i = 0; i < pool->thread_count; ++i) {
        pthread_join(pool->threads[i], NULL);
    }
    Py_END_ALLOW_THREADS
    pool->thread_count = 0;
    for (Py_ssize_t i = 0; i < pool->buffer_count; ++i) {
        PyBuffer_Release(&pool->buffers[i]);
    }
    pool->buffer_count = 0;
}

static int parse_groups(pool_object *pool, PyObject *groups_object) {
    PyObject *groups = PySequence_Fast(groups_object, "groups must be a sequence");
    if (groups == NULL) {
        return 0;
    }
    Py_ssize_t count = PySequence_Fast_GET_SIZE(groups);
    pool->groups = PyMem_Calloc((size_t)count + 1, sizeof(*pool->groups));
    if (pool->groups == NULL) {
        Py_DECREF(groups);
        PyErr_NoMemory();
        return 0;
    }
    pool->group_count = count;
    for (Py_ssize_t g = 0; g < count; ++g) {
        PyObject *rows =
            PySequence_Fast(PySequence_Fast_GET_ITEM(groups, g), "group must be a sequence");
        if (rows == NULL) {
            Py_DECREF(groups);
            return 0;
        }
        Py_ssize_t size = PySequence_Fast_GET_SIZE(rows);
        segment *items = PyMem_Calloc((size_t)size + 1, sizeof(*items));
        pool->groups[g].items = items;
        pool->groups[g].count = size;
        int ok = items != NULL;
        if (!ok) {
            PyErr_NoMemory();
        }
        for (Py_ssize_t i = 0; ok && i < size; ++i) {
            unsigned long long base, row_bytes, total, dest, stride;
            ok = PyArg_ParseTuple(PySequence_Fast_GET_ITEM(rows, i), "iKKKiKK",
                                  &items[i].fd, &base, &row_bytes, &total,
                                  &items[i].buffer, &dest, &stride);
            if (!ok) {
                break;
            }
            if (items[i].buffer < 0 || items[i].buffer >= pool->buffer_count ||
                row_bytes == 0 || stride < row_bytes || total == 0 ||
                row_bytes > (uint64_t)LLONG_MAX / total ||
                base > (uint64_t)LLONG_MAX - row_bytes * total) {
                PyErr_SetString(PyExc_ValueError, "invalid segment layout");
                ok = 0;
                break;
            }
            items[i].file_base = base;
            items[i].row_bytes = row_bytes;
            items[i].rows = total;
            items[i].dest_base = dest;
            items[i].dest_stride = stride;
        }
        Py_DECREF(rows);
        if (!ok) {
            Py_DECREF(groups);
            return 0;
        }
    }
    Py_DECREF(groups);
    return 1;
}

static PyObject *pool_new(PyTypeObject *type, PyObject *args, PyObject *Py_UNUSED(kwargs)) {
    int workers;
    PyObject *buffers_object;
    PyObject *groups_object;
    if (!PyArg_ParseTuple(args, "iOO", &workers, &buffers_object, &groups_object)) {
        return NULL;
    }
    if (workers < 1 || workers > 256) {
        PyErr_SetString(PyExc_ValueError, "workers must be between 1 and 256");
        return NULL;
    }
    pool_object *pool = (pool_object *)type->tp_alloc(type, 0);
    if (pool == NULL) {
        return NULL;
    }
    pthread_mutex_init(&pool->lock, NULL);
    pthread_cond_init(&pool->work, NULL);
    pthread_cond_init(&pool->finished, NULL);
    pool->ready = 1;
    PyObject *buffers = PySequence_Fast(buffers_object, "buffers must be a sequence");
    if (buffers == NULL) {
        Py_DECREF(pool);
        return NULL;
    }
    Py_ssize_t count = PySequence_Fast_GET_SIZE(buffers);
    pool->buffers = PyMem_Calloc((size_t)count + 1, sizeof(*pool->buffers));
    pool->threads = PyMem_Calloc((size_t)workers, sizeof(*pool->threads));
    if (pool->buffers == NULL || pool->threads == NULL) {
        Py_DECREF(buffers);
        Py_DECREF(pool);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (PyObject_GetBuffer(PySequence_Fast_GET_ITEM(buffers, i), &pool->buffers[i],
                               PyBUF_WRITABLE) < 0) {
            Py_DECREF(buffers);
            Py_DECREF(pool);
            return NULL;
        }
        ++pool->buffer_count;
    }
    Py_DECREF(buffers);
    if (!parse_groups(pool, groups_object)) {
        Py_DECREF(pool);
        return NULL;
    }
    for (int i = 0; i < workers; ++i) {
        int error = pthread_create(&pool->threads[i], NULL, pool_worker, pool);
        if (error) {
            Py_DECREF(pool);
            errno = error;
            return PyErr_SetFromErrno(PyExc_OSError);
        }
        ++pool->thread_count;
    }
    return (PyObject *)pool;
}

static void pool_dealloc(pool_object *pool) {
    pool_shutdown(pool);
    if (pool->ready) {
        pthread_mutex_destroy(&pool->lock);
        pthread_cond_destroy(&pool->work);
        pthread_cond_destroy(&pool->finished);
    }
    if (pool->groups != NULL) {
        for (Py_ssize_t i = 0; i < pool->group_count; ++i) {
            PyMem_Free(pool->groups[i].items);
        }
    }
    PyMem_Free(pool->groups);
    PyMem_Free(pool->buffers);
    PyMem_Free(pool->threads);
    Py_TYPE(pool)->tp_free((PyObject *)pool);
}

typedef struct {
    uint64_t row;
    uint64_t slot;
} placement;

static int compare_placements(const void *left, const void *right) {
    const placement *a = left;
    const placement *b = right;
    return (a->row > b->row) - (a->row < b->row);
}

static placement *parse_placements(PyObject *rows_object, PyObject *slots_object,
                                   Py_ssize_t *count, placement *local, uint64_t *max_slot) {
    PyObject *rows = PySequence_Fast(rows_object, "rows must be a sequence");
    PyObject *slots = rows ? PySequence_Fast(slots_object, "slots must be a sequence") : NULL;
    placement *items = NULL;
    if (slots != NULL) {
        *count = PySequence_Fast_GET_SIZE(rows);
        if (*count == 0 || *count != PySequence_Fast_GET_SIZE(slots)) {
            PyErr_SetString(PyExc_ValueError, "rows and slots must be nonempty and match");
        } else if (*count <= MAX_RUN) {
            items = local;
        } else if ((items = PyMem_Malloc((size_t)*count * sizeof(*items))) == NULL) {
            PyErr_NoMemory();
        }
    }
    int sorted = 1;
    for (Py_ssize_t i = 0; items != NULL && i < *count; ++i) {
        items[i].row = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(rows, i));
        items[i].slot = PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(slots, i));
        if (PyErr_Occurred()) {
            if (items != local) {
                PyMem_Free(items);
            }
            items = NULL;
            break;
        }
        if (items[i].slot > *max_slot) {
            *max_slot = items[i].slot;
        }
        if (i && items[i].row < items[i - 1].row) {
            sorted = 0;
        }
    }
    Py_XDECREF(rows);
    Py_XDECREF(slots);
    if (items != NULL && !sorted) {
        qsort(items, (size_t)*count, sizeof(*items), compare_placements);
    }
    return items;
}

static PyObject *pool_submit(pool_object *pool, group *layout, int speculative,
                             const placement *items, Py_ssize_t count, uint64_t max_slot) {
    if (pool->stopping) {
        PyErr_SetString(PyExc_RuntimeError, "pool is closed");
        return NULL;
    }
    for (Py_ssize_t s = 0; s < layout->count; ++s) {
        segment *part = &layout->items[s];
        uint64_t size = (uint64_t)pool->buffers[part->buffer].len;
        if (items[count - 1].row >= part->rows || size < part->row_bytes ||
            part->dest_base > size - part->row_bytes ||
            max_slot > (size - part->row_bytes - part->dest_base) / part->dest_stride) {
            PyErr_SetString(PyExc_IndexError, "row or slot out of range");
            return NULL;
        }
    }
    ticket_state *state = calloc(1, sizeof(*state));
    ticket_object *ticket = state ? PyObject_New(ticket_object, &ticket_type) : NULL;
    if (ticket == NULL) {
        free(state);
        return PyErr_Occurred() ? NULL : PyErr_NoMemory();
    }
    state->refs = 1;
    ticket->state = state;
    Py_INCREF(pool);
    ticket->pool = pool;

    job_queue pending = {NULL, NULL};
    int failed = 0;
    for (Py_ssize_t s = 0; !failed && s < layout->count; ++s) {
        segment *part = &layout->items[s];
        char *base = (char *)pool->buffers[part->buffer].buf + part->dest_base;
        Py_ssize_t start = 0;
        while (start < count) {
            Py_ssize_t end = start + 1;
            while (end < count && end - start < MAX_RUN &&
                   items[end].row == items[end - 1].row + 1) {
                ++end;
            }
            int run = (int)(end - start);
            job *item = malloc(sizeof(*item) + (size_t)run * sizeof(struct iovec));
            if (item == NULL) {
                failed = 1;
                break;
            }
            item->ticket = state;
            item->fd = part->fd;
            item->iov_count = run;
            item->offset = part->file_base + items[start].row * part->row_bytes;
            item->length = (size_t)run * (size_t)part->row_bytes;
            for (int i = 0; i < run; ++i) {
                item->iov[i].iov_base = base + items[start + i].slot * part->dest_stride;
                item->iov[i].iov_len = (size_t)part->row_bytes;
            }
            queue_push(&pending, item);
            ++state->remaining;
            ++state->refs;
            start = end;
        }
    }
    if (failed) {
        drop_queue(&pending);
        Py_DECREF(ticket);
        return PyErr_NoMemory();
    }
    if (pending.head != NULL) {
        job_queue *queue = speculative ? &pool->speculative : &pool->demand;
        pthread_mutex_lock(&pool->lock);
        if (queue->tail == NULL) {
            queue->head = pending.head;
        } else {
            queue->tail->next = pending.head;
        }
        queue->tail = pending.tail;
        pthread_cond_broadcast(&pool->work);
        pthread_mutex_unlock(&pool->lock);
    }
    return (PyObject *)ticket;
}

static PyObject *pool_load(pool_object *pool, PyObject *args) {
    Py_ssize_t index;
    PyObject *rows_object;
    PyObject *slots_object;
    int speculative = 0;
    if (!PyArg_ParseTuple(args, "nOO|p", &index, &rows_object, &slots_object, &speculative)) {
        return NULL;
    }
    if (index < 0 || index >= pool->group_count) {
        PyErr_SetString(PyExc_IndexError, "group out of range");
        return NULL;
    }
    placement local[MAX_RUN];
    Py_ssize_t count = 0;
    uint64_t max_slot = 0;
    placement *items = parse_placements(rows_object, slots_object, &count, local, &max_slot);
    if (items == NULL) {
        return NULL;
    }
    PyObject *result = pool_submit(pool, &pool->groups[index], speculative, items, count, max_slot);
    if (items != local) {
        PyMem_Free(items);
    }
    return result;
}

static PyObject *pool_stats(pool_object *pool, PyObject *Py_UNUSED(ignored)) {
    pthread_mutex_lock(&pool->lock);
    unsigned long long calls = pool->pread_calls;
    unsigned long long bytes = pool->bytes_read;
    double seconds = pool->read_seconds;
    pthread_mutex_unlock(&pool->lock);
    return Py_BuildValue("(KKd)", calls, bytes, seconds);
}

static PyObject *pool_close(pool_object *pool, PyObject *Py_UNUSED(ignored)) {
    pool_shutdown(pool);
    Py_RETURN_NONE;
}

static PyMethodDef pool_methods[] = {
    {"load", (PyCFunction)pool_load, METH_VARARGS,
     "Read rows of a group into slots and return a ticket."},
    {"stats", (PyCFunction)pool_stats, METH_NOARGS,
     "Return completed pread calls, bytes and summed read seconds."},
    {"close", (PyCFunction)pool_close, METH_NOARGS, "Cancel queued reads and stop workers."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject pool_type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_rowio.Pool",
    .tp_basicsize = sizeof(pool_object),
    .tp_dealloc = (destructor)pool_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Worker threads that read safetensor rows into preallocated buffers.",
    .tp_methods = pool_methods,
    .tp_new = pool_new,
};

static void ticket_dealloc(ticket_object *ticket) {
    pthread_mutex_lock(&ticket->pool->lock);
    ticket_release(ticket->state);
    pthread_mutex_unlock(&ticket->pool->lock);
    Py_DECREF(ticket->pool);
    PyObject_Free(ticket);
}

static PyObject *ticket_done(ticket_object *ticket, PyObject *Py_UNUSED(ignored)) {
    pthread_mutex_lock(&ticket->pool->lock);
    int done = ticket->state->remaining == 0;
    pthread_mutex_unlock(&ticket->pool->lock);
    return PyBool_FromLong(done);
}

static void promote(pool_object *pool, ticket_state *state) {
    job_queue kept = {NULL, NULL};
    job *item;
    while ((item = queue_pop(&pool->speculative)) != NULL) {
        queue_push(item->ticket == state ? &pool->demand : &kept, item);
    }
    pool->speculative = kept;
}

static PyObject *ticket_result(ticket_object *ticket, PyObject *Py_UNUSED(ignored)) {
    pool_object *pool = ticket->pool;
    pthread_mutex_lock(&pool->lock);
    if (ticket->state->remaining > 0) {
        Py_BEGIN_ALLOW_THREADS
        if (pool->speculative.head != NULL) {
            promote(pool, ticket->state);
        }
        while (ticket->state->remaining > 0) {
            pthread_cond_wait(&pool->finished, &pool->lock);
        }
        pthread_mutex_unlock(&pool->lock);
        Py_END_ALLOW_THREADS
    } else {
        pthread_mutex_unlock(&pool->lock);
    }
    int error = ticket->state->error;
    if (error) {
        errno = error;
        return PyErr_SetFromErrno(PyExc_OSError);
    }
    Py_RETURN_NONE;
}

static PyObject *ticket_cancel(ticket_object *ticket, PyObject *Py_UNUSED(ignored)) {
    pool_object *pool = ticket->pool;
    int dropped = 0;
    pthread_mutex_lock(&pool->lock);
    job_queue *queues[] = {&pool->demand, &pool->speculative};
    for (int i = 0; ticket->state->remaining > 0 && i < 2; ++i) {
        job_queue kept = {NULL, NULL};
        job_queue canceled = {NULL, NULL};
        job *item;
        while ((item = queue_pop(queues[i])) != NULL) {
            queue_push(item->ticket == ticket->state ? &canceled : &kept, item);
        }
        *queues[i] = kept;
        dropped |= canceled.head != NULL;
        drop_queue(&canceled);
    }
    if (dropped) {
        pthread_cond_broadcast(&pool->finished);
    }
    pthread_mutex_unlock(&pool->lock);
    return PyBool_FromLong(dropped);
}

static PyMethodDef ticket_methods[] = {
    {"cancel", (PyCFunction)ticket_cancel, METH_NOARGS,
     "Drop queued reads and return whether any were dropped."},
    {"done", (PyCFunction)ticket_done, METH_NOARGS, "Return whether every read finished."},
    {"result", (PyCFunction)ticket_result, METH_NOARGS,
     "Block until every read finished and raise on failure."},
    {NULL, NULL, 0, NULL},
};

static PyTypeObject ticket_type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_rowio.Ticket",
    .tp_basicsize = sizeof(ticket_object),
    .tp_dealloc = (destructor)ticket_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Completion handle for one Pool.load call.",
    .tp_methods = ticket_methods,
};

static PyMethodDef rowio_methods[] = {
    {"read_rows", read_rows, METH_VARARGS,
     "Read rows from a file descriptor and restore request order."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef rowio_module = {
    PyModuleDef_HEAD_INIT,
    "_rowio",
    "GIL-free contiguous safetensor row reads.",
    -1,
    rowio_methods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit__rowio(void) {
    if (PyType_Ready(&pool_type) < 0 || PyType_Ready(&ticket_type) < 0) {
        return NULL;
    }
    PyObject *module = PyModule_Create(&rowio_module);
    if (module == NULL) {
        return NULL;
    }
    if (PyModule_AddObjectRef(module, "Pool", (PyObject *)&pool_type) < 0) {
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
