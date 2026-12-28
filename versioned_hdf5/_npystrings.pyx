"""Native UTF-8 access for hashing StringDType chunks (NumPy 2 only)."""

cimport numpy as np
from libc.stdint cimport uint64_t
from libc.string cimport memcpy

from versioned_hdf5.hash cimport _Hasher, htole64

cdef extern from "numpy/arrayobject.h" nogil:
    int NPY_VSTRING
    ctypedef struct npy_string_allocator:
        pass
    ctypedef struct PyArray_StringDTypeObject:
        pass
    ctypedef struct npy_packed_static_string:
        pass
    ctypedef struct npy_static_string:
        size_t size
        const char* buf
    npy_string_allocator* NpyString_acquire_allocator(const PyArray_StringDTypeObject*)
    void NpyString_release_allocator(npy_string_allocator*)
    int NpyString_load(
        npy_string_allocator*, const npy_packed_static_string*, npy_static_string*
    )


cdef enum:
    BUFFER_SIZE = 64 * 1024
    LOAD_ERROR = -1
    SIZE_CHANGED = -2
    OUT_OF_MEMORY = -3


cdef struct Cursor:
    # A single string may span multiple batches. Never keep a pointer to its
    # contents across an allocator unlock.
    size_t offset
    size_t expected_size


cdef Py_ssize_t _pack_batch(
    _Hasher hasher, np.flatiter it, npy_string_allocator* allocator, Cursor* cursor
) noexcept nogil:
    """Serialize length-prefixed strings without touching the Python runtime."""
    cdef const npy_packed_static_string* packed
    cdef npy_static_string value
    cdef uint64_t size_le
    cdef size_t pos = 0
    cdef size_t required, take

    # Leave room for the length and at least one byte of a new string.
    while pos + 8 < BUFFER_SIZE and np.PyArray_ITER_NOTDONE(it):
        packed = <const npy_packed_static_string*>np.PyArray_ITER_DATA(it)
        if NpyString_load(allocator, packed, &value):
            return LOAD_ERROR
        if cursor.offset == 0:
            required = min(BUFFER_SIZE, pos + 8 + value.size)
            if required > <size_t>hasher.capacity:
                required = max(required, 2 * <size_t>hasher.capacity)
                if not hasher._resize(min(BUFFER_SIZE, required)):
                    return OUT_OF_MEMORY
            size_le = htole64(value.size)
            memcpy(hasher.scratch + pos, &size_le, 8)
            pos += 8
        elif value.size != cursor.expected_size:
            return SIZE_CHANGED

        take = min(value.size - cursor.offset, BUFFER_SIZE - pos)
        if take:
            memcpy(hasher.scratch + pos, value.buf + cursor.offset, take)
            pos += take
        if cursor.offset + take < value.size:
            cursor.offset += take
            cursor.expected_size = value.size
            break
        cursor.offset = 0
        np.PyArray_ITER_NEXT(it)
    return pos


def update_strings(_Hasher hasher not None, np.ndarray data not None):
    """Feed one StringDType chunk to the hasher in bounded batches."""
    if np.PyArray_TYPE(data) != NPY_VSTRING:
        raise TypeError("Expected a StringDType array")

    cdef np.flatiter it = np.PyArray_IterNew(data)
    cdef PyArray_StringDTypeObject* dtype
    dtype = <PyArray_StringDTypeObject*>np.PyArray_DESCR(data)
    cdef npy_string_allocator* allocator
    cdef Cursor cursor = Cursor(0, 0)
    cdef Py_ssize_t size

    while np.PyArray_ITER_NOTDONE(it):
        # No Python calls (including exceptions or hashlib) while locked.
        allocator = NpyString_acquire_allocator(dtype)
        size = _pack_batch(hasher, it, allocator, &cursor)
        NpyString_release_allocator(allocator)

        if size == LOAD_ERROR:
            raise ValueError("Failed to load StringDType value")
        if size == SIZE_CHANGED:
            raise ValueError("String size changed during hashing")
        if size == OUT_OF_MEMORY:
            raise MemoryError()
        hasher.update(hasher.scratch, size)
