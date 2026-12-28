# This file allows cimport'ing the functions declared below from other Cython modules

from libc.stdint cimport uint64_t

cimport numpy as np

from versioned_hdf5.cytools cimport hsize_t

cdef extern from *:
    # libc defines htole64, but it is not available in MacOS. Let's implement our own.
    """
    #ifndef htole64
    #if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    static inline uint64_t htole64(uint64_t x) {return __builtin_bswap64(x);}
    #else
    static inline uint64_t htole64(uint64_t x) {return x;}
    #endif
    #endif
    """
    uint64_t htole64(uint64_t x) noexcept nogil

cdef class _Hasher:
    cdef object h  # the hashlib object of the current chunk
    cdef const void* ptr
    cdef Py_ssize_t size
    cdef unsigned char* scratch
    cdef Py_ssize_t capacity
    # str(shape) of the last chunk hashed; most chunks of a slab share it.
    cdef hsize_t[np.NPY_MAXDIMS] shape
    cdef int ndim
    cdef char[np.NPY_MAXDIMS * 22 + 2] shape_str  # ", " + 20 digits for each axis
    cdef int shape_len

    cdef int reserve(self, Py_ssize_t size) except -1
    cdef bint _resize(self, Py_ssize_t size) noexcept nogil
    cdef int update(self, const void* ptr, Py_ssize_t size) except -1
    cdef int digest(self, const hsize_t* shape, int ndim, uint64_t* out) except -1


cpdef void hash_slab(
    np.ndarray src,
    uint64_t[:, ::1] hash_table,
    hsize_t[::1] hash_rows,
    hsize_t[::1] src_start,
    hsize_t[:, ::1] count,
    chunk_size,  # tuple[int, ...]
) except *
