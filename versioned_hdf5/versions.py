from __future__ import annotations

import bisect
import datetime
import posixpath
from collections import defaultdict
from collections.abc import Mapping
from typing import ClassVar
from uuid import uuid4
from weakref import WeakSet

import numpy as np
from h5py import Dataset, Group

from versioned_hdf5.backend import (
    Filters,
    commit_staged_changes,
    normalize_chunks,
    write_dataset,
)
from versioned_hdf5.slicetools import create_virtual_dataset
from versioned_hdf5.staged_changes import StagedChangesArray
from versioned_hdf5.wrappers import (
    DatasetLike,
    DatasetWrapper,
    InMemoryArrayDataset,
    InMemoryDataset,
    InMemoryGroup,
    InMemorySparseDataset,
)

TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S.%f%z"
FORBIDDEN_NAMES = ["versions"]


def create_version_group(f, version_name, prev_version=None):
    """
    Create the version group for a new version.

    prev_version should be a pre-existing version name, None, or ''
    If it is None, it defaults to the current version. If it is '', it creates
    a version with no parent version.
    """
    versions = f["_version_data/versions"]

    if prev_version == "":
        prev_version = "__first_version__"
    elif prev_version is None:
        prev_version = versions.attrs["current_version"]

    if version_name is None:
        version_name = str(uuid4())

    if version_name in versions:
        raise ValueError(f"There is already a version with the name {version_name}")
    if prev_version not in versions:
        raise ValueError(f"Previous version {prev_version!r} not found")

    group = InMemoryGroup(versions.create_group(version_name).id, f)
    group.attrs["prev_version"] = prev_version
    group.attrs["committed"] = False

    # Placeholder timestamp, just so the attr is there in case something calls
    # get_version_by_timestamp before the version is committed.
    ts = datetime.datetime.now(datetime.timezone.utc)
    group.attrs["timestamp"] = ts.strftime(TIMESTAMP_FMT)
    TimestampIndex.invalidate(versions)

    # Copy everything over from the previous version
    prev_group = versions[prev_version]

    def _get(name, item):
        if isinstance(item, (Group, InMemoryGroup)):
            group.create_group(name)
        elif isinstance(item, Dataset):
            group[name] = item
        else:
            raise NotImplementedError(f"{type(item)}")
        for k, v in item.attrs.items():
            group[name].attrs[k] = v

    prev_group.visititems(_get)
    return group


def commit_version(
    version_group: InMemoryGroup,
    datasets: dict[str, InMemoryDataset | DatasetLike],
    *,
    make_current: bool = True,
    chunks: Mapping[str, tuple[int, ...] | bool | None] | None = None,
    filters: Mapping[str, Filters] | None = None,
    timestamp: datetime.datetime | np.datetime64 | None = None,
):
    """
    Create a new version.

    datasets should be a dictionary mapping {path: dataset}, where `dataset`
    is a *Dataset object.

    If make_current is True, the new version will be set as the current version.

    If the first component of a dataset path is found in FORBIDDEN_NAMES, raise
    ValueError.

    Returns the group for the new version.
    """
    if "committed" not in version_group.attrs:
        raise ValueError(
            "version_group must be a group created by create_version_group()"
        )
    if version_group.attrs["committed"]:
        raise ValueError("This version group has already been committed")
    version_name = version_group.name.rsplit("/", 1)[1]
    versions = version_group.parent
    f = versions.parent.parent
    prev_version = versions[version_group.attrs["prev_version"]]

    # The internal dataset storage is rooted at _version_data, so a dataset in the
    # top-level versions group would collide with the versions group itself.
    # Sanity-check the path.
    for name in datasets:
        name = posixpath.normpath(name.lstrip("/")).partition("/")[0]
        if name in FORBIDDEN_NAMES:
            raise ValueError(f"{name} is a forbidden dataset or group name; aborting.")

    if not isinstance(chunks, defaultdict):
        chunks = defaultdict(type(None), **(chunks or {}))
    if not isinstance(filters, defaultdict):
        filters = defaultdict(Filters, **(filters or {}))

    if make_current:
        versions.attrs["current_version"] = version_name

    for name, data in datasets.items():
        if isinstance(data, DatasetWrapper):
            data = data.dataset

        if isinstance(data, InMemoryDataset):
            # New version of an existing dataset
            if not data.staged_changes.has_changes:
                # The virtual dataset was not changed from the previous
                # version. Just copy it to the new version directly.
                assert data.name.startswith(prev_version.name + "/")
                data_name = data.name[len(prev_version.name + "/") :]
                data_copy_name = posixpath.join(version_group.name, data_name)
                version_group.copy(data, data_copy_name)
                data_copy = f[data_copy_name]
                data_copy.attrs.clear()
                for k, v in data.attrs.items():
                    data_copy.attrs[k] = v
                continue
            staged_changes = data.staged_changes
        elif isinstance(data, InMemorySparseDataset):
            # Either a new sparse dataset or DatasetWrapper performing a hotswap of its
            # inner dataset. Create the (empty) raw_data + hash table if they don't
            # exist yet; otherwise validate chunks, filters, fillvalue, and dtype
            # against them.
            ds_chunks = chunks[name]
            if ds_chunks is None:
                # write_dataset() would otherwise guess the chunk size from the empty
                # array below instead of using the one baked into staged_changes, which
                # commit_staged_changes() asserts on.
                ds_chunks = data.chunks
            write_dataset(
                f,
                name,
                np.empty((0,) * len(data.shape), dtype=data._buffer.dtype),
                chunks=ds_chunks,
                filters=filters[name],
                fillvalue=data.fillvalue,
            )
            staged_changes = data.staged_changes
        elif isinstance(data, InMemoryArrayDataset):
            # Either a new dense dataset or DatasetWrapper performing a hotswap of its
            # inner dataset.
            # Resolve the chunk size upfront: write_dataset() would otherwise guess
            # it from the empty array below instead of from the real data shape.
            ds_chunks = chunks[name]
            if f"_version_data/{name}/raw_data" not in f:
                ds_chunks = normalize_chunks(ds_chunks, data.shape, data._buffer.dtype)

            # Create the (empty) raw_data + hash table if they don't exist yet;
            # otherwise validate chunks, filters, fillvalue, and dtype against them.
            write_dataset(
                f,
                name,
                # Note: data._buffer.dtype could be StringDType while data.dtype
                # presents as object dtype. Avoid unnecessary conversion.
                np.empty((0,) * data.ndim, dtype=data._buffer.dtype),
                chunks=ds_chunks,
                filters=filters[name],
                fillvalue=data.fillvalue,
            )
            chunk_size = tuple(f[f"_version_data/{name}/raw_data"].attrs["chunks"])

            staged_changes = StagedChangesArray.from_array(
                data._buffer,
                chunk_size=chunk_size,
                fill_value=data.fillvalue,
                as_base_slabs=False,
            )
        else:
            raise AssertionError("Unreachable")

        commit_staged_changes(f, name, staged_changes)
        create_virtual_dataset(
            f,
            version_name,
            name,
            staged_changes,
            attrs=data.attrs,
            fillvalue=data.fillvalue,
        )

    version_group.attrs["committed"] = True

    if timestamp is None:
        timestamp = datetime.datetime.now(datetime.timezone.utc)
    elif isinstance(timestamp, datetime.datetime):
        if timestamp.utcoffset() != datetime.timedelta(0):
            raise ValueError("timestamp must be in UTC")
    elif isinstance(timestamp, np.datetime64):
        timestamp = _datetime64_to_utc(timestamp)
    else:
        raise TypeError(
            "timestamp must be either a datetime.datetime or numpy.datetime64 object"
        )
    version_group.attrs["timestamp"] = timestamp.strftime(TIMESTAMP_FMT)
    TimestampIndex.invalidate(versions)


def delete_version(f, version_name, new_current=None):
    """
    Delete version `version_name`.
    """
    versions = f["_version_data/versions"]

    if version_name not in versions:
        raise ValueError(f"version {version_name!r} does not exist")
    if not new_current:
        new_current = "__first_version__"
    if new_current not in versions:
        raise ValueError(f"version {new_current!r} does not exist")

    del versions[version_name]
    versions.attrs["current_version"] = new_current
    TimestampIndex.invalidate(versions)


def get_nth_previous_version(f, version_name, n):
    versions = f["_version_data/versions"]
    if version_name not in versions:
        raise IndexError(f"Version {version_name!r} not found")

    version = version_name
    for _ in range(n):
        version = versions[version].attrs["prev_version"]

        # __first_version__ is a meta-version and should not be returnable
        if version == "__first_version__":
            raise IndexError(f"{version_name!r} has fewer than {n} versions before it")

    return version


def _datetime64_to_utc(timestamp: np.datetime64) -> datetime.datetime:
    """Convert a numpy datetime64 of any unit, assumed to be UTC, to a UTC datetime.

    ``datetime64.astype(datetime.datetime)`` returns an int for units finer than
    microseconds, such as the nanoseconds used by pandas, and a ``datetime.date``
    for units of a day or coarser. Convert to microseconds first, which is also
    the resolution of TIMESTAMP_FMT. Finer units are truncated, so a lookup still
    finds the latest version at or before the given time.
    """
    if np.isnat(timestamp):
        raise ValueError("timestamp must not be NaT")
    return (
        timestamp.astype("datetime64[us]")
        .astype(datetime.datetime)
        .replace(tzinfo=datetime.timezone.utc)
    )


def _timestamp_to_str(timestamp: datetime.datetime | np.datetime64) -> str:
    if isinstance(timestamp, np.datetime64):
        return _datetime64_to_utc(timestamp).strftime(TIMESTAMP_FMT)
    if isinstance(timestamp, datetime.datetime):
        if timestamp.utcoffset() != datetime.timedelta(0):
            raise ValueError("timestamp must be in UTC")
        return timestamp.strftime(TIMESTAMP_FMT)
    raise TypeError(
        "timestamp must be either a datetime.datetime or numpy.datetime64 object"
    )


class TimestampIndex:
    """The version timestamps of a file, sorted for binary search.

    Building the index reads the timestamp of every version once; each lookup
    then takes O(log n) time instead of reading all n timestamps again.

    The index is a snapshot of the versions group. Creating, committing or deleting
    a version marks every index of that file as :attr:`stale`, whichever wrapper or
    file handle it was built through; a stale index must be rebuilt before it is
    used again.
    """

    #: The indexes in use, for :meth:`invalidate` to find them
    _live: ClassVar[WeakSet[TimestampIndex]] = WeakSet()

    #: True if a version was created, committed or deleted after the index was built
    stale: bool

    def __init__(self, f):
        versions = f["_version_data/versions"]
        # Note: Due to low time resolution on Windows + Python 3.10/3.11, it is
        # possible that all non-first versions have the same timestamp of
        # __first_version__. Do not accidentally discard them.
        # In case of multiple "best match" versions with identical timestamps,
        # return the first one yielded by iterating the versions group (iteration
        # order is not guaranteed by HDF5/h5py).
        entries = sorted(
            (versions[version].attrs["timestamp"], i, version)
            for i, version in enumerate(versions)
            if version != "__first_version__"
        )
        self._timestamps = [ts for ts, _, _ in entries]
        self._versions = [version for _, _, version in entries]
        self._group_hash = hash(versions.id)
        self.stale = False
        TimestampIndex._live.add(self)

    @classmethod
    def invalidate(cls, versions: Group) -> None:
        """Mark all the indexes of the given versions group as stale.

        h5py hashes HDF5 objects by file number and object number, which all the
        handles to a file share. So this reaches the indexes built through any
        VersionedHDF5File wrapper and any h5py.File handle of the same file.
        """
        group_hash = hash(versions.id)
        for index in list(cls._live):
            if index._group_hash == group_hash:
                index.stale = True

    def lookup(self, timestamp, exact=False):
        """Return the name of the version with the given timestamp or, unless
        exact=True, of the latest version before it.
        """
        ts = _timestamp_to_str(timestamp)
        # Timestamps are compared as strings, as they are stored.
        i = bisect.bisect_left(self._timestamps, ts)
        if i < len(self._timestamps) and self._timestamps[i] == ts:
            return self._versions[i]
        if exact:
            raise KeyError(f"Version with timestamp {timestamp} not found")
        if i == 0:
            raise KeyError(f"Version with timestamp before {timestamp} not found")
        # The first of the versions sharing the latest timestamp before ts
        latest = self._timestamps[i - 1]
        return self._versions[bisect.bisect_left(self._timestamps, latest)]


def get_version_by_timestamp(f, timestamp, exact=False):
    return TimestampIndex(f).lookup(timestamp, exact=exact)


def set_current_version(f, version_name):
    versions = f["_version_data/versions"]
    if version_name not in versions:
        raise ValueError(f"Version {version_name!r} not found")

    versions.attrs["current_version"] = version_name


def all_versions(f, *, include_first=False):
    """
    Return a generator that iterates all versions by name

    If include_first is True, it will include '__first_version__'.

    Note that the order of the versions is completely arbitrary.
    """
    versions = f["_version_data/versions"]
    for version in versions:
        if version == "__first_version__":
            if include_first:
                yield version
        else:
            yield version
