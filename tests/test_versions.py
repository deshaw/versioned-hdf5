import h5py
import numpy as np
import pytest
from numpy.testing import assert_equal

from versioned_hdf5.backend import DEFAULT_CHUNK_SIZE, Filters, initialize
from versioned_hdf5.replay import delete_versions
from versioned_hdf5.versions import (
    TimestampIndex,
    all_versions,
    commit_version,
    create_version_group,
    delete_version,
    get_nth_previous_version,
    set_current_version,
)
from versioned_hdf5.wrappers import InMemoryArrayDataset


def test_create_version(h5file):
    chunk_size = 2**10
    chunks = (chunk_size,)
    data = np.concatenate(
        (np.ones((2 * chunk_size,)), 2 * np.ones(chunks), 3 * np.ones(chunks))
    )

    version1 = create_version_group(h5file, "version1", "")
    dataset = InMemoryArrayDataset("test_data", data, parent=version1)
    commit_version(
        version1,
        {"test_data": dataset},
        chunks={"test_data": chunks},
        filters={"test_data": Filters(compression="gzip", compression_opts=3)},
    )

    version_bad = create_version_group(h5file, "version_bad", "")
    dataset = InMemoryArrayDataset("test_data", data, parent=version_bad)
    with pytest.raises(ValueError):
        commit_version(
            version_bad, {"test_data": dataset}, chunks={"test_data": (2**9,)}
        )
    delete_version(h5file, "version_bad", "version1")

    version_bad = create_version_group(h5file, "version_bad", "")
    dataset = InMemoryArrayDataset("test_data", data, parent=version_bad)
    with pytest.raises(ValueError):
        commit_version(
            version_bad,
            {"test_data": dataset},
            filters={"test_data": Filters(compression="lzf")},
        )
    delete_version(h5file, "version_bad", "version1")

    version_bad = create_version_group(h5file, "version_bad", "")
    dataset = InMemoryArrayDataset("test_data", data, parent=version_bad)
    with pytest.raises(ValueError):
        commit_version(
            version_bad,
            {"test_data": dataset},
            filters={"test_data": Filters(compression_opts=4)},
        )
    delete_version(h5file, "version_bad", "version1")

    assert version1.attrs["prev_version"] == "__first_version__"
    assert version1.parent.attrs["current_version"] == "version1"
    # Test against the file here, not version1, since version1 is the
    # InMemoryGroup returned from create_version_group, but we did not add
    # the datasets to it directly.
    assert_equal(h5file["_version_data/versions/version1/test_data"], data)

    ds = h5file["/_version_data/test_data/raw_data"]

    assert ds.shape == (3 * chunk_size,)
    assert_equal(ds[0 : 1 * chunk_size], 1.0)
    assert_equal(ds[1 * chunk_size : 2 * chunk_size], 2.0)
    assert_equal(ds[2 * chunk_size : 3 * chunk_size], 3.0)
    assert ds.compression == "gzip"
    assert ds.compression_opts == 3

    data[0] = 0.0
    version2 = create_version_group(h5file, "version2", "version1")

    dataset1 = InMemoryArrayDataset("test_data", data, parent=version1)
    with pytest.raises(ValueError):
        commit_version(version1, {"test_data": dataset1}, make_current=False)
    dataset2 = InMemoryArrayDataset("test_data", data, parent=version2)
    commit_version(version2, {"test_data": dataset2}, make_current=False)
    assert version2.attrs["prev_version"] == "version1"
    assert_equal(h5file["_version_data/versions/version2/test_data"], data)
    assert version2.parent.attrs["current_version"] == "version1"

    assert ds.shape == (4 * chunk_size,)
    assert_equal(ds[0 : 1 * chunk_size], 1.0)
    assert_equal(ds[1 * chunk_size : 2 * chunk_size], 2.0)
    assert_equal(ds[2 * chunk_size : 3 * chunk_size], 3.0)
    assert_equal(ds[3 * chunk_size], 0.0)
    assert_equal(ds[3 * chunk_size + 1 : 4 * chunk_size], 1.0)
    assert ds.compression == "gzip"
    assert ds.compression_opts == 3

    assert set(all_versions(h5file)) == {"version1", "version2"}
    assert set(all_versions(h5file, include_first=True)) == {
        "version1",
        "version2",
        "__first_version__",
    }


def test_create_version_chunks(h5file):
    chunk_size = 2**10
    chunks = (chunk_size,)
    data = np.concatenate(
        (np.ones((2 * chunk_size,)), 2 * np.ones(chunks), 3 * np.ones(chunks))
    )
    # TODO: Support creating the initial version with chunks
    version1 = create_version_group(h5file, "version1")
    dataset = InMemoryArrayDataset("test_data", data, parent=version1)
    commit_version(
        version1,
        {"test_data": dataset},
        chunks={"test_data": chunks},
        filters={"test_data": Filters(compression="gzip", compression_opts=3)},
    )
    version_bad = create_version_group(h5file, "version_bad", "")
    dataset = InMemoryArrayDataset("test_data", data, parent=version_bad)
    with pytest.raises(ValueError):
        commit_version(
            version_bad, {"test_data": dataset}, chunks={"test_data": (2**9,)}
        )
    delete_version(h5file, "version_bad", "version1")

    version_bad = create_version_group(h5file, "version_bad", "")
    dataset = InMemoryArrayDataset("test_data", data, parent=version_bad)
    with pytest.raises(ValueError):
        commit_version(
            version_bad,
            {"test_data": dataset},
            filters={"test_data": Filters(compression="lzf")},
        )
    delete_version(h5file, "version_bad", "version1")

    version_bad = create_version_group(h5file, "version_bad", "")
    dataset = InMemoryArrayDataset("test_data", data, parent=version_bad)
    with pytest.raises(ValueError):
        commit_version(
            version_bad,
            {"test_data": dataset},
            filters={"test_data": Filters(compression_opts=4)},
        )
    delete_version(h5file, "version_bad", "version1")

    assert_equal(h5file["_version_data/versions/version1/test_data"], data)

    ds = h5file["/_version_data/test_data/raw_data"]

    assert ds.shape == (3 * chunk_size,)
    assert_equal(ds[0 : 1 * chunk_size], 1.0)
    assert_equal(ds[1 * chunk_size : 2 * chunk_size], 2.0)
    assert_equal(ds[2 * chunk_size : 3 * chunk_size], 3.0)
    assert ds.compression == "gzip"
    assert ds.compression_opts == 3

    data[0] = 0.0

    # Partially modify the dataset carried over from version1 and commit it as a
    # new version. Only the first chunk changed, so committing appends a single new
    # chunk to raw_data and reuses the others.
    version2 = create_version_group(h5file, "version2")
    version2["test_data"][0] = 0.0
    commit_version(version2, {"test_data": version2["test_data"]})
    assert_equal(h5file["_version_data/versions/version2/test_data"], data)

    assert ds.shape == (4 * chunk_size,)
    assert_equal(ds[0 : 1 * chunk_size], 1.0)
    assert_equal(ds[1 * chunk_size : 2 * chunk_size], 2.0)
    assert_equal(ds[2 * chunk_size : 3 * chunk_size], 3.0)
    assert_equal(ds[3 * chunk_size], 0.0)
    assert_equal(ds[3 * chunk_size + 1 : 4 * chunk_size], 1.0)
    assert ds.compression == "gzip"
    assert ds.compression_opts == 3

    data[0] = 2.0

    version3 = create_version_group(h5file, "version3")
    version3["test_data"][0] = 2.0
    commit_version(version3, {"test_data": version3["test_data"]})
    assert_equal(h5file["_version_data/versions/version3/test_data"], data)

    assert ds.shape == (5 * chunk_size,)
    assert_equal(ds[0 : 1 * chunk_size], 1.0)
    assert_equal(ds[1 * chunk_size : 2 * chunk_size], 2.0)
    assert_equal(ds[2 * chunk_size : 3 * chunk_size], 3.0)
    assert_equal(ds[3 * chunk_size], 0.0)
    assert_equal(ds[3 * chunk_size + 1 : 4 * chunk_size], 1.0)
    assert_equal(ds[4 * chunk_size], 2.0)
    assert_equal(ds[4 * chunk_size + 1 : 5 * chunk_size], 1.0)

    assert set(all_versions(h5file)) == {"version1", "version2", "version3"}


def test_get_nth_prev_version(h5file):
    data = np.concatenate(
        (
            np.ones((2 * DEFAULT_CHUNK_SIZE,)),
            2 * np.ones((DEFAULT_CHUNK_SIZE,)),
            3 * np.ones((DEFAULT_CHUNK_SIZE,)),
        )
    )

    version1 = create_version_group(h5file, "version1")
    dataset = InMemoryArrayDataset("test_data", data, parent=version1)
    commit_version(version1, {"test_data": dataset})

    data[0] = 2.0
    version2 = create_version_group(h5file, "version2")
    dataset = InMemoryArrayDataset("test_data", data, parent=version2)
    commit_version(version2, {"test_data": dataset})

    data[0] = 3.0
    version3 = create_version_group(h5file, "version3")
    dataset = InMemoryArrayDataset("test_data", data, parent=version3)
    commit_version(version3, {"test_data": dataset})

    data[1] = 2.0
    version2_1 = create_version_group(h5file, "version2_1", "version1")
    dataset = InMemoryArrayDataset("test_data", data, parent=version2_1)
    commit_version(version2_1, {"test_data": dataset})

    assert get_nth_previous_version(h5file, "version1", 0) == "version1"

    with pytest.raises(IndexError):
        get_nth_previous_version(h5file, "version1", 1)

    assert get_nth_previous_version(h5file, "version2", 0) == "version2"
    assert get_nth_previous_version(h5file, "version2", 1) == "version1"
    with pytest.raises(IndexError):
        get_nth_previous_version(h5file, "version2", 2)

    assert get_nth_previous_version(h5file, "version3", 0) == "version3"
    assert get_nth_previous_version(h5file, "version3", 1) == "version2"
    assert get_nth_previous_version(h5file, "version3", 2) == "version1"
    with pytest.raises(IndexError):
        get_nth_previous_version(h5file, "version3", 3)

    assert get_nth_previous_version(h5file, "version2_1", 0) == "version2_1"
    assert get_nth_previous_version(h5file, "version2_1", 1) == "version1"
    with pytest.raises(IndexError):
        get_nth_previous_version(h5file, "version2_1", 2)


def test_set_current_version(h5file):
    data = np.concatenate(
        (
            np.ones((2 * DEFAULT_CHUNK_SIZE,)),
            2 * np.ones((DEFAULT_CHUNK_SIZE,)),
            3 * np.ones((DEFAULT_CHUNK_SIZE,)),
        )
    )

    version1 = create_version_group(h5file, "version1")
    dataset = InMemoryArrayDataset("test_data", data, parent=version1)
    commit_version(version1, {"test_data": dataset})
    versions = h5file["_version_data/versions"]
    assert versions.attrs["current_version"] == "version1"

    data[0] = 2.0
    version2 = create_version_group(h5file, "version2")
    dataset = InMemoryArrayDataset("test_data", data, parent=version2)
    commit_version(version2, {"test_data": dataset})
    assert versions.attrs["current_version"] == "version2"

    set_current_version(h5file, "version1")
    assert versions.attrs["current_version"] == "version1"

    with pytest.raises(ValueError):
        set_current_version(h5file, "version3")


def test_delete_version(h5file):
    with pytest.raises(ValueError):
        delete_version(h5file, "version1")

    data = np.concatenate(
        (
            np.ones((2 * DEFAULT_CHUNK_SIZE,)),
            2 * np.ones((DEFAULT_CHUNK_SIZE,)),
            3 * np.ones((DEFAULT_CHUNK_SIZE,)),
        )
    )

    version1 = create_version_group(h5file, "version1")
    dataset = InMemoryArrayDataset("test_data", data, parent=version1)
    commit_version(version1, {"test_data": dataset})
    versions = h5file["_version_data/versions"]
    assert versions.attrs["current_version"] == "version1"

    with pytest.raises(ValueError):
        delete_version(h5file, "version1", "doesntexist")

    delete_version(h5file, "version1")
    versions = h5file["_version_data/versions"]

    assert versions.attrs["current_version"] == "__first_version__"
    assert list(versions) == ["__first_version__"]


@pytest.mark.parametrize(
    "name", ["versions", "versions/x", "/versions/x", "./versions/x", "a/../versions/x"]
)
def test_forbidden_dataset_name(h5file, name):
    data = np.concatenate(
        (
            np.ones((2 * DEFAULT_CHUNK_SIZE,)),
            2 * np.ones((DEFAULT_CHUNK_SIZE,)),
            3 * np.ones((DEFAULT_CHUNK_SIZE,)),
        )
    )
    v1 = create_version_group(h5file, "v1")
    dataset = InMemoryArrayDataset(name, data, parent=v1)

    with pytest.raises(ValueError, match="forbidden dataset or group name"):
        commit_version(v1, {name: dataset})


def test_timestamp_index_stale(h5file, tmp_path):
    """Creating, committing or deleting a version marks the indexes of that file, and
    only of that file, as stale.
    """
    with h5py.File(tmp_path / "other.h5", "w") as other_file:
        initialize(other_file)
        other_index = TimestampIndex(other_file)

        index = TimestampIndex(h5file)
        group = create_version_group(h5file, "v1")
        assert index.stale

        index = TimestampIndex(h5file)
        assert not index.stale
        commit_version(group, {})
        assert index.stale

        index = TimestampIndex(h5file)
        delete_version(h5file, "v1")
        assert index.stale

        commit_version(create_version_group(h5file, "v2"), {})
        index = TimestampIndex(h5file)
        delete_versions(h5file, ["v2"])
        assert index.stale

        assert not other_index.stale
