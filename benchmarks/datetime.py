import warnings

import numpy as np

from .common import Benchmark


class TimeDatetimeAccess(Benchmark):
    def setup(self):
        super().setup()
        with self.vfile.stage_version("0") as sv:
            sv.create_dataset("data", data=self.rng.random(10))

        for i in range(1, 100):
            with self.vfile.stage_version(str(i)) as sv:
                sv["data"][:] = self.rng.random(10)
        # Suppress numpy timezone warning when converting to datetime64
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message="no explicit representation of timezones.*",
            )
            self.dts = [
                np.datetime64(self.vfile[str(i)].attrs["timestamp"]) for i in range(100)
            ]
        self.dt = self.dts[50]
        self.reopen()

    def time_version_by_datetime(self):
        # Based on https://github.com/deshaw/versioned-hdf5/issues/170
        for _ in range(100):
            _ = self.vfile[self.dt]["data"][:]

    def time_version_by_distinct_datetimes(self):
        # As-of reads at many different times, e.g. in a backtest.
        # vfile[dt] caches its result, and asv calls this method repeatedly after a
        # single setup(); call get_version_by_timestamp() to time a lookup every time.
        for dt in self.dts:
            _ = self.vfile.get_version_by_timestamp(dt)["data"][:]
