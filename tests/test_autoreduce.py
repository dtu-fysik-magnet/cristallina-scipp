import h5py
import numpy as np
from sfdata import SFScanInfo

import cristallina_scipp as cs
from cristallina_scipp import autoreduce, channels, testing


def test_reduce_run_matches_reduce_scan_and_skips_steps_already_written(tmp_path, monkeypatch):
    path = testing.fluorescence_energy_scan(tmp_path / "raw")  # step 10: I0 misses a pulse, so the detector skips it
    windows = {"bragg": (7.0, None), "fluorescence": (5.5, 6.8)}
    out = autoreduce.reduce_run(path, tmp_path / "reduced", windows, i0_cutoff=0.6)

    scan = SFScanInfo(str(path))
    with h5py.File(out) as h5:
        assert len(h5) == len(scan)
        for name, (lower, upper) in windows.items():
            ref = cs.reduce_scan(scan, channels.JF, channels.JF_I0, cutoff=lower, upper_cutoff=upper, i0_cutoff=0.6)
            stored = np.stack([h5[f"step{i:04}/{name}"][()] for i in range(len(scan))])
            np.testing.assert_allclose(stored, ref.values, rtol=1e-6)
            assert stored.sum() > 0
            i0 = [h5[f"step{i:04}/i0"][()].sum() for i in range(len(scan))]
            np.testing.assert_allclose(i0, ref.coords["i0"].values)
            assert [h5[f"step{i:04}/pulse_id"].size for i in range(len(scan))] == list(ref.coords["n_pulses"].values)
        assert ref.coords["n_pulses"].values[10] < ref.coords["n_pulses"].values[0]

    calls = []
    monkeypatch.setattr(autoreduce, "reduce_step", lambda *a, **k: calls.append(a))
    autoreduce.reduce_run(path, tmp_path / "reduced", windows, i0_cutoff=0.6)
    assert calls == []  # same files, same settings: nothing to redo
