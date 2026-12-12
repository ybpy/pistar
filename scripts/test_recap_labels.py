"""Check shared RECAP defaults and the labels written by both dataset formats."""

import argparse
import json
import sys

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.training.recap_labels import RecapLabelScale
from openpi.training.recap_labels import add_normalization_args
from scripts import add_hdf5_value_labels
from scripts import add_value_labels


def test_default_labels_match_across_formats(tmp_path, monkeypatch):
    # The longest episode succeeds. A shorter failure still sets the worst return.
    episodes = [(5, True), (3, False)]
    hdf5 = tmp_path / "hdf5"
    hdf5.mkdir()
    rows = []
    for index, (length, success) in enumerate(episodes):
        with h5py.File(hdf5 / f"{index}.hdf5", "w") as f:
            f["action"] = np.zeros((length, 2))
            f.attrs["success"] = success
        rows.extend(dict(episode_index=index, frame_index=t, success=success) for t in range(length))
    parquet = tmp_path / "data/file-000.parquet"
    parquet.parent.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), parquet)

    monkeypatch.setattr(sys, "argv", ["add_value_labels.py", "--data-dir", str(tmp_path)])
    add_value_labels.main()
    monkeypatch.setattr(sys, "argv", ["add_hdf5_value_labels.py", str(hdf5)])
    add_hdf5_value_labels.main()

    meta = json.loads((tmp_path / "meta/recap_value_labels.json").read_text())
    assert meta["normalization"] == "plus-c"
    assert meta["failure_cost"] == 5 and meta["divisor"] == 7
    table = pq.read_table(parquet)
    values = table["value_label"].to_numpy()
    rewards = table["reward_label"].to_numpy()
    assert values[:5].min() > values[5:].max()
    assert np.all(np.diff(values[5:]) > 0)
    for index, span in enumerate([slice(0, 5), slice(5, 8)]):
        np.testing.assert_allclose(values[span], np.cumsum(rewards[span][::-1], dtype=float)[::-1])
        with h5py.File(hdf5 / f"{index}.hdf5") as f:
            assert f.attrs["value_label_normalization"] == "plus-c"
            np.testing.assert_array_equal(f["value_label"][:], values[span])
            np.testing.assert_array_equal(f["reward_label"][:], rewards[span])


def test_default_api_and_explicit_legacy_settings():
    episodes = [(5, False)]
    default = RecapLabelScale.from_episodes(episodes)
    assert default.normalization == "plus-c" and default.divisor == 9
    parser = argparse.ArgumentParser()
    add_normalization_args(parser)
    args = parser.parse_args(["--normalization", "tmax-clip", "--failure-cost-ratio", "0.5"])
    legacy = RecapLabelScale.from_episodes(episodes, **vars(args))
    assert legacy == RecapLabelScale.from_lengths([5], failure_cost_ratio=0.5)
    np.testing.assert_allclose(legacy.labels(5, False)[0], [-1, -1, -0.9, -0.7, -0.5])
