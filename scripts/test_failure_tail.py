"""Check failure-tail handling in cache, LeRobot, and HDF5 labeling."""

import h5py
from infer_cached_values import label_values
from label_advantage_from_vlm import InferredValueCache
from label_advantage_from_vlm import _build_pending_label_requests
from label_advantage_from_vlm import _build_v3_label_requests
from label_advantage_from_vlm import _rank_rollouts
import label_advantage_hdf5 as hdf
from label_advantage_hdf5 import _rank_inferred
from label_advantage_hdf5 import _write_inferred_episode
from label_advantage_hdf5 import _write_positive_episode
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openpi.training.recap_labels import RecapLabelScale
from openpi.training.recap_labels import failure_tail_mask
from openpi.training.recap_labels import rank_advantages


@pytest.mark.parametrize("horizon", [1, 2, 17, 50, 80])
def test_failed_tail_is_exactly_one_lookahead(horizon):
    lengths = np.array([55, 3, 55])
    values = np.linspace(-0.9, 0.0, lengths.sum(), dtype=np.float32)
    rewards = np.zeros_like(values)
    human = np.ones(len(values), dtype=bool)
    adv, positive = label_values(
        values, lengths, rewards, human, success=[False, False, True], lookahead=horizon, top_percent=30
    )
    expected = np.ones(len(values), dtype=bool)
    expected[max(0, 55 - horizon) : 55] = False
    expected[max(55, 58 - horizon) : 58] = False
    np.testing.assert_array_equal(positive, expected)
    # The flag changes the ranking only. Neither rewards nor values are rewritten.
    normal, _ = label_values(values, lengths, rewards, human, lookahead=horizon, top_percent=30)
    np.testing.assert_array_equal(adv, normal)
    assert not failure_tail_mask(55, success=True, lookahead=horizon).any()


def test_recap_terminal_reward_fallback_and_backfill():
    lengths = np.array([4, 4])
    scores = np.array([0, 1, 7, 9, 5, 5, 2, 1], np.float32)
    human = np.array([False, False, False, True, False, False, True, False])
    forced = np.array([False, False, True, True, False, False, False, False])
    result = rank_advantages(scores, human, 50, forced_negative=forced)
    # Six autonomous steps give three slots, with a stable tie at score 1.
    np.testing.assert_array_equal(result, [False, True, False, False, True, True, True, False])
    assert not rank_advantages(scores, human, 100, forced_negative=forced)[forced].any()
    rewards = np.array([0, 0, 0, -0.1, 0, 0, 0, 0], np.float32)
    adv, labels = label_values(-scores, lengths, rewards, human, lookahead=2, top_percent=100)
    assert adv[2] > 0
    assert adv[3] > 0
    np.testing.assert_array_equal(labels, ~forced)
    with pytest.raises(ValueError, match="one success"):
        label_values(scores, lengths, rewards, human, success=[True], lookahead=2, top_percent=30)
    with pytest.raises(ValueError, match="positive lookahead"):
        failure_tail_mask(1, success=False, lookahead=0)
    with pytest.raises(ValueError, match="forced-negative"):
        rank_advantages(scores, human, forced_negative=forced[:-1])


@pytest.mark.parametrize("v3", [False, True])
def test_lerobot_episode_boundaries_and_human_precedence(tmp_path, v3):
    table = pa.table({
        "index": np.arange(8), "frame_index": np.tile(np.arange(4), 2), "episode_index": np.repeat([0, 1], 4),
        "intervention": [0, 1, 0, 1, 0, 0, 0, 0], "reward_label": np.zeros(8, dtype=np.float32),
        "success": [[False]] * 4 + [[True]] * 4,
    })
    shards = [table.slice(0, 3), table.slice(3)] if v3 else [table.slice(0, 4), table.slice(4)]
    files = [tmp_path / f"{i}.parquet" for i in range(2)]
    for part, path in zip(shards, files, strict=True):
        pq.write_table(part, path)
    build = _build_v3_label_requests if v3 else _build_pending_label_requests
    requests, ids, *_ = build(files, reward_col="reward_label", human_col="intervention", lookahead=2)
    assert ids == list(range(8))
    cache = InferredValueCache(values_by_episode_frame={i: dict.fromkeys(range(4), -0.8) for i in (0, 1)})
    first, second = _rank_rollouts(requests, cache, lookahead=2, top_percent=100)
    np.testing.assert_array_equal(first, [True, True, False, False])
    assert second.all()


def test_hdf5_uses_retained_steps_and_original_outcome(tmp_path, monkeypatch):
    monkeypatch.setattr(hdf, "frame_keep_mode", lambda _: "two_of_three")
    monkeypatch.setattr(hdf, "read_barcodes", lambda _: {})
    monkeypatch.setattr(hdf, "load_prompt_segments", lambda *_: [])
    scale = RecapLabelScale.from_episodes([(6, False), (6, True)])
    paths = [tmp_path / str(i) for i in range(2)]
    for i, folder in enumerate(paths):
        folder.mkdir()
        with h5py.File(folder / "episode.hdf5", "w") as handle:
            handle.create_dataset("action", shape=(6, 1))
            handle.create_dataset("reward_label", data=scale.labels(6, bool(i))[1])
            handle.create_dataset("intervention", data=[0, 0, 0, 1, 0, 0])
            handle.attrs["value_label_method"] = scale.metadata()["method"]
    jobs, frames = hdf.build_jobs(paths, 2)
    masks, threshold = _rank_inferred(jobs, frames, np.zeros(len(frames)), 2, 100)
    np.testing.assert_array_equal(masks[0], [True, True, False, False])
    assert masks[1].all()
    job = dict(jobs[0], threshold=threshold)
    assert _write_inferred_episode((job, masks[0], "test"))["ok"]
    with h5py.File(job["path"]) as handle:
        assert handle["adv_ind"].asstr()[:].tolist() == ["positive", "positive", "none", "negative", "negative", "none"]
        assert handle.attrs["adv_ind_forced_negative"] == 2
    with pytest.raises(ValueError, match="lookahead changed"):
        _rank_inferred(jobs, frames, np.zeros(len(frames)), 3, 100)


def test_hdf5_marked_failure_overrides_early_positive(tmp_path):
    path = tmp_path / "episode.hdf5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("action", shape=(3, 1))
        handle.attrs["value_label_if_success"] = "fail"
    assert _write_positive_episode(str(tmp_path), lookahead=2)["ok"]
    with h5py.File(path) as handle:
        assert handle["adv_ind"].asstr()[:].tolist() == ["positive", "negative", "negative"]


def test_failed_episode_shorter_than_horizon_has_no_positive_slots():
    scores = np.full(5, -0.9, np.float32)
    _, labels = label_values(
        scores, np.array([5]), np.zeros_like(scores), np.zeros(5, bool),
        success=["failure"], lookahead=50, top_percent=100,
    )
    assert not labels.any()
