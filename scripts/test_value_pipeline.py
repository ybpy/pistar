"""Regression tests for the cached value path and deterministic label selection."""

from infer_cached_values import label_values
import numpy as np
import pytest

from openpi.training.recap_labels import episode_advantages
from openpi.training.recap_labels import rank_advantages
from openpi.training.value_pipeline import frame_batch
from openpi.training.value_pipeline import predict_ordered


class Prediction(np.ndarray):
    def copy_to_host_async(self):
        pass


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("count", [1, 7, 8, 9, 16, 19])
def test_predictions_are_trimmed_and_ordered(count, depth):
    frames = np.arange(count * 3, dtype=np.uint8).reshape(count, 3)
    frames.setflags(write=False)

    def predict(batch):
        assert batch.shape == (8, 3)
        return batch[:, 2].view(Prediction)

    values = predict_ordered(frames, predict, np.asarray, batch_size=8, depth=depth)
    np.testing.assert_array_equal(values, frames[:, 2])
    if count >= 8:
        assert np.shares_memory(frames, frame_batch(frames, 0, 8))
    if count % 8:
        batch = frame_batch(frames, count // 8 * 8, 8)
        assert np.all(batch[count % 8 :] == frames[-1])


def test_errors_propagate():
    def failed_upload(_):
        raise OSError("input failure")

    frames = np.zeros((10, 3))
    with pytest.raises(OSError, match="input failure"):
        predict_ordered(frames, np.asarray, failed_upload, batch_size=8)
    with pytest.raises(ValueError, match="positive batch"):
        predict_ordered(frames, np.asarray, np.asarray, batch_size=8, depth=0)
    with pytest.raises(ValueError, match="Invalid value predictions"):
        predict_ordered(frames, lambda _: np.full(8, np.nan), np.asarray, batch_size=8)


@pytest.mark.parametrize("n", [1, 16, 17, 49, 50, 51, 384])
@pytest.mark.parametrize("h", [1, 17, 50])
def test_advantages_match_scalar(n, h):
    rng = np.random.default_rng(103)
    values = -rng.random(n, dtype=np.float32)
    rewards = -rng.random(n, dtype=np.float32)
    expected = np.array([
        float(rewards[i : i + h].sum()) + (float(values[i + h]) if i + h < n else 0.0) - float(values[i])
        for i in range(n)
    ], dtype=np.float32)
    np.testing.assert_array_equal(episode_advantages(values, rewards, h), expected)


def test_one_global_pool_with_ties_and_interventions():
    scores = np.array([-4, -3, 5, 5, 5, 5, 4], dtype=np.float32)
    human = np.array([True, True, False, False, False, False, False])
    np.testing.assert_array_equal(rank_advantages(scores, human), [True, True, True, True, False, False, False])
    np.testing.assert_array_equal(rank_advantages(scores, human, 0), human)
    assert rank_advantages(scores, human, 100).all()
    assert rank_advantages(scores, np.ones_like(human)).all()
    with pytest.raises(ValueError, match="percentage"):
        rank_advantages(scores, human, 101)
    with pytest.raises(ValueError, match="boolean intervention"):
        rank_advantages(scores, human[:-1])


def test_labels_stop_at_each_episode():
    values = np.array([-0.1, -0.2, -0.8, -0.6], np.float32)
    rewards = np.array([-0.1, 0, -0.1, -0.5], np.float32)
    human = np.array([True, False, False, False])
    adv, positive = label_values(values, np.array([2, 2]), rewards, human, lookahead=1, top_percent=30)
    np.testing.assert_allclose(adv, [-0.2, 0.2, 0.1, 0.1], atol=1e-7)
    np.testing.assert_array_equal(positive, [True, True, False, False])
    with pytest.raises(ValueError, match="frame counts"):
        label_values(values, np.array([1, 2]), rewards, human, lookahead=1, top_percent=30)
