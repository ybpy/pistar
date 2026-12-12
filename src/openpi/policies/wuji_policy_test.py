import dataclasses
import io
import json
from types import SimpleNamespace
from unittest import mock

from flax import nnx
import jax
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openpi import transforms
from openpi.models import model
from openpi.models import pi0_config
from openpi.models import tokenizer as tokenizer_module
from openpi.policies import wuji_policy
from openpi.training import config
from openpi.training import data_loader
from openpi.training import weight_loaders
from scripts.train import _load_weights_and_validate


@pytest.fixture
def tokenizer(monkeypatch):
    # No network access or checkpoint is required for the transform tests.
    instance = mock.Mock()
    instance.tokenize.return_value = (np.zeros(8, dtype=np.int32), np.ones(8, dtype=bool))
    monkeypatch.setattr(tokenizer_module, "PaligemmaTokenizer", lambda _: instance)
    return instance.tokenize


def sample(head="stereo_right"):
    return {
        "observation.state": np.arange(1, 55, dtype=np.float32),
        "action": np.full((100, 54), 61, dtype=np.float32),
        f"observation.images.{head}": np.full((3, 8, 9), 1.0, dtype=np.float32),
        "observation.images.cam_left_wrist": np.full((8, 9, 3), 10, dtype=np.uint8),
        "observation.images.cam_right_wrist": np.full((8, 9, 3), 20, dtype=np.uint8),
        "prompt": "transfer a cube",
    }


def test_tianji_sweep_config_keeps_recorded_targets(tmp_path, tokenizer):
    cfg = config.get_config("pi05_tianji_wuji_sweep_all61_15hz")
    assert cfg.model == pi0_config.Pi0Config(
        pi05=True,
        action_dim=54,
        action_horizon=50,
        max_token_len=256,
        dtype="bfloat16",
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        discrete_state_input=True,
    )
    assert isinstance(cfg.freeze_filter, nnx.Nothing)
    assert (cfg.batch_size, cfg.fsdp_devices, cfg.num_workers) == (128, 4, 8)
    assert (cfg.num_train_steps, cfg.ema_decay, cfg.seed) == (2976, 0.9801, 42)
    assert cfg.weight_loader.params_path == config.BASE_PARAMS
    assert cfg.weight_loader.skip_on_mismatch_regex == ".*(action_in_proj|action_out_proj|state_proj).*"
    data = cfg.data.create(tmp_path, cfg.model)
    assert data.repo_id == "tianji_wuji_sweep_all61_15hz"
    assert data.prompt_from_task
    raw = sample()
    raw["action"] = np.arange(50 * 54, dtype=np.float32).reshape(50, 54)
    batch = transforms.compose(
        [*data.repack_transforms.inputs, *data.data_transforms.inputs, *data.model_transforms.inputs]
    )(raw)
    np.testing.assert_array_equal(batch["actions"], raw["action"])
    np.testing.assert_array_equal(tokenizer.call_args.args[1], raw["observation.state"])
    assert tokenizer.call_args.args[2] is None


@pytest.mark.parametrize("head", ["cam_high", "stereo_right"])
@pytest.mark.usefixtures("tokenizer")
def test_dual_arm_targets(tmp_path, head):
    cfg = config.get_config("pi05_wuji_multi_54d")
    data = cfg.data.create(tmp_path, cfg.model)
    assert data.action_sequence_keys == ("action",)
    assert cfg.model.action_horizon == 100
    raw = sample(head)
    inputs = transforms.compose([*data.repack_transforms.inputs, *data.data_transforms.inputs])(raw)
    assert inputs["image"]["base_0_rgb"].shape == (8, 9, 3)
    for key, intensity in (("base_0_rgb", 255), ("left_wrist_0_rgb", 10), ("right_wrist_0_rgb", 20)):
        assert inputs["image_mask"][key]
        assert inputs["image"][key].dtype == np.uint8
        assert np.all(inputs["image"][key] == intensity)
    expected = np.full((100, 54), 61, dtype=np.float32)
    for start in (0, 27):
        expected[:, start : start + 7] -= inputs["state"][start : start + 7]
    np.testing.assert_array_equal(inputs["actions"], expected)
    assert np.all(raw["action"] == 61)


@pytest.mark.parametrize("adv_ind", ["positive", "negative", "none"])
def test_pistar_conditions(tmp_path, tokenizer, adv_ind):
    cfg = config.get_config("pi05_star_wuji_multi_54d")
    data = cfg.data.create(tmp_path, cfg.model)
    repack = transforms.compose(data.repack_transforms.inputs)
    with pytest.raises(KeyError, match="adv_ind"):
        repack(sample())
    obs = repack({**sample(), "adv_ind": adv_ind})
    result = transforms.compose([*data.data_transforms.inputs, *data.model_transforms.inputs])(obs)
    assert tokenizer.call_args.args[2] == adv_ind
    assert tokenizer.call_args.kwargs["adv_ind_dropout"]
    assert "adv_ind" not in result
    assert result["actions"].shape == (100, 54)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.usefixtures("tokenizer")
def test_single_arm_custom_dof(tmp_path, side):
    factory = config.LeRobotWujiDataConfig(arm_mode=f"single_{side}", arm_dof=6, hand_dof=20)
    with pytest.raises(ValueError, match="action_dim=26"):
        factory.create(tmp_path, pi0_config.Pi0Config(pi05=True, action_dim=54))
    data = factory.create(tmp_path, pi0_config.Pi0Config(pi05=True, action_dim=26))
    raw = sample()
    other = "left" if side == "right" else "right"
    del raw[f"observation.images.cam_{other}_wrist"]
    raw["observation.state"] = raw["observation.state"][:26]
    raw["action"] = raw["action"][:, :26]
    inputs = transforms.compose([*data.repack_transforms.inputs, *data.data_transforms.inputs])(raw)
    assert not inputs["image_mask"][f"{other}_wrist_0_rgb"]
    assert inputs["image_mask"][f"{side}_wrist_0_rgb"]
    assert np.all(inputs["actions"][:, 6:] == 61)
    np.testing.assert_array_equal(inputs["actions"][0, :6], 61 - raw["observation.state"][:6])


def test_wrong_width_and_nonfinite():
    inputs = wuji_policy.WujiInputs()
    obs = wuji_policy.RepackWuji("dual", pistar=False)(sample())
    with pytest.raises(ValueError, match="positions"):
        inputs({**obs, "observation/state": np.zeros(53)})
    with pytest.raises(ValueError, match="actions"):
        inputs({**obs, "actions": np.full((1, 54), np.nan)})
    with pytest.raises(ValueError, match="actions"):
        inputs({**obs, "actions": np.zeros((100, 32))})


def test_multidataset_fps_prompts_and_weights(monkeypatch):
    periods = {}

    def make_dataset(repo_id, delta_timestamps):
        periods[repo_id] = delta_timestamps["action"][1]
        return [{"task_index": 0}] * (2 if repo_id == "a" else 8)

    monkeypatch.setattr(data_loader, "_LeRobotV21Dataset", make_dataset)
    monkeypatch.setattr(
        data_loader.lerobot_dataset,
        "LeRobotDatasetMetadata",
        lambda repo: SimpleNamespace(fps=30 if repo == "a" else 20, tasks={0: f"task {repo}"}),
    )
    data = config.DataConfig(
        repo_id="wuji",
        prompt_from_task=True,
        action_sequence_keys=("action",),
        lerobot_datasets=(config.LeRobotDataset("a", 0.4), config.LeRobotDataset("b", 0.6)),
    )
    ds = data_loader.create_torch_dataset(data, 100, pi0_config.Pi0Config())
    assert (len(ds), ds[0]["prompt"], ds[2]["prompt"]) == (10, "task a", "task b")
    assert periods == {"a": 1 / 30, "b": 1 / 20}
    assert data_loader.lerobot_sampler(ds, data) is None
    weighted = dataclasses.replace(data, multi_dataset_mode="weighted")
    sampler = data_loader.lerobot_sampler(ds, weighted)
    np.testing.assert_allclose(sampler.weights, [0.2] * 2 + [0.075] * 8)
    with pytest.raises(ValueError, match="sum to 1"):
        data_loader.lerobot_sampler(ds, dataclasses.replace(weighted, lerobot_datasets=data.lerobot_datasets[:1]))


@pytest.mark.usefixtures("tokenizer")
def test_wuji_v3_named_and_multiple_datasets(tmp_path, monkeypatch):
    """Use real v3 Parquet columns through both the Tianji and multi-dataset paths."""
    cfg = config.get_config("pi05_tianji_wuji_sweep_all61_15hz")
    monkeypatch.setattr(data_loader, "HF_LEROBOT_HOME", tmp_path)
    root = tmp_path / cfg.data.repo_id
    (root / "meta/episodes").mkdir(parents=True)
    (root / "data").mkdir()
    cameras = ["observation.images." + key for key in ("stereo_right", "cam_left_wrist", "cam_right_wrist")]
    info = {"codebase_version": "v3.0", "fps": 15, "features": {k: {"dtype": "image"} for k in cameras}}
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(pa.table({"task_index": [0], "task": ["sweep"]}), root / "meta/tasks.parquet")
    episodes = pa.table(
        {"episode_index": [0, 1], "dataset_from_index": [0, 2], "dataset_to_index": [2, 3], "length": [2, 1]}
    )
    pq.write_table(episodes, root / "meta/episodes/part.parquet")
    buffer = io.BytesIO()
    Image.new("RGB", (9, 8), (255, 0, 0)).save(buffer, format="PNG")
    frames = pa.table(
        {
            "index": [0, 1, 2],
            "episode_index": [0, 0, 1],
            "task_index": [0, 0, 0],
            "observation.state": [[0.0] * 54] * 3,
            "action": [[v] * 54 for v in (1.0, 2.0, 3.0)],
            **{key: [{"bytes": buffer.getvalue()}] * 3 for key in cameras},
        }
    )
    pq.write_table(frames, root / "data/part.parquet")

    data = cfg.data.create(tmp_path / "assets", cfg.model)
    sources = (config.LeRobotDataset(cfg.data.repo_id), config.LeRobotDataset(str(root)))
    for spec, idx in ((data, 0), (dataclasses.replace(data, lerobot_datasets=sources), 3)):
        dataset = data_loader.create_torch_dataset(spec, cfg.model.action_horizon, cfg.model)
        item = transforms.compose([*spec.repack_transforms.inputs, *spec.data_transforms.inputs])(dataset[idx])
        assert item["prompt"] == "sweep"
        assert item["actions"].shape == (50, 54)
        assert np.all(item["actions"][0] == 1)
        assert np.all(item["actions"][1:] == 2)  # Do not cross into the next episode.
        assert all(image.shape == (8, 9, 3) for image in item["image"].values())


def test_only_resized_projections_reinitialized(tmp_path, monkeypatch):
    loader = weight_loaders.PartialCheckpointWeightLoader(str(tmp_path))
    shapes = {
        "action_in_proj": {"kernel": jax.ShapeDtypeStruct((54, 4), np.float32)},
        "action_out_proj": {"kernel": jax.ShapeDtypeStruct((4, 54), np.float32)},
        "backbone": jax.ShapeDtypeStruct((3,), np.float32),
    }
    weights = {
        "action_in_proj": {"kernel": np.ones((32, 4))},
        "action_out_proj": {"kernel": np.ones((4, 32))},
        "backbone": np.ones(3),
    }
    monkeypatch.setattr(model, "restore_params", lambda *a, **kw: weights)
    loaded = _load_weights_and_validate(loader, shapes)
    assert set(loaded) == {"backbone"}
    assert loaded["backbone"].dtype == np.float32
    strict = dataclasses.replace(loader, skip_on_mismatch_regex=".*state_proj.*")
    with pytest.raises(ValueError, match="Shape mismatch at action_in_proj"):
        strict.load(shapes)
    weights["backbone"] = np.zeros(4)
    with pytest.raises(ValueError, match="Shape mismatch at backbone"):
        _load_weights_and_validate(loader, shapes)
