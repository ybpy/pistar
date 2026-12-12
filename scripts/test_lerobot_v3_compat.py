"""Regression coverage for v3 shard/video offsets and the existing v2.1 path."""

import json
from pathlib import Path
import subprocess
import sys

import av
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from label_advantage_from_vlm import _build_v3_label_requests, _write_v3_advantage
from openpi.training.config import DataConfig
from openpi.training.data_loader import create_torch_dataset
from openpi.training.lerobot_v3 import LeRobotV3Dataset


CAMERA = "observation.images.cam_high"
REPO = Path(__file__).resolve().parents[1]
FPS = 10


def make_v3(root, task):
    frames = root / "data/chunk-000"
    episodes = root / "meta/episodes/chunk-000"
    video = root / "videos" / CAMERA / "chunk-000"
    for path in (frames, episodes, video):
        path.mkdir(parents=True)
    info = {
        "codebase_version": "v3.0", "fps": FPS, "total_frames": 9, "total_episodes": 3,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {CAMERA: {"dtype": "video", "shape": [32, 32, 3]},
                     "action": {"dtype": "float32", "shape": [2]}},
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    tasks = pd.DataFrame({"task": [task], "task_index": [0]}).set_index("task")
    pq.write_table(pa.Table.from_pandas(tasks), root / "meta/tasks.parquet")
    rows = [
        {
            "episode_index": i, "length": 3, "tasks": [task], "dataset_from_index": i * 3,
            "dataset_to_index": (i + 1) * 3, "data/chunk_index": 0, "data/file_index": int(i > 0),
            f"videos/{CAMERA}/chunk_index": 0, f"videos/{CAMERA}/file_index": 0,
            f"videos/{CAMERA}/from_timestamp": i * 3 / FPS, f"videos/{CAMERA}/to_timestamp": (i + 1) * 3 / FPS,
        }
        for i in range(3)
    ]
    pq.write_table(pa.Table.from_pylist(rows), episodes / "file-000.parquet")
    table = pa.table({
        "index": np.arange(9), "episode_index": np.arange(9) // 3, "frame_index": np.arange(9) % 3,
        "timestamp": (np.arange(9) % 3 / FPS).astype(np.float32), "task_index": np.zeros(9, dtype=np.int64),
        "action": pa.array([[float(i), float(-i)] for i in range(9)], type=pa.list_(pa.float32(), 2)),
        "intervention": [0] * 6 + [1] * 3, "reward_label": np.full(9, -0.1, dtype=np.float32),
        "adv_ind": ["none"] * 6 + ["positive"] * 3,
    })
    pq.write_table(table.slice(0, 2), frames / "file-000.parquet")
    pq.write_table(table.slice(2), frames / "file-001.parquet")
    with av.open(str(video / "file-000.mp4"), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(9):
            pixels = np.zeros((32, 32, 3), np.uint8)
            pixels[:, :, i // 3] = 220
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_v3_reader_and_merge(tmp_path):
    a, b, out = (tmp_path / p for p in ("a", "b", "merged"))
    make_v3(a, "first task")
    make_v3(b, "other task")
    config = DataConfig(local_data_dir=str(a), prompt_from_task=True, action_sequence_keys=("action",))
    dataset = create_torch_dataset(config, 3, None)
    assert len(dataset) == 9 and dataset[1]["prompt"] == "first task"
    alias = LeRobotV3Dataset(a, action_keys=("actions",), action_horizon=3)
    np.testing.assert_array_equal(alias[1]["actions"][:, 0], [1, 2, 2])
    np.testing.assert_array_equal(dataset[1]["action"][:, 0], [1, 2, 2])
    np.testing.assert_array_equal(dataset[1]["action_is_pad"], [False, False, True])
    assert int(dataset[2][CAMERA][:, 10, 10].argmax()) == 0
    assert int(dataset[3][CAMERA][:, 10, 10].argmax()) == 1
    raw = LeRobotV3Dataset(a)
    train, val = raw.split_indices(.01, seed=42)
    assert len(train) == 6 and len(val) == 3
    assert {int(raw[i]["episode_index"]) for i in train}.isdisjoint(int(raw[i]["episode_index"]) for i in val)

    subprocess.run([sys.executable, str(REPO / "scripts/merge_datasets.py"), "--sources", str(a),
                    str(b), "--output", str(out)], check=True, cwd=REPO)
    merged = LeRobotV3Dataset(out, action_keys=("action",), action_horizon=3)
    assert len(merged) == 18 and merged.meta.tasks == {0: "first task", 1: "other task"}
    assert int(merged[9]["episode_index"]) == 3 and int(merged[9]["task_index"]) == 1
    np.testing.assert_array_equal(merged[10]["action"][:, 0], [1, 2, 2])
    assert int(merged[12][CAMERA][:, 10, 10].argmax()) == 1
    assert len(list((out / "videos").rglob("*.mp4"))) == 2


def test_v3_advantage_does_not_cross_episode_boundaries(tmp_path):
    source = tmp_path / "source"
    make_v3(source, "task")
    files = sorted((source / "data").rglob("*.parquet"))
    requests, selected, total, demos, rollouts = _build_v3_label_requests(
        files, reward_col="reward_label", human_col="intervention", lookahead=2
    )
    assert (selected, total, demos, rollouts) == (list(range(6)), 9, 3, 6)
    assert [r.episode_id for r in requests] == [0, 1]
    assert [len(r.v3_writes) for r in requests] == [2, 1]
    for request in requests:
        np.testing.assert_array_equal(request.future_positions, [2, 2, 2])
        outcomes = ["positive", "negative", "negative"] if not request.episode_id else ["negative"] * 3
        for path, local, positions in request.v3_writes:
            _write_v3_advantage(path, "adv_ind", [(int(i), outcomes[j]) for i, j in zip(local, positions, strict=True)])
    all_labels = [v for f in files for v in pq.read_table(f)["adv_ind"].to_pylist()]
    assert all_labels == ["positive"] + ["negative"] * 5 + ["positive"] * 3
    assert pq.read_table(files[1]).schema.field("action").type == pa.list_(pa.float32(), 2)


def test_v21_stays_on_legacy_reader(tmp_path):
    root = tmp_path / "v21"
    dataset = LeRobotDataset.create(
        repo_id="pistar-test/v21", root=root, fps=FPS, use_videos=False,
        features={"action": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]}},
    )
    for index in range(3):
        dataset.add_frame({"action": np.asarray([index, -index], dtype=np.float32), "task": "legacy task"})
    dataset.save_episode()
    cfg = DataConfig(local_data_dir=str(root), prompt_from_task=True, action_sequence_keys=("action",))
    legacy = create_torch_dataset(cfg, 2, None)
    assert len(legacy) == 3 and legacy[1]["prompt"] == "legacy task"
    np.testing.assert_array_equal(legacy[1]["action"][:, 0], [1, 2])
