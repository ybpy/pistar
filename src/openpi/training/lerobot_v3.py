"""Local LeRobot v3.0 reading with the same sample fields used by PiStar's v2.1 loader."""

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Sequence
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq


def dataset_version(root: str | Path) -> str | None:
    info = Path(root).expanduser() / "meta/info.json"
    if not info.is_file():
        return None
    version = json.loads(info.read_text(encoding="utf-8")).get("codebase_version")
    return str(version).removeprefix("v") if version is not None else None


def read_v3_tasks(root: Path) -> dict[int, str]:
    table = pq.read_table(root / "meta/tasks.parquet")
    tasks = table.to_pandas()
    if "task_index" not in tasks.columns:
        raise ValueError(f"{root}: task_index is missing in tasks.parquet")
    names = tasks["task"] if "task" in tasks.columns else tasks.index
    result = {int(i): str(name) for i, name in zip(tasks["task_index"], names, strict=True)}
    if not result or len(result) != len(tasks):
        raise ValueError(f"{root}: invalid task index")
    return result


def read_v3_episodes(root: Path) -> dict[int, dict]:
    episodes = {}
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not files:
        raise ValueError(f"{root}: no LeRobot v3 episode metadata")
    for path in files:
        for row in pq.read_table(path).to_pylist():
            index = int(row["episode_index"])
            if index in episodes:
                raise ValueError(f"{root}: duplicate episode_index={index}")
            episodes[index] = row
    if not episodes:
        raise ValueError(f"{root}: empty LeRobot v3 episode index")
    return episodes


def v3_data_files(root: Path) -> list[Path]:
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise ValueError(f"{root}: no frame Parquet shards")
    return files


class LeRobotV3Dataset:
    """Read a local v3 archive without changing the legacy LeRobot package pin."""

    def __init__(self, root: str | Path, *, action_keys: Sequence[str] = (), action_horizon: int = 1):
        self.root = Path(root).expanduser().resolve(strict=True)
        if dataset_version(self.root) != "3.0":
            raise ValueError(f"{self.root}: expected dataset format v3.0")
        self.info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        self.fps = float(self.info["fps"])
        self.features = self.info["features"]
        self.meta = SimpleNamespace(fps=self.fps, tasks=read_v3_tasks(self.root))
        self.episodes = read_v3_episodes(self.root)
        self.action_keys = tuple(action_keys)
        self.action_horizon = int(action_horizon)
        if self.fps <= 0 or self.action_horizon <= 0:
            raise ValueError("Expected positive FPS and action horizon")
        self.video_keys = [key for key, feature in self.features.items() if feature["dtype"] == "video"]
        self.image_keys = [key for key, feature in self.features.items() if feature["dtype"] == "image"]
        self.data_files = v3_data_files(self.root)
        self.shard_offsets = [0]
        for path in self.data_files:
            part = pq.ParquetFile(path)
            indices = part.read(columns=["index"])["index"].to_numpy()
            start = self.shard_offsets[-1]
            if not np.array_equal(indices, np.arange(start, start + len(indices))):
                raise ValueError(f"{path}: expected contiguous global indices in shard order")
            self.shard_offsets.append(start + len(indices))
        end = 0
        for row in sorted(self.episodes.values(), key=lambda item: item["dataset_from_index"]):
            first, last = int(row["dataset_from_index"]), int(row["dataset_to_index"])
            if first != end or last <= first or last - first != int(row["length"]):
                raise ValueError(f"{self.root}: invalid bounds for episode {row['episode_index']}")
            end = last
        if end != len(self):
            raise ValueError(f"{self.root}: episode bounds do not cover the frame data")
        self._tables = OrderedDict()
        self._containers = OrderedDict()

    def __len__(self) -> int:
        return self.shard_offsets[-1]

    def split_indices(self, fraction: float, seed: int) -> tuple[list[int], list[int]]:
        if not 0 < fraction < 1 or len(self.episodes) < 2:
            raise ValueError("Use a separate validation dataset when fewer than two episodes are available")
        ids = sorted(self.episodes)
        rng = np.random.default_rng(seed)
        count = min(len(ids) - 1, max(1, int(np.ceil(fraction * len(ids)))))
        validation_ids = set(rng.permutation(ids)[:count].tolist())
        train, validation = [], []
        for key in ids:
            episode = self.episodes[key]
            indices = range(int(episode["dataset_from_index"]), int(episode["dataset_to_index"]))
            (validation if key in validation_ids else train).extend(indices)
        return train, validation

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_tables"] = OrderedDict()
        state["_containers"] = OrderedDict()
        return state

    def _table(self, shard: int):
        table = self._tables.pop(shard, None)
        if table is None:
            table = pq.read_table(self.data_files[shard])
        self._tables[shard] = table
        if len(self._tables) > 2:
            self._tables.popitem(last=False)
        return table

    def _locate(self, index: int) -> tuple[int, int]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = bisect_right(self.shard_offsets, index) - 1
        return shard, index - self.shard_offsets[shard]

    def _video(self, camera: str, episode: dict, timestamp: float):
        import av
        import torch

        prefix = f"videos/{camera}/"
        target = timestamp + float(episode[prefix + "from_timestamp"])
        if target >= float(episode[prefix + "to_timestamp"]) + 1e-3:
            raise ValueError(f"{self.root}: timestamp exceeds video bounds for {camera}")
        path = self.root / self.info["video_path"].format(
            video_key=camera, chunk_index=int(episode[prefix + "chunk_index"]),
            file_index=int(episode[prefix + "file_index"]),
        )
        container = self._containers.pop(path, None)
        if container is None:
            container = av.open(str(path))
            container.streams.video[0].thread_count = 1
        self._containers[path] = container
        if len(self._containers) > 4:
            self._containers.popitem(last=False)[1].close()
        stream = container.streams.video[0]
        origin = stream.start_time or 0
        time_base = float(stream.time_base)
        container.seek(origin + int(target / time_base), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            frame_time = (frame.pts - origin) * time_base
            if abs(frame_time - target) <= 1e-3:
                pixels = frame.to_ndarray(format="rgb24")
                return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
            if frame_time > target + 1e-3:
                break
        raise ValueError(f"{path}: could not find {camera} at {target:.6f}s")

    def __getitem__(self, index: int):
        from PIL import Image
        import torch

        shard, offset = self._locate(int(index))
        row = self._table(shard).slice(offset, 1).to_pylist()[0]
        episode = self.episodes[int(row["episode_index"])]
        if not int(episode["dataset_from_index"]) <= index < int(episode["dataset_to_index"]):
            raise ValueError(f"{self.root}: frame {index} is outside its episode bounds")
        last = int(episode["dataset_to_index"]) - 1
        item = {}
        for key, value in row.items():
            if value is None or isinstance(value, (str, dict, bytes)):
                item[key] = value
            elif isinstance(value, list) and value and isinstance(value[0], str):
                item[key] = value[0] if len(value) == 1 else value
            else:
                item[key] = torch.as_tensor(value)
        for key in self.action_keys:
            source_key = key if key in row else {"action": "actions", "actions": "action"}.get(key, key)
            if source_key not in row:
                raise KeyError(f"{self.root}: missing action column {key}")
            window = np.minimum(np.arange(index, index + self.action_horizon), last)
            actions = []
            for position in window:
                action_shard, local = self._locate(int(position))
                actions.append(self._table(action_shard)[source_key][local].as_py())
            item[key] = item[source_key] = torch.as_tensor(np.asarray(actions, dtype=np.float32))
            item[f"{key}_is_pad"] = torch.arange(index, index + self.action_horizon) > last
        for camera in self.video_keys:
            item[camera] = self._video(camera, episode, float(row["timestamp"]))
        for camera in self.image_keys:
            value = row.get(camera)
            if isinstance(value, dict) and (value.get("bytes") or value.get("path")):
                path = io.BytesIO(value["bytes"]) if value.get("bytes") else self.root / value["path"]
                with Image.open(path) as image:
                    pixels = np.array(image.convert("RGB"))
                item[camera] = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
        return item
