"""Merge local v3.0 archives while preserving shared video files and timing offsets."""

import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.training.lerobot_v3 import read_v3_episodes, read_v3_tasks, v3_data_files

DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _set_column(table, name, values):
    index = table.schema.get_field_index(name)
    if index < 0:
        raise ValueError(f"Missing v3 frame column: {name}")
    column = pa.array(values, type=table.schema.field(index).type)
    return table.set_column(index, name, column)


def _numbered_shard(path):
    match = re.fullmatch(r"chunk-(\d+)", path.parent.name)
    file = re.fullmatch(r"file-(\d+)\.parquet", path.name)
    if not match or not file:
        raise ValueError(f"Invalid LeRobot v3 shard path: {path}")
    return int(match[1]), int(file[1])


def _statistics(sources):
    stats = [_read_json(src / "meta/stats.json") if (src / "meta/stats.json").is_file() else {}
             for src in sources]
    available = set.intersection(*(set(part) for part in stats))
    merged = {}
    for key in sorted(available - {"episode_index", "task_index", "index"}):
        parts = [data[key] for data in stats]
        if any(not {"count", "mean", "std", "max", "min"} <= part.keys() for part in parts):
            continue
        counts = np.array([np.asarray(part["count"]).reshape(-1).sum() for part in parts], dtype=np.float64)
        if not counts.sum():
            continue
        means = np.stack([part["mean"] for part in parts])
        variances = np.square(np.stack([part["std"] for part in parts]))
        mean = np.average(means, axis=0, weights=counts)
        variance = np.average(variances + np.square(means - mean), axis=0, weights=counts)
        merged[key] = dict(count=[int(counts.sum())], mean=mean.tolist(), std=np.sqrt(variance).tolist(),
                           min=np.min([part["min"] for part in parts], axis=0).tolist(),
                           max=np.max([part["max"] for part in parts], axis=0).tolist())
    return merged


def merge_v3(sources, output: Path, *, overwrite: bool, chunks_size: int, fps: int | None):
    if chunks_size <= 0:
        raise ValueError("chunks_size must be positive")
    if any(output.is_relative_to(src) or src.is_relative_to(output) for src in sources):
        raise ValueError("Choose a merge output separate from the input datasets")
    if not overwrite and (output.exists() or output.is_symlink()):
        raise FileExistsError(output)
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError(f"Expected a directory destination: {output}")

    infos = [_read_json(src / "meta/info.json") for src in sources]
    first = infos[0]
    source_fps = first["fps"]
    features = first["features"]
    if fps is not None and fps != source_fps:
        raise ValueError("v3 merge preserves recorded FPS")
    if any(info["fps"] != source_fps or info["features"] != features for info in infos):
        raise ValueError("LeRobot v3 sources must have matching FPS and feature schemas")
    cameras = [name for name, feature in features.items() if feature["dtype"] == "video"]

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lerobot-v3-merge-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        metadata = staging / "meta"
        (metadata / "episodes/chunk-000").mkdir(parents=True)
        all_episodes, task_ids = [], {}
        data_number, global_frames = 0, 0
        next_video = dict.fromkeys(cameras, 0)

        for root, info in zip(sources, infos, strict=True):
            episodes = read_v3_episodes(root)
            if set(episodes) != set(range(len(episodes))):
                raise ValueError(f"{root}: expected contiguous episode IDs")
            task_mapping = {}
            for old_id, name in read_v3_tasks(root).items():
                task_mapping[old_id] = task_ids.setdefault(name, len(task_ids))
            episode_offset = len(all_episodes)
            data_moves, video_moves = {}, {}
            num_frames = 0

            for path in v3_data_files(root):
                table = pq.read_table(path)
                old_index = table["index"].to_numpy()
                expected = np.arange(num_frames, num_frames + len(table))
                if not np.array_equal(old_index, expected):
                    raise ValueError(f"{path}: frame index order does not match v3 metadata")
                data_moves[_numbered_shard(path)] = divmod(data_number, chunks_size)
                chunk, file = data_moves[_numbered_shard(path)]
                dest = staging / DATA_PATH.format(chunk_index=chunk, file_index=file)
                dest.parent.mkdir(parents=True, exist_ok=True)
                table = _set_column(table, "index", old_index + global_frames)
                table = _set_column(table, "episode_index", table["episode_index"].to_numpy() + episode_offset)
                table = _set_column(table, "task_index", [task_mapping[int(old)] for old in table["task_index"].to_pylist()])
                pq.write_table(table, dest)
                num_frames += len(table)
                data_number += 1
            if num_frames != info["total_frames"]:
                raise ValueError(f"{root}: frame count differs from info.json")

            for index, row in sorted(episodes.items()):
                row = row.copy()
                row.update(episode_index=index + episode_offset)
                for key in ("dataset_from_index", "dataset_to_index"):
                    row[key] = int(row[key]) + global_frames
                old = int(row["data/chunk_index"]), int(row["data/file_index"])
                row["data/chunk_index"], row["data/file_index"] = data_moves[old]
                row["meta/episodes/chunk_index"] = row["meta/episodes/file_index"] = 0
                for camera in cameras:
                    prefix = f"videos/{camera}/"
                    old_chunk, old_file = int(row[prefix + "chunk_index"]), int(row[prefix + "file_index"])
                    old = camera, old_chunk, old_file
                    if old not in video_moves:
                        chunk, file = divmod(next_video[camera], chunks_size)
                        next_video[camera] += 1
                        source = root / info["video_path"].format(
                            video_key=camera, chunk_index=old_chunk, file_index=old_file
                        )
                        dest = staging / VIDEO_PATH.format(video_key=camera, chunk_index=chunk, file_index=file)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, dest)
                        video_moves[old] = chunk, file
                    row[prefix + "chunk_index"], row[prefix + "file_index"] = video_moves[old]
                all_episodes.append(row)
            global_frames += num_frames

        tasks = pd.DataFrame({"task": list(task_ids), "task_index": list(task_ids.values())}).set_index("task")
        pq.write_table(pa.Table.from_pandas(tasks), metadata / "tasks.parquet")
        pq.write_table(pa.Table.from_pylist(all_episodes), metadata / "episodes/chunk-000/file-000.parquet")
        _write_json(metadata / "info.json", {
            **first, "codebase_version": "v3.0", "total_frames": global_frames, "total_episodes": len(all_episodes),
            "total_tasks": len(task_ids), "chunks_size": chunks_size,
            "data_path": DATA_PATH, "video_path": VIDEO_PATH if cameras else None,
            "splits": {"train": f"0:{len(all_episodes)}"},
        })
        _write_json(metadata / "stats.json", _statistics(sources))
        backup = Path(temporary) / "previous"
        if output.exists():
            if not overwrite:
                raise FileExistsError(output)
            output.rename(backup)
        try:
            staging.rename(output)
        except OSError:
            if backup.exists() and not output.exists():
                backup.rename(output)
            raise
    return len(all_episodes), global_frames
