"""Run PiStar value inference over ordered RGB caches, with optional global RECAP ranking."""

import argparse
import json
from pathlib import Path
import time

import jax
import numpy as np
import orbax.checkpoint as ocp
from train_value import GemmaValueTokenizer

from openpi.models.value_model_config import ValueModelConfig
from openpi.shared.value_cameras import CAMERA_CONFIG_FILE
from openpi.shared.value_cameras import resolve_camera_names
from openpi.training.recap_labels import episode_advantages
from openpi.training.recap_labels import failure_tail_mask
from openpi.training.recap_labels import rank_advantages
from openpi.training.value_pipeline import infer_cached


def load_ema(checkpoint: Path):
    """Use only the EMA tree and checkpoint step. Do not fall back to raw weights."""
    checkpoint = checkpoint.resolve(strict=True)
    with ocp.PyTreeCheckpointer() as reader:
        metadata = reader.metadata(str(checkpoint))
        tree = getattr(metadata, "tree", metadata)
        if "ema_params" not in tree or not tree["ema_params"]:
            raise ValueError(f"No EMA weights in {checkpoint}")
        subset = {key: tree[key] for key in ("ema_params", "step") if key in tree}
        restore_args = jax.tree.map(
            lambda leaf: ocp.ArrayRestoreArgs(restore_type=np.ndarray) if hasattr(leaf, "shape") else ocp.RestoreArgs(),
            subset,
        )
        args = ocp.args.PyTreeRestore(item=subset, restore_args=restore_args, transforms={})
        result = reader.restore(str(checkpoint), args=args)
    return result["ema_params"], int(result["step"]) if "step" in result else None


def label_values(values, lengths, rewards, human, *, lookahead, top_percent, success=None):
    """Keep lookahead inside each episode, then rank across the complete cohort."""
    if lengths.ndim != 1 or lengths.dtype.kind not in "iu" or (lengths < 1).any():
        raise ValueError("Episode lengths must be positive integers")
    if sum(map(int, lengths)) != len(values) or rewards.shape != values.shape:
        raise ValueError("Inconsistent frame counts")
    if not np.isfinite(rewards).all():
        raise ValueError("Nonfinite rewards")
    if success is None:
        # RECAP gives success zero terminal reward and failure a negative cost.
        success = rewards[np.cumsum(lengths, dtype=np.int64) - 1] >= 0
    success = np.asarray(success)
    if success.shape != lengths.shape:
        raise ValueError("Expected one success flag per episode")
    forced = np.zeros(len(values), dtype=bool)
    advantages = np.empty_like(values, dtype=np.float32)
    start = 0
    for length, ok in zip(lengths, success, strict=True):
        stop = start + int(length)
        advantages[start:stop] = episode_advantages(values[start:stop], rewards[start:stop], lookahead)
        forced[start:stop] = failure_tail_mask(int(length), ok, lookahead)
        start = stop
    return advantages, rank_advantages(advantages, human, top_percent, forced_negative=forced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Orbax step directory with EMA")
    parser.add_argument("--rgb", type=Path, required=True, help="uint8 [frames, views, 224, 224, 3] .npy")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--speed-mode", choices=("orig", "fast", "mixed"))
    parser.add_argument("--lengths", type=Path, help="One length per continuous recording, .npy")
    parser.add_argument("--rewards", type=Path, help="Frame rewards, .npy")
    parser.add_argument("--intervention", type=Path, help="Boolean frame mask, .npy")
    parser.add_argument("--success", type=Path, help="One outcome per episode (.npy). Defaults to RECAP terminal rewards.")
    parser.add_argument("--lookahead", type=int, default=50)
    parser.add_argument("--top-percent", type=float, default=30.0)
    args = parser.parse_args()
    labels = (args.lengths, args.rewards, args.intervention)
    if (any(labels) or args.success is not None) and not all(labels):
        parser.error("Provide lengths, rewards and intervention together")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.lookahead <= 0 or not 0 <= args.top_percent <= 100:
        parser.error("Invalid lookahead or top-percent")
    if not (args.checkpoint / CAMERA_CONFIG_FILE).is_file() and not (
        args.checkpoint.parent / CAMERA_CONFIG_FILE
    ).is_file():
        parser.error("Missing value_camera_config.json, cannot establish view order")
    cameras = resolve_camera_names(checkpoint=args.checkpoint)
    config = ValueModelConfig(camera_names=cameras, **({"speed_mode": args.speed_mode} if args.speed_mode else {}))
    frames = np.load(args.rgb, mmap_mode="r", allow_pickle=False)
    tokenizer = GemmaValueTokenizer(config.max_token_len, tokenizer_path=str(args.tokenizer_path))
    tokens, mask = tokenizer.tokenize(args.prompt)
    if config.speed_mode != "orig":
        width = max(16, int(np.flatnonzero(mask)[-1]) + 1)
        tokens, mask = tokens[:width], mask[:width]
    params, step = load_ema(args.checkpoint)
    model = config.load(params)
    start = time.perf_counter()
    values = infer_cached(model, frames, tokens, mask, batch_size=args.batch_size, depth=args.depth)
    elapsed = time.perf_counter() - start
    outputs = {"values": values}
    if all(labels):
        lengths, rewards, human = (np.load(p, allow_pickle=False) for p in labels)
        success = np.load(args.success, allow_pickle=False) if args.success is not None else None
        outputs["advantages"], outputs["positive"] = label_values(
            values, lengths, rewards, human, lookahead=args.lookahead, top_percent=args.top_percent, success=success
        )
    args.output.mkdir(parents=True, exist_ok=False)
    for name, array in outputs.items():
        np.save(args.output / f"{name}.npy", array, allow_pickle=False)
    summary = {
        "checkpoint": str(args.checkpoint), "ema_step": step, "frames": len(values), "cameras": cameras,
        "speed_mode": config.speed_mode, "prompt": args.prompt, "devices": jax.local_device_count(),
        "batch_size": args.batch_size, "depth": args.depth, "inference_including_compile_seconds": elapsed,
        "lookahead": args.lookahead if all(labels) else None, "top_percent": args.top_percent if all(labels) else None,
    }
    if all(labels):
        summary["failed_tail_negative_steps"] = args.lookahead
        summary["outcome_source"] = str(args.success) if args.success is not None else "terminal_reward"
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
