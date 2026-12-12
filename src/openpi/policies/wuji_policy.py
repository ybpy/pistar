"""Wuji Hand transforms adapted from wuji-technology/wuji-openpi (Apache-2.0).

Each active side contributes arm joints followed by hand joints, left side first.
LeRobot training samples contain absolute joint positions and targets.
"""

import dataclasses
from typing import Literal

import numpy as np

from openpi import transforms

WUJI_ACTION_DIM = 54
ArmMode = Literal["dual", "single_left", "single_right"]


def active_sides(arm_mode: ArmMode) -> tuple[str, ...]:
    if arm_mode == "dual":
        return ("left", "right")
    if arm_mode in ("single_left", "single_right"):
        return (arm_mode.removeprefix("single_"),)
    raise ValueError(f"Unsupported Wuji arm mode: {arm_mode}")


@dataclasses.dataclass(frozen=True)
class RepackWuji(transforms.DataTransformFn):
    arm_mode: ArmMode
    pistar: bool

    def __call__(self, data: dict) -> dict:
        # The original recordings use stereo_right. Some conversions use cam_high.
        head = "observation.images.stereo_right"
        if head not in data:
            head = "observation.images.cam_high"
        result = {
            "observation/image": data[head],
            "observation/state": data["observation.state"],
            "actions": data["action"],
            "prompt": data["prompt"],
        }
        for side in active_sides(self.arm_mode):
            result[f"observation/{side}_wrist_image"] = data[f"observation.images.cam_{side}_wrist"]
        if self.pistar:
            result["adv_ind"] = data["adv_ind"]
        return result


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[-1] != 3 and image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected a Wuji RGB image, got {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255, 0, 255)
    return np.asarray(image, dtype=np.uint8)


@dataclasses.dataclass(frozen=True)
class WujiInputs(transforms.DataTransformFn):
    action_dim: int = WUJI_ACTION_DIM
    arm_mode: ArmMode = "dual"

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (self.action_dim,) or not np.all(np.isfinite(state)):
            raise ValueError(f"Expected {self.action_dim} finite Wuji joint positions, got shape {state.shape}")
        head = _parse_image(data["observation/image"])
        images = {"base_0_rgb": head}
        mask = {"base_0_rgb": np.True_}
        for side in ("left", "right"):
            key = f"{side}_wrist_0_rgb"
            enabled = side in active_sides(self.arm_mode)
            images[key] = _parse_image(data[f"observation/{side}_wrist_image"]) if enabled else np.zeros_like(head)
            mask[key] = np.bool_(enabled)
        result = {"state": state, "image": images, "image_mask": mask}
        # DeltaActions modifies the array in place. Never mutate a dataset sample.
        actions = np.array(data["actions"], dtype=np.float32, copy=True)
        if actions.ndim != 2 or actions.shape[-1] != self.action_dim or not np.all(np.isfinite(actions)):
            raise ValueError(f"Expected finite Wuji actions [T, {self.action_dim}], got {actions.shape}")
        result["actions"] = actions
        result["prompt"] = data["prompt"]
        if "adv_ind" in data:
            result["adv_ind"] = data["adv_ind"]
        return result
