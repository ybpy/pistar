"""Bounded prefetch for ordered, frame-major value inference on JAX devices."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as api
from openpi.models.value_model import dist_to_value
from openpi.shared.value_cameras import CAMERA_MODEL_KEYS


def frame_batch(frames, start: int, batch_size: int) -> np.ndarray:
    """Use a view when possible. Repeat the last example only in the final batch."""
    if start < 0 or start >= len(frames) or batch_size < 1:
        raise ValueError("Invalid frame offset or batch size")
    chunk = np.asarray(frames[start : start + batch_size])
    if len(chunk) == batch_size:
        return np.ascontiguousarray(chunk)
    result = np.empty((batch_size, *chunk.shape[1:]), dtype=chunk.dtype)
    result[: len(chunk)] = chunk
    result[len(chunk) :] = chunk[-1]
    return result


def predict_ordered(frames, predict, upload, *, batch_size: int, depth: int = 2) -> np.ndarray:
    """Overlap one asynchronous upload with inference and collect outputs in input order.

    predict receives one uploaded batch and returns a JAX array of scalar values.
    The host array and frame order are never mutated. The final batch is trimmed.
    """
    if not len(frames) or batch_size < 1 or depth < 1:
        raise ValueError("Expected nonempty frames, a positive batch size and positive depth")
    output = np.empty(len(frames), np.float32)
    pending = deque()

    def prepare(start):
        return upload(frame_batch(frames, start, batch_size))

    def collect():
        offset, values = pending.popleft()
        host = np.asarray(values)
        if host.shape != (batch_size,) or not np.isfinite(host).all():
            raise ValueError(f"Invalid value predictions at frame {offset}")
        count = min(batch_size, len(output) - offset)
        output[offset : offset + count] = host[:count]

    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(prepare, 0)
        for start in range(0, len(frames), batch_size):
            batch = future.result()
            if start + batch_size < len(frames):
                future = worker.submit(prepare, start + batch_size)
            values = predict(batch)
            if depth > 1 and hasattr(values, "copy_to_host_async"):
                values.copy_to_host_async()
            pending.append((start, values))
            if len(pending) >= depth:
                collect()
        while pending:
            collect()
    return output


def infer_cached(model, frames, tokens, mask, *, batch_size: int, depth: int = 2) -> np.ndarray:
    """Run a constant-prompt cache through the value model using all visible devices."""
    keys = tuple(CAMERA_MODEL_KEYS[k] for k in model.config.camera_names)
    if frames.shape[1:] != (len(keys), 224, 224, 3) or frames.dtype != np.uint8:
        raise ValueError("Expected uint8 [frames, cameras, 224, 224, 3] matching checkpoint cameras")
    devices = jax.local_devices()
    if jax.process_count() != 1 or batch_size < 1 or batch_size % len(devices):
        raise ValueError("Use one host with batch_size divisible by the visible device count")
    if tokens.ndim != 1 or mask.shape != tokens.shape or not np.any(mask):
        raise ValueError("Expected one prompt and its nonempty token mask")
    mesh = jax.sharding.Mesh(np.asarray(devices), ("data",))
    replica = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    config = model.config
    model.eval()
    graph, weights = nnx.split(model)
    weights = jax.device_put(weights, replica)
    text = jax.device_put((tokens, mask), replica)

    def forward(params, batch, prompt):
        net = nnx.merge(graph, params)
        ids, valid = prompt
        n = batch.shape[0]
        obs = api.Observation.from_dict({
            "image": {name: batch[:, i] for i, name in enumerate(keys)},
            "image_mask": {name: jnp.ones((n,), dtype=bool) for name in keys},
            "state": jnp.zeros((n, config.action_dim), dtype=jnp.float32),
            "tokenized_prompt": jnp.broadcast_to(ids, (n, len(ids))),
            "tokenized_prompt_mask": jnp.broadcast_to(valid, (n, len(valid))),
        })
        obs = api.preprocess_observation(jax.random.key(0), obs, image_keys=keys, train=False)
        return dist_to_value(net(obs, train=False))

    compiled = jax.jit(forward, in_shardings=(replica, data, replica), out_shardings=data)
    return predict_ordered(
        frames,
        lambda batch: compiled(weights, batch, text),
        lambda array: jax.device_put(array, data),
        batch_size=batch_size,
        depth=depth,
    )
