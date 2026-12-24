# Accelerated value inference

The value model supports three execution modes. The default `orig` retains the original per-view encoder path. `fast` folds equally shaped cameras into the local batch, runs the shared encoder once, and restores the token order and camera masks. `mixed` also uses BF16 operands with FP32 output for the Gemma value backbone's parameterized matrix products. Normalization and the value head keep their existing precision. The mixed-precision switch is scoped to that backbone.

For value training, set `PISTAR_VALUE_MODE=mixed` on the existing `scripts/train_value.py` command. For programmatic use, pass `speed_mode` to `ValueModelConfig`. Use the same mode and batch size for repeat measurements. Changing either may shift small numerical values and affect rankings near the cutoff.

## Predict from a cache

Run from the repository environment with the local OpenPI package and bundled Gemma on the Python path. Use a checkpoint step directory containing `ema_params` and a `value_camera_config.json` in that directory or its parent. The program requires the EMA tree and fails if it is missing.

```bash
python scripts/infer_cached_values.py \
  --checkpoint /path/to/checkpoints/step_00005000 \
  --tokenizer-path /path/to/tokenizer.model \
  --rgb /path/to/rgb.npy \
  --prompt "Insert the battery into the compartment." \
  --batch-size 256 --depth 2 --speed-mode mixed \
  --output /path/to/new-results
```

Supply one constant prompt per run. The RGB cache is a NumPy array with dtype `uint8` and shape `[frames, cameras, 224, 224, 3]`. Use the same resizing and padding as training. Supply all selected views in canonical checkpoint order (head, left wrist, right wrist, omitting any unselected cameras). Every input view is treated as present. For per-frame prompts or missing camera masks, use the existing dataset loaders.

A single host uses all visible JAX devices. Choose a global batch divisible by the device count. Consecutive full batches can share the underlying memory map. A background worker prepares the next upload while previous outputs are collected in order. The final batch repeats its last frame and drops the padding before returning predictions. `--depth` bounds the number of outstanding predictions. The output directory must be new. It receives `values.npy` and a `summary.json` with timing, model settings, and frame count.

## Optional advantage labels

Add the following flags together to the same command.

```bash
--lengths /path/to/lengths.npy --rewards /path/to/rewards.npy \
--intervention /path/to/intervention.npy --lookahead 50 --top-percent 30
```

Lengths are positive integer counts for complete, continuous episodes in input order. They must sum to the frame count. Rewards and the boolean intervention mask each have one element per frame. Never concatenate discontinuous clips into a single episode. The estimator adds rewards up to the lookahead, uses a future value of zero at termination, and subtracts the current value. It never bootstraps across episode boundaries.

## Failed episode tails

The same `--lookahead N` controls both the advantage horizon and the forced-negative interval. For a failed episode of length T, positions from max(0, T − N) through T − 1 are negative even when the raw advantage is high or an intervention occurred. An episode of at most N steps is entirely negative. Successful episodes have no forced-negative interval. Interventions outside failed tails stay positive.

`advantages.npy` contains unmodified raw scores. For `positive.npy`, compute the rounded top-percent quota from all non-intervention frames, then fill that many positions from the remaining non-intervention candidates in descending advantage order. Ties use input order. If there are fewer candidates than slots, select only the candidates. For example, a cohort of 100 non-intervention frames at 30% retains 30 positives when ten frames are excluded and 90 remain eligible. Include the complete cohort in one run for a global ranking.

- Cached RGB inference accepts `--success success.npy` with one explicit success flag per episode, aligned with the lengths. When omitted, a negative terminal RECAP reward signals failure. Supply explicit outcomes for custom rewards.
- LeRobot labeling reads `success` or `if_success` and otherwise checks the terminal RECAP reward of each rollout. All-intervention demonstrations are skipped unless explicitly marked failed. For v3, the mask follows the frame sequence across file boundaries.
- HDF5 labeling uses the stored outcome attributes or the original terminal reward before stride aggregation. N counts retained steps. Dropped frames keep their usual placeholder. Rebuild the inference cache after changing the horizon.

These rules change the binary indicator only. Predicted values, rewards, and advantage scores keep their original scale.

## Tests

```bash
python -m pytest scripts/test_failure_tail.py scripts/test_value_pipeline.py scripts/test_recap_labels.py \
  scripts/test_value_multicamera.py scripts/test_value_regularization.py
```
