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

`advantages.npy` contains the raw scores. `positive.npy` is a boolean mask. Explicit interventions are always positive. All remaining frames in this run form one pool. The top percentage is rounded to the nearest frame with halves rounded up. Equal scores are resolved by input order. Include the full cohort in a single run when a global ranking is required. Neither the scores nor the source files are modified by ranking.

## Tests

```bash
python -m pytest scripts/test_value_pipeline.py scripts/test_recap_labels.py \
  scripts/test_value_multicamera.py scripts/test_value_regularization.py
```
