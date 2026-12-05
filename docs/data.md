# Offline PushT data

The reported experiments use a fixed replay assembled from earlier runs on
`gym-pusht==0.1.8`. The source RGB is 224 × 224, resets follow the registered
full-random task, and each transition records one `relative32_v1` command. The
horizon is 300 actions. A win is determined by post-step coverage strictly
greater than 0.95.

| Property | Original training replay | Reader-supplied replay |
| --- | --- | --- |
| Source | Zero-human-demo online **H-JEPA (`LeWM + IDM + SIGReg`) + DINOv2-S + SAC / MBPO** behavior & expert runs plus `5,000`-step random warm-up ([Stage 0 guide](expert-collection.md)) | Episodes provided in the format below |
| Size | 200,229 transitions, 201,163 RGB frames, 934 episodes (`warm.npy` `5,000` + `dense.bin` `150,173` + `peak_sac.bin` `24,703` + `mbpo.bin` `13,617` + `mbpo_aux.bin` `6,736`) | Determined by the export |
| Train / validation / blind transitions | 164,784 / 15,743 / 19,702 | Determined by reset-seed grouping |
| Behavior-cloning labels | 40,037 / 5,006 / 5,083 transitions from selected successful trajectories | Explicit per-episode `bc` flags |
| Coverage | Exact nonterminal values where available, strict success bounds, and recovered causal peak ranks | Supplied frame coverage and success flags, with unknown values preserved |
| Visual input | Frozen Wan2.1 VAE, one RGB frame per encode | The same codec and weights |

The original RGB, historical collection checkpoints, and derived numeric
training inputs live outside Git. The original behavior-cloning set uses the
fastest successful recorded trajectory per reset seed, sampled within each
split. Train, validation and blind splits are keyed by the numeric initial reset
seed across behavior policies. The world model and imagination training used
stored transitions without adding simulator interaction during those stages.

The public LeRobot PushT release contains 96 × 96 demonstration video. The original Diffusion Policy PushT environment applies an absolute
position target from its action space. Converting a demonstration export
requires matching decision and arrival frames, checking its coordinate and
controller semantics, and obtaining coverage with verified time alignment.
A converted public demonstration dataset supports a separate experiment with its own data provenance. [LeRobot PushT dataset card](https://huggingface.co/datasets/lerobot/pusht), [Diffusion Policy PushT environment](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/env/pusht/pusht_env.py)

## Wan2.1 weights

Install the repository dependencies. The codec needs Python 3.11 or later,
NumPy, PyTorch and einops. A CUDA device with BF16 support is the default for
encoding. The CPU device option also works for small checks.

Install the optional `huggingface_hub` package for the `hf` CLI, then
download the single VAE file and set the path from the repository root.

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B Wan2.1_VAE.pth \
  --revision 9790de27e9d6fb42f41a8d21bb5c4706610d6eb1 --local-dir inputs/artifacts/wan
export WAN_VAE_WEIGHTS="$PWD/inputs/artifacts/wan/Wan2.1_VAE.pth"
sha256sum "$WAN_VAE_WEIGHTS"
```

The expected SHA-256 is
`38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981`.
The rCM Wan2.1 tokenizer uses normalized posterior means, BF16 computation
without autocast, and an empty temporal cache for each T=1 image. It writes
FP16 latents in channel, height, width order, with shape `[16,28,28]` per
image. The vendored architecture and local loading changes are documented in
[the tokenizer notice](../data/NOTICE). [Official Wan2.1 VAE weight](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/blob/9790de27e9d6fb42f41a8d21bb5c4706610d6eb1/Wan2.1_VAE.pth)

## Export your episodes

Use one NumPy file `rgb.npy`, one NumPy archive `signals.npz`, and one JSON
manifest, with matching episode order throughout. For an episode of `n`
actions, append `n+1` frames starting with the reset image and ending with the
last post-step image. Append `n` actions and `n+1` coverage values. Start again
with the next reset image.

| Field | Shape or type | Meaning |
| --- | --- | --- |
| `rgb.npy` | `uint8 [F,224,224,3]` | RGB frames in time order within each episode |
| `signals.npz/actions` | `float32 [N,2]` | Normalized relative displacement, x right and y down, stored before the original action adapter clips the absolute target |
| `signals.npz/coverage` | `float32 [F]` | Target area fraction for the same indexed frame, with NaN for unknown |
| `signals.npz/coverage_kind` | Optional integer `[F]` | 0 unknown, 1 exact, 2 known strictly above 0.95. With no kind vector, finite values mean exact. |
| Manifest `seed` | Integer per episode | Numeric reset seed shared by trajectories from the same reset |
| Manifest `steps` | Integer per episode | Number of applied actions, 1 to 300 |
| Manifest `terminal` | Boolean per episode | Whether the last action reached strict official success |
| Manifest `bc` | Optional boolean per episode | Include these actions in behavior-cloning supervision, defaults to false |
| Manifest `truncated`, `collection_cut` | Optional booleans per episode | If supplied, must match the 300-action limit and success status |

For the experiment, `relative32_v1` adds 32 times the normalized x/y command
to the pre-action agent position and clips each coordinate to [0,512].
Export the original normalized command when available. An absolute target
that has already been clipped can correspond to multiple relative commands.
The continuous tanh-Gaussian behavior-cloning stage requires supervised
action components strictly between -1 and 1.

A successful arrival is recorded as kind 2, including when its exact input
coverage was available. The stored value 0.95 then denotes a lower bound.
Successful reset coverage can also be known, but a reset never terminates an
episode. At action 300 the TimeLimit sets `truncated` even if that action also
won. An unsuccessful record ending before action 300 is a collection cut.

Example `export.json` with 5 actions and 7 frames.

```json
{
  "action_protocol": "relative32_v1",
  "rgb": "rgb.npy",
  "labels": "signals.npz",
  "episodes": [
    {"seed": 31000000, "steps": 3, "terminal": true, "bc": true},
    {"seed": 31000001, "steps": 2, "terminal": false}
  ]
}
```

## Combine exports and select demonstrations

An aggregate manifest lists source exports in order. Each source names its own
RGB file, labels and episode records using the format above. The index maps
global frame IDs back to the original source arrays.

```json
{
  "sources": ["collection-a/export.json", "collection-b/export.json"],
  "demonstrations": {
    "step_budget": {"train": 40000, "validation": 5000, "blind": 5000},
    "seed": 26012031
  }
}
```

Omit `demonstrations` to use the per-episode `bc` flags. With
`demonstrations`, the shortest successful episode per numeric reset seed is
eligible for cloning. Ties use source order and then episode order. An empty
configuration object selects all eligible episodes. A step budget samples
whole eligible episodes within each split until the budget is reached or
the pool is exhausted. This can exceed the budget by part of one episode.
The choice affects cloning labels only. Dynamics training can use every
episode in the export.

## Build the replay and labels

Run the following from the repository root. The two encoding commands
must use the same `--shard-frames` and weight settings.

```bash
python -m data.prepare_episodes --episodes /path/to/export.json
python -m data.encode_frames --device cuda:0
python -m data.encode_frames --merge
python -m data.targets --peak-ranks inputs/artifacts/labels/archived_peak_ranks.npz
```

- `inputs/data/rows.npz` contains transition fields `obs`, `nxt`, `actions`, `episode`,
  `tick`, `split`, `bc`, `seed`, `source`, `terminal`, `truncated` and
  `collection_cut`. The `coverage` and `coverage_kind` arrays are indexed by
  frame ID. A transition at tick `t` addresses decision frame `obs`, applies
  its action and arrives at `nxt`. Consecutive transitions within an episode
  share those adjacent IDs.
- `frames.npy` contains `float16 [F,16,28,28]` latents. It is the only image
  array needed for the standard world-model and Agent CLS stages.
- `sources.json` and `frame_locations.npz` map frame IDs back to RGB. Source
  paths in a new export are relative to the replay directory. `--source-root`
  changes the base for relative paths when using data staged on a local disk.
  Keep the raw RGB immutable while encoding or resuming shards.
- `inputs/artifacts/labels/archived_peak_ranks*.npz` contain per-split causal rank bounds. The
  thresholds are 0.2, 0.4, 0.6, 0.8 and strictly above 0.95. Reset ranks are
  already credited. The reward labels record only newly claimed points on
  arrival. When coverage is missing, the label mask retains only increments
  certified by the bounds. Imagination start selection requires exact ranks
  wherever its loader requests them.
- Split IDs 0, 1 and 2 are train, validation and blind. The deterministic hash
  assigns 80%, 10% and 10% of hash buckets respectively. The realized
  proportions depend on the seeds. Review the split counts and coverage
  strata before running the later balanced readout or PPO stages.

For custom destinations, pass the replay with the training stage's `--data`
option and its training peak bounds with `--peak-ranks`. For stages that take a labels
directory, place all three peak archives together or set `--labels-out` in
`data.prepare_episodes`. Later experiment stages also require the pretrained world-model checkpoints,
evaluation panels, or held-out physics diagnostics described in the corresponding
stage documentation.

## Build D4 training views

Encode rotations 1–3 and rotations 0–3 followed by horizontal reflection
for groups 4–7. Every transformed RGB frame is encoded independently.
The identity view uses `frames.npy`. Held-out frames are excluded. All
orientations share the same sorted frame index and the matching action
transformation is applied by the training loader.

```bash
D4_WORK=/path/to/local-work/d4
D4_CACHE="$PWD/inputs/artifacts/views"
python -m data.prepare_views --work-dir "$D4_WORK" --device cuda:0
python -m data.pack_views --work-dir "$D4_WORK"
mkdir -p "$D4_CACHE"
tar --zstd -xf inputs/artifacts/train_views.tar.zst -C "$D4_CACHE"
```

Pass `--cache "$D4_CACHE"` to D4 training. On a machine with several devices,
independent calls can prepare distinct groups with `--group 1` through
`--group 7`. Use a fresh work directory when the RGB, transform implementation,
or weights change. `pack_views` verifies each archived member and the
copied archive. It also accepts an uncompressed `.tar` destination if
`zstd` is unavailable. Reserve local space for seven FP16 view arrays and
the archive. Each encoded frame costs 25,088 bytes per orientation.

## Verified examples

A four-episode synthetic export with 11 frames and seven transitions passed
the replay loader, one- and four-step indexing, split assignment, decision and
arrival labels, and the strict success check. Real Wan weights encoded the
11 images and all seven D4 transformations of the training subset on CPU.
The decode path and both archive formats also passed. On four original RGB
frames, CPU recomputation and the archived CUDA latents had 0.0090 relative
RMSE, measured as the norm of the difference divided by the archived norm.

With pytest installed, run `python -m pytest -q data/test_data.py` from the
repository root. Set `WAN_VAE_WEIGHTS` to exercise the actual codec. The
other tests use small synthetic episode exports.
