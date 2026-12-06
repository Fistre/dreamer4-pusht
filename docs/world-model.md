# World-model training for the 25M policy

The policy uses the fixed offline PushT replay, the eight-orientation joint checkpoint, and an early DMD student. This guide reconstructs their initialization chain. Every model-training command runs on the archived replay. See the [policy guide](policy.md) for training the Actor and Value in imagination.

## Inputs and outputs

Run commands from the repository root with CUDA PyTorch and the dependencies in `requirements.txt`. The reference teacher and joint training used PyTorch 2.10 with CUDA 12.8, and BF16 autocast. The commands below use a new output directory at each stage.

```bash
export PUSHT_DATA_DIR="$PWD/inputs/data"
export PUSHT_ARTIFACTS="$PWD/inputs/artifacts"
export WAN_VAE_WEIGHTS="$PWD/inputs/artifacts/wan/Wan2.1_VAE.pth"
D="$PUSHT_DATA_DIR"
A="$PUSHT_ARTIFACTS"
C="$A/checkpoints"
L="$A/labels"
O="$PWD/outputs/world"
```

| File | Contents | Used by |
| --- | --- | --- |
| `$D/frames.npy` and `$D/rows.npz` | Original frame and transition ID order. Frames are single-image Wan FP16 `[N,16,28,28]` latents. Rows supply normalized `relative32_v1` actions, trajectory linkage, flags, split, BC mask, and exact or censored frame coverage. Split 0 trains, split 1 validates, and split 2 stays independent. | All stages |
| `$C/pretrained_teacher.pt` | Original Scale-M visual FM EMA weights at update 10,000 as a raw state dict. The action-conditioning projection is initialized for the PushT adaptation. | Train the base FM teacher |
| `$L/archived_peak_ranks.npz` | Recovered causal train-split coverage rank bounds, with arrays `row,reset_frame,reset_lo,reset_hi,peak_lo,peak_hi`. Exact row and reset frame IDs must match the replay. | All Agent CLS joint stages |
| `$L/heldout_physics.npz` | Sorted frame IDs and exact polygon coverage, with `row_id` and `motion_px` for the student comparison. | Coverage-based selection and student comparison |
| `$L/validation_windows.json` and `$L/student_validation_windows.json` | Window and control selections used for the original 12-window visual panel and 95-window student comparison, respectively. | RGB diagnostics |
| `$D/validation_rgb.npz` | Compact RGB readback when present, with sorted `frame_id` and uint8 `rgb` arrays. The full RGB archives can also be read using `$D/frame_locations.npz` and `$D/sources.json`. | RGB diagnostics |
| `$A/views` | Sorted training `train_frame_ids.npy` and seven `view_*.npy` arrays independently encoded from transformed RGB. Identity uses `frames.npy`. Build with [data preparation](data.md#build-d4-training-views). | Eight-orientation joint training |
| `$WAN_VAE_WEIGHTS` | Frozen official Wan2.1 VAE. An explicit `--vae` option is also available on the consumers below. | View preparation and RGB diagnostics |

Checkpoints and historic training labels are separately distributed artifacts. The original training split contains 164,784 decisions, including 40,037 demonstration actions. Validation contains 15,824 frames across 72 reset seeds and 5,006 demonstration decisions.

## Real-frame inverse dynamics and flow matching

```bash
python -m world.train aux --data "$D" --out "$O/aux"
torchrun --standalone --nproc-per-node=6 -m world.train teacher \
  --data "$D" --init "$C/pretrained_teacher.pt" --aux "$O/aux/aux.pt" \
  --out "$O/base" --batch 72 --resident --epochs 50 --eval-rows 256
```

The auxiliary model learns Huber inverse dynamics from genuinely observed adjacent images, together with a scalar frame coverage head. Coverage uses exact squared error or a one-sided loss for censored successful arrivals, plus the 0.005-weighted threshold term. The original batch-512 AdamW run took 16,100 updates over 50 epochs.

The 12-layer, width-512 PushT FM predicts the adjacent successor under a single ordered action. A separately sampled one-step output receives a 0.1-weighted inverse loss through the frozen real-frame IDM. The model predicts the fourth successor under all four controls with a 0.25-weighted loss and the full minibatch denominator. Six ranks with batch 72 each ran 50 epochs to 19,100 updates. The final `teacher.pt` initializes the joint stage.

## Joint Agent CLS and continuous policy

```bash
torchrun --standalone --nproc-per-node=6 -m agent.phase2 warmup \
  --data "$D" --source "$O/base/teacher.pt" --aux "$O/aux/aux.pt" \
  --peak-ranks "$L/archived_peak_ranks.npz" --rgb-panel "$L/validation_windows.json" \
  --out "$O/warmup"
python -m agent.phase2 initialize --data "$D" \
  --source "$O/warmup/agent.pt" --out "$O/initializers"
torchrun --standalone --nproc-per-node=6 -m agent.phase2 balance \
  --data "$D" --source "$O/warmup/agent.pt" --aux "$O/aux/aux.pt" \
  --actor "$O/initializers/bc.pt" --probe "$O/initializers/coverage_probe.pt" \
  --peak-ranks "$L/archived_peak_ranks.npz" --physics "$L/heldout_physics.npz" \
  --rgb-panel "$L/validation_windows.json" --updates 2000 --out "$O/balance"
torchrun --standalone --nproc-per-node=6 -m agent.phase2 balance \
  --data "$D" --resume "$O/balance/latest.pt" --aux "$O/aux/aux.pt" \
  --peak-ranks "$L/archived_peak_ranks.npz" --physics "$L/heldout_physics.npz" \
  --rgb-panel "$L/validation_windows.json" --updates 3000 --out "$O/balance-continued"
torchrun --standalone --nproc-per-node=7 -m agent.phase2 augment \
  --data "$D" --source "$O/balance-continued/agent.pt" --aux "$O/aux/aux.pt" \
  --peak-ranks "$L/archived_peak_ranks.npz" --physics "$L/heldout_physics.npz" \
  --rgb-panel "$L/validation_windows.json" --cache "$A/views" --out "$O/augment"
```

These stages use one joint loop and preserve stage-specific initialization and selection. The optional `--rgb-panel` adds fixed eight-step RGB diagnostics to the selection metrics.

| Stage | Training | Selection in the reference run |
| --- | --- | --- |
| Categorical warm-up | Train the shared visual trunk, current-frame Agent CLS, and nine-offset categorical BC, reward, and continuation heads. The BC mask uses demonstrations and the reward mask requires a known causal increment. | Stopped at 4,250 and chose 3,250 by held-out action NLL. |
| Continuous initializers | Freeze the selected visual and CLS weights. Fit the 5×768 residual continuous Actor using tanh-Gaussian likelihood over training demonstrations and fit a sigmoid linear coverage probe from training labels. | BC epoch 4, update 628, had the best validation NLL at completed epochs. Coverage uses the fitted training-only LBFGS solution. |
| Coverage balance | Continue FM, reward, and continuation, with shared-trunk gradients from continuous BC and the 21 equal-total-weight coverage strata. The second command restores AdamW, loss normalization, validation history, data progress, and per-rank RNG. | The first segment ended at 2,000. The second stopped at 2,750 and selected cumulative 2,250 by worst-frame validation error. |
| Eight RGB orientations | Initialize from the selected balance weights and loss scales and start a fresh optimizer schedule. Draw one RGB orientation for the complete sequence and transform every control with it. Validate on native orientation. | Stopped at 1,750 and selected update 1,250 by lowest worst-frame error, with continuous BC NLL as a tie-break. |

The image attends only to image tokens. Agent CLS reads their current-frame K/V at each layer. The inverse model is frozen throughout. The shared trunk receives both image and supervised losses. The offset heads and Agent CLS use three times the schedule and the image trunk 0.3 times. The categorical, reward and continuation head implementation is adapted from the [MIT reference at commit 7002eed](https://github.com/vijayabhaskar-ev/dreamer_v4/blob/7002eed45c228bc04a7fc37883333c62bdd58233/heads.py).

## Student distillation and selection

```bash
python -m world.distill profile --data "$D" \
  --teacher "$O/augment/teacher.pt" --aux "$O/aux/aux.pt" --out "$O/dmd-profile"
torchrun --standalone --nproc-per-node=3 -m world.distill train --data "$D" \
  --teacher "$O/augment/teacher.pt" --aux "$O/aux/aux.pt" \
  --fake-ratio 5 --critic-warmup 50 --lr 1e-5 --ema-decay 0.995 \
  --until 1000 --select 500 --out "$O/dmd"
```

Because `corrupt()` trains the flow-matching teacher on $t \in [0.02, 0.98]$, `world.distill` first aligns the 1-step student's $t = 1.0$ query embedding at initialization to the teacher's trained upper support boundary $t = 0.98$. Separate `AdamW` optimizers (`lr = 1e-5`, `betas = (0.0, 0.999)`, `weight_decay = 0.0`) run 50 critic-only warmup updates before generator step 1, followed by five fake-score velocity updates per generator step (`--fake-ratio 5`) on shifted Rectified-Flow timesteps $\tau = \frac{3u}{1 + 2u} \in [0.02, 0.98]$. During the student step, fake-score parameters are frozen and the generator learns purely in latent space from the exact Rectified-Flow $x_0$ displacement $\delta = \tau(v_{\mathrm{real}} - v_{\mathrm{fake}})$, maintaining a `0.995` parameter EMA for validation and export.

Across 95 held-out H8 validation windows, pure two-timescale DMD2 maintains `90/95` (`250`), `91/95` (`500`), and `91/95` (`1,000`) visible T-block centers (`1.74°–1.91°` rotation error, `5.56–5.87 pp` H8 coverage MAE) without pixel decoding, inverse-dynamics losses, or multi-step rollout terms during distillation. The reference PPO inputs (`selected_agent.pt`, `selected_fm.pt`, `selection.json`, and `dmd250.pt`) are distributed as prebuilt weights on ModelScope for exact policy reproduction.

```bash
python -m world.distill compare "$O/augment/agent.pt" \
  --student "$O/dmd/student.pt" --panel "$L/student_validation_windows.json" \
  --physics "$L/heldout_physics.npz" --data "$D" \
  --visual-quality --out "$O/dmd-comparison/student.json"
```

CPU smoke checks cover frozen-module and trainable-module gradients, the one-way Agent CLS K/V invariant, all eight action transforms, and the stage-specific selection rules. The release checks also matched all 95 student panel paths to the historical row, seed, and frame IDs. Full-budget GPU retraining remains unverified in this checkout.

Install the optional perceptual metric with `python -m pip install -e ".[quality]"` before using `--visual-quality`.

## Held-out 32-step rollouts

We sampled 32 different reset seeds without replacement from the 87 eligible seeds in the blind replay split, then sampled one contiguous 32-action window per seed (NumPy PCG64 seed 26120432). We replayed each recorded action prefix from reset. All 1,056 simulator RGB frames matched their archived originals pixel for pixel.

The frozen one-step DMD2 student (`step = 500`) recursively predicts each next latent using the recorded action and one noise draw. Only the initial latent comes from a true observation. Each displayed model frame, including step 0, is decoded independently through the Wan2.1 VAE. The figure shows the first window in sampling order for each of three simulator outcomes: coverage range at most 1 percentage point, net gain at least 5 points, and net loss at least 5 points. The selection uses only simulator coverage.

For every successor step we compare the frozen CLS head on the imagined latent to polygon overlap in the simulator. Each point averages absolute error over all 32 windows, in percentage points. On the clean `5:1` DMD2 student (`--select 500`), the 1–32 pooled MAE is **5.12 pp** (1,024 comparisons), with **2.43 pp** at step 8, **4.26 pp** at step 16, and **11.42 pp** at step 32 (close to the 8-step FM teacher ceiling of **4.55 pp** pooled and **10.75 pp** at step 32; the legacy `dmd250.pt` checkpoint used by the archived RL actors scored `6.41 pp` pooled and `15.11 pp` at step 32). Closed-loop policy evaluation is reported separately in the README.

[Rollout figure](world_model_rollout.png) · [Per-step MAE](../results/world_model_rollout.csv) · [Actions and coverage by window](../results/world_model_trajectories.csv)

## Self-Forcing DMD and SGF+ ablations

`world/bi_model.py` and `world/sfdmd.py` reproduce two-frame bidirectional **SF-DMD** (frozen context encoder $\theta_c$) and role-separated **SGF+** (independent trainable context writer $\theta_c$ and denoiser $\theta_d$) as standalone world-model distillation ablations. All RL experiments in the repository keep the single-frame `DMD2` backbone (`selected_agent.pt` + `dmd250.pt`) so the frozen `Agent CLS` representation stays aligned with $\pi_{\mathrm{BC}}$ and the linear coverage probe.

```bash
# 1. Train 2-frame bidirectional FM teacher p_bi(z_t, z_{t+1} | a_t) warm-started from selected_fm.pt
torchrun --standalone --nproc-per-node=4 -m world.bi_model \
  --data "$D" --init-fm "$C/selected_fm.pt" --aux "$O/aux/aux.pt" \
  --steps 12000 --batch 64 --resident --out "$O/bi-teacher"

# 2a. Windowed 2-frame SF-DMD with frozen context encoder (A0)
torchrun --standalone --nproc-per-node=2 -m world.sfdmd \
  --mode sf_frozen_ctx --nfe 1 --data "$D" \
  --causal-teacher "$C/selected_fm.pt" --bi-teacher "$O/bi-teacher/bi_teacher.pt" \
  --student-init "$C/selected_fm.pt" --aux "$O/aux/aux.pt" \
  --steps 1000 --batch 32 --k-max 31 --student-lr 6e-6 --fake-lr 1e-5 \
  --tau-schedule uniform --resident --out "$O/sf-frozen-ctx"

# 2b. Role-separated SGF+ with decoupled trainable context writer & denoiser (A3)
torchrun --standalone --nproc-per-node=2 -m world.sfdmd \
  --mode sgf_plus --nfe 1 --data "$D" \
  --causal-teacher "$C/selected_fm.pt" --bi-teacher "$O/bi-teacher/bi_teacher.pt" \
  --student-init "$C/selected_fm.pt" --aux "$O/aux/aux.pt" \
  --steps 1000 --batch 32 --k-max 31 --student-lr 6e-6 --fake-lr 1e-5 \
  --tau-schedule uniform --resident --out "$O/sgf-plus"
```

Implementation notes:
- `denoise_nfe` queries `velocity` directly at $t = 0.98$ instead of shifting `time[-1].bias`, avoiding a $t = 0$ context KV shift when weights are shared or initialized from `selected_fm.pt`.
- `generate_sgf_window` isolates the Pass-1 `no_grad` `bfloat16` autocast block from Pass-2 `enable_grad` (`cache_enabled=False`) so cached `Linear` / `Conv3d` weights retain gradients.
- On PushT `ImageDynamics`, context-writing ($t = 0$) and denoising ($t = 0.98$) gradients exhibit persistent negative cosine similarity (`105.1°` in Attention and `96.2°` in FFN at step 0; `97.6°` and `93.8°` mean across 1,000 SGF+ steps; archived in [world_gradient_conflict.csv](../results/world_gradient_conflict.csv)).

![Step-64 decoded RGB comparison on blind 64-step test episodes (trained up to 32 steps)](world_extrapolation64_rgb.png)

[64-step curves & conflict plot](world_sgf_plus.png) · [Distillation & extrapolation CSV](../results/world_distill_ablations.csv) · [Gradient conflict CSV](../results/world_gradient_conflict.csv)
