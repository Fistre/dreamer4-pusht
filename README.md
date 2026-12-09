# dreamer4-pusht

A Dreamer 4-style offline visual world model and value-bootstrapped imagination PPO on **PushT**, trained purely from archived episodes with **zero online simulator interaction** during RL.

Given a single RGB frame and continuous action, a 12-layer DiT distilled via **two-timescale DMD2** predicts the next **Wan2.1 VAE** latent in one forward pass. With **window-boundary value bootstrapping and $\mathrm{GAE}(\gamma=0.99,\lambda=0.95)$**, short-horizon imagination (`H=8`) reaches **165/250 (66.0%)** wins (`>90%` coverage) within **10M** imagined steps and **200/250 (80.0%)** at **25M** steps (**91.90% peak**, **86.77% final**) — compared with **65/250 (26.0%)** for BC and **73/250 (29.2%)** for offline CQL.

![Horizon scaling across 0–10M steps and 250 independent paired PushT resets](docs/hero_results.png)

## Key findings

- **Short-horizon imagination + value bootstrapping outperforms BC and offline RL.** On 250 identical PushT openings, offline CQL barely moves beyond BC (`73/250` vs. `65/250` at `>90%` coverage), whereas value-bootstrapped imagination PPO inside the frozen 1-step world model lifts `10M`-step wins to **147/250 (`H4`)**, **165/250 (`H8`)**, and **177/250 (`H16`)**, reaching **200/250 (80.0%)** at `25M` steps (`H8`).
- **Closed-loop RL needs value bootstrapping and short multi-step branching — not long open-loop world-model stability.** Sweeping $H \in \{1, 4, 8, 16, 32\}$ at an equal `10M` budget reveals a clear trade-off:
  - **`H=1` (1-step Dyna)** stalls near BC (`41/250` wins, `71.86%` peak): starting every 1-step rollout from an archived frame $s_0$ means $V_\phi$ never receives supervision on off-manifold successor states $s_1$, and the actor never practices multi-step corrective trajectories.
  - **`H=4` to `H=16`** already reach high real-environment performance (`87.6%–88.8%` peak coverage at `10M`), showing that 4–8 accurate steps of closed-loop branching combined with $V_\phi(s_H)$ bootstrapping are enough to propagate long-term return.
  - **`H=32`** drops back down (`123/250` wins, `85.02%` peak, `74.30%` final) as open-loop world-model error compounds (`11.42 pp` MAE by step 32; `15.11 pp` on the archived `dmd250.pt` student).
- **Why `>90%` coverage is a cleaner success threshold than strict `>95%`.** Imagined rollouts terminate when the frozen linear coverage probe predicts $\hat c > 0.95$; because the probe carries `~2–3 pp` error near goal alignment, policies often stop pushing at `92%–94.9%` true geometric coverage. Measuring `peak > 90%` avoids this boundary artifact (strict `>95%` counts remain archived in `results/independent250.csv` and `results/summarize.py`).

## Value bootstrapping vs. finite-window Monte Carlo

![Comparison of PPO with window-boundary value bootstrapping + GAE (10M) against undiscounted finite-window Monte Carlo without bootstrap (18M)](docs/bootstrap_ablation.png)

Without terminal value bootstrapping (`horizon_bootstrap=False`, undiscounted window return), truncating the imagination window starves short horizons of future credit: `H4` collapses below BC (`30/250 = 12.0%` at `18M`) and `H8` stalls at `77/250 (30.8%)`, forcing reliance on `H16/H32` where world-model drift grows. Bootstrapping $V_\phi(s_H, \tau_H)$ at live window boundaries with $\mathrm{GAE}(\gamma=0.99, \lambda=0.95)$ and episode-remaining time conditioning ($\tau / 300$) lifts `250`-reset `>90%` wins at `10M` steps by **+46.8 pp** at `H4`, **+35.2 pp** at `H8`, and **+20.0 pp** at `H16` over `18M`-step no-bootstrap baselines.

## Method

![Latent imagination rollout and value-bootstrapped PPO architecture](docs/architecture.png)

<sub><i>Latent rollout schematic adapted from <a href="https://dino-wm.github.io/">DINO-WM</a> (<a href="https://arxiv.org/abs/2411.04983">Zhou et al., 2024</a>); standalone LaTeX/TikZ source: <a href="docs/architecture.tex">docs/architecture.tex</a>.</i></sub>

![Five-stage offline training route: Wan2.1 latents, flow-matching teacher, Agent CLS fine-tuning, DMD2 distillation to a 1-step world model, and bootstrapped imagination PPO](docs/pipeline.png)

0. **Zero-demo online behavior & expert collection (`expert/`).** No human demonstrations are used anywhere in the pipeline. The `200,229`-transition offline replay (`934` episodes) is collected from scratch on full-random PushT by training a non-generative **H-JEPA** (`LeWorldModel + IDM + SIGReg`) representation online over **DINOv2-S** `CLS` embeddings alongside off-policy **SAC** and **MBPO + 4-step FDM auxiliary supervision** ([details and ablations](docs/expert-collection.md)).
1. **Offline visual world model (`world/`).** Each $224\times 224$ RGB frame is encoded by the frozen single-frame **Wan2.1 VAE** ($z_t \in \mathbb{R}^{16\times 28\times 28}$, 196 visual tokens). A 12-layer action-conditioned DiT ($d=512$, 3D RoPE) is trained via Flow Matching on archived transitions.
2. **One-way Agent CLS & 1-step distillation (`agent/phase2.py`, `world/distill.py`).** Following Dreamer 4, a learnable `Agent CLS` token attends to visual tokens with a strict one-way mask (visual tokens never attend back to `Agent CLS`, preventing causal confusion). Its 512-d readout jointly trains the continuous BC prior $\pi_{\mathrm{BC}}$ (5×768 residual MLP) and linear sigmoid coverage head $\hat{c}_t$ alongside FM fine-tuning. **Two-timescale Rectified-Flow DMD2** (`5:1` fake-score to generator updates in latent $x_0$ space) then distills the fine-tuned teacher into a **1-step** dynamics student for fast rollouts.
3. **Closed-loop offline imagination RL (`agent/ppo.py`, `agent/rollout.py`).** All world-model, `Agent CLS`, coverage, and BC prior weights are frozen. Starting from archived latents $z_0$, the policy rolls out $H \in \{1, 4, 8, 16, 32\}$ steps inside the 1-step world model, receiving intrinsic reward $\Delta\hat{c}_{\max}$ (running peak coverage gain). Live rollouts bootstrap $V_\phi(s_H, \tau_H)$ at the window boundary using $\mathrm{GAE}(\gamma=0.99, \lambda=0.95)$ (with `--no-bootstrap` preserving the finite-window Monte Carlo ablation), regularized by reverse-KL anchoring $\beta\,\mathrm{KL}(\pi_\theta \,\|\, \pi_{\mathrm{BC}})$.

## World-model rollouts

![Step-by-step 32-step open-loop world-model imagination rollout vs simulator RGB on three held-out PushT trajectories](docs/world_model_rollout.gif)

![Simulator RGB and decoded one-step DMD2 rollouts at steps 0, 4, 8, 16 and 32, with coverage error on held-out trajectories](docs/world_model_rollout.png)

For each seed, both rows start from the same observation and follow the same recorded actions. Across 32 held-out windows, open-loop coverage MAE of the 1-step DMD2 student grows from **2.43 pp at step 8** to **4.26 pp at step 16** and **11.42 pp at step 32** (`5.12 pp` pooled over steps 1–32) — matching why short bootstrapped horizons (`H=4–16`) avoid the late-horizon degradation seen at `H=32`. [Sampling protocol and per-step measurements](docs/world-model.md#held-out-32-step-rollouts)

### World-model distillation ablations: SF-DMD & SGF+ (`world/bi_model.py`, `world/sfdmd.py`)

We also reproduce two-frame bidirectional **SF-DMD** (frozen context encoder) and role-separated **SGF+** (independent trainable context writer $\theta_c$ and denoiser $\theta_d$ with Pass-2 KV gradients, decoupling the measured `97.6°–105.1°` Attention / `93.8°–96.2°` FFN role-gradient conflict) on the 1-step PushT world model (`k_max = 31` training rollouts, evaluated out to `64` blind steps). All closed-loop RL experiments in this repository uniformly use the single-frame `DMD2` backbone above (`selected_agent.pt` + `dmd250.pt`).

![64-step blind autoregressive world-model rollout comparing Simulator GT, TF-DMD2, FM Teacher, SF-DMD, SGF+, and GT-FM Anchored SGF+](docs/world_rollout_64step.gif)

![64-step blind extrapolation and role-gradient conflict for TF DMD2, 8-NFE FM teacher, Bi SF-DMD, and Bi SGF+](docs/world_sgf_plus.png)

| World model (`1-NFE` unless noted) | H8 intact (`/95`) | 32-step intact (`/32`) | 32-step Mask IoU | 32-step T-center (`px`) | 64-step intact (`/64`) | 64-step Mask IoU | 64-step T-center (`px`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-frame TF DMD2 (`s500`) | 91/95 | 15/32 | 0.314 | 15.64 | 14/64 | 0.164 | 29.66 |
| FM Teacher (`8-NFE`) | 95/95 | 29/32 | 0.466 | 12.80 | 36/64 | 0.333 | 21.45 |
| Bi SF-DMD · frozen $\theta_c$ (`s750`) | 95/95 | 30/32 | 0.472 | 11.35 | 61/64 | 0.453 | 14.73 |
| Bi SGF+ · trainable $\theta_c, \theta_d$ (`s500`) | 95/95 | **32/32** | 0.480 | 11.94 | 60/64 | 0.441 | 15.15 |
| Bi SGF+ · trainable $\theta_c, \theta_d$ (`s750`) | 95/95 | 31/32 | **0.488** | 11.50 | 63/64 | 0.440 | 16.19 |
| Bi SGF+ · trainable $\theta_c, \theta_d$ (`s1000`) | 95/95 | 31/32 | 0.463 | 13.09 | **64/64** | 0.443 | 17.01 |

*Commands, decoded step-64 frames, and archived CSVs: [docs/world-model.md#self-forcing-dmd-and-sgf-ablations](docs/world-model.md#self-forcing-dmd-and-sgf-ablations) · [docs/world_extrapolation64_rgb.png](docs/world_extrapolation64_rgb.png) · [results/world_distill_ablations.csv](results/world_distill_ablations.csv).*

## Independent evaluation (250 paired resets)

All policies are evaluated deterministically (`tanh(mu)`) on the exact same 250 independent `gym-pusht==0.1.8` openings (reset RGB verified via SHA-256). Wins report episodes reaching post-action geometric coverage strictly above **90%** within 300 steps (with strict `>95%` counts also recorded in `results/independent250.csv`). Brackets report paired 95% bootstrap confidence intervals (20,000 draws) relative to BC, in percentage points.

| Policy | Budget | Mean peak | $\Delta$ peak vs BC [95% CI] | Mean final | $\Delta$ final vs BC [95% CI] | Wins (`>90%`) |
|---|---:|---:|---:|---:|---:|---:|
| BC | — | 75.87% | — | 59.84% | — | 65/250 (26.0%) |
| CQL (offline RL) | — | 76.98% | +1.11 [−1.62, +3.88] | 64.63% | +4.79 [−1.13, +10.74] | 73/250 (29.2%) |
| **PPO + Bootstrap + GAE** | | | | | | |
| PPO H1 | 10M | 71.86% | −4.01 [−7.10, −0.92] | 62.29% | +2.45 [−2.95, +7.83] | 41/250 (16.4%) |
| PPO H4 | 10M | 87.62% | +11.75 [+8.97, +14.60] | 75.92% | +16.08 [+10.65, +21.48] | 147/250 (58.8%) |
| **PPO H8** | **10M** | **88.25%** | **+12.39 [+9.46, +15.44]** | **80.80%** | **+20.96 [+15.56, +26.41]** | **165/250 (66.0%)** |
| PPO H16 | 10M | 88.76% | +12.89 [+9.99, +15.92] | 81.67% | +21.84 [+16.67, +26.97] | 177/250 (70.8%) |
| PPO H32 | 10M | 85.02% | +9.15 [+5.94, +12.49] | 74.30% | +14.46 [+8.53, +20.40] | 123/250 (49.2%) |
| **PPO H8 (25M)** | **25M** | **91.90%** | **+16.03 [+13.30, +18.92]** | **86.77%** | **+26.94 [+22.20, +31.71]** | **200/250 (80.0%)** |
| **No-Bootstrap MC Ablations** | | | | | | |
| PPO H4 (no bootstrap) | 18M | 70.12% | −5.74 [−8.72, −2.77] | 50.79% | −9.05 [−14.92, −3.27] | 30/250 (12.0%) |
| PPO H8 (no bootstrap) | 18M | 78.97% | +3.11 [+0.09, +6.16] | 67.12% | +7.28 [+1.25, +13.20] | 77/250 (30.8%) |
| PPO H16 (no bootstrap) | 18M | 82.93% | +7.06 [+4.22, +9.97] | 74.82% | +14.98 [+9.36, +20.58] | 127/250 (50.8%) |
| PPO H32 (no bootstrap) | 18M | 85.54% | +9.67 [+6.96, +12.49] | 77.93% | +18.09 [+12.93, +23.32] | 112/250 (44.8%) |
| PMPO H8 (no bootstrap) | 30M | 79.29% | +3.42 [+0.59, +6.38] | 67.02% | +7.18 [+1.67, +12.65] | 61/250 (24.4%) |

*One training seed per configuration; paired intervals capture variation across the 250 independent openings relative to BC. Additional diagnostic plots: [3-metric horizon curves](docs/horizon_fixed50.png) · [Bootstrap ablation](docs/bootstrap_ablation.png) · [Peak curves](docs/peak_fixed50.png) · [Final curves](docs/final_fixed50.png) · [Imagined reward by horizon](docs/imagined_reward.png) · [H8 0–25M curve](docs/training_curve.png).*

## Matched policy rollouts

Synchronized replays of `BC`, `CQL`, and **value-bootstrapped + GAE** imagination PPO (`H4 10M`, `H8 10M`, `H16 10M`, and flagship `H8 25M`) on identical simulator resets (finished episodes hold their final frame; [details and replay command](docs/policy-comparisons.md)):

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/compare_42600218.gif" width="360" alt="Value-bootstrapped PPO policies vs BC and CQL evaluated on identical opening 42600218"><br>
      <sub><b>Seed 42600218</b> · Bootstrapped <code>PPO H4 (10M)</code> reaches <code>97.9%</code> goal in 57 steps; <code>H16 (10M)</code> &amp; <code>H8 (25M)</code> reach <code>94.9%</code> / <code>93.6%</code>.</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/compare_42600215.gif" width="360" alt="Value-bootstrapped PPO policies vs BC and CQL evaluated on identical opening 42600215"><br>
      <sub><b>Seed 42600215</b> · Bootstrapped <code>PPO H16 (10M)</code> (37 steps, <code>96.2%</code>) &amp; <code>PPO H8 (25M)</code> (40 steps, <code>95.1%</code>) solve the reset.</sub>
    </td>
  </tr>
</table>

<details>
  <summary>Single-policy rollout · Flagship PPO H8 + Bootstrap + GAE (25M) · Seed 42600005</summary>
  <p><img src="docs/rollout.gif" width="250" alt="Value-bootstrapped PPO H8 (25M) pushing the T-block to its target on seed 42600005"><br>
  Reaches <b>96.21%</b> coverage in 127 steps from 0.0% initial overlap on an independent opening where BC (41.94%) and CQL (35.27%) fail.</p>
</details>

## Non-generative online expert collection (`expert/`)

![Visual prior ablations, full-random PushT online RL curves, and 200,229-transition offline replay provenance](docs/expert_collection.png)

To collect the offline replay without human demonstrations — and compare non-generative latent prediction against Dreamer 4's generative world model — Stage 0 trains a self-supervised **H-JEPA** (`FDM + IDM + 0.09 SIGReg`) online on `256`-d projected `CLS` embeddings with **SAC / MBPO** ([full tables and CLI guide](docs/expert-collection.md)):
- **Strong dependence on pretrained visual priors:** Replacing **DINOv2-S** with a matched random-init `ViT-S` degrades pusher localization MAE from **`10.4 px` to `102.7 px`** after `1.8K` SSL updates and drops `105K`-step online SAC wins from **`35/50 (70%)` to `0/50 (0%)`** (freezing DINOv2 also stalls at `0/50`, and removing `SIGReg` collapses to `3/50`).
- **Deterministic multi-step FDM accuracy governs MBPO's gain over SAC:** On full-random PushT, 1-step MBPO (`360K` steps to pass gate) barely beats model-free SAC (`365K`), whereas adding **4-step real-window FDM auxiliary supervision** reduces held-out 4-step `CLS` MSE by **`71.1%`**, lifts `270K` fixed-50 wins from `22/50` to **`41/50 (+38 pp)`**, and passes the gate at **`270K` steps** (`46/50 = 92.0%` on 50 independent resets).

## Verify archived results & figures

Recompute every paired table statistic, replay archived trajectories in `gym-pusht`, run CPU unit tests, and regenerate the README and ablation figures without downloading training data:

```bash
python -m pip install -e '.[test,plots]'
python results/summarize.py
SDL_VIDEODRIVER=dummy python examples/replay.py
python -m pytest -q
python results/plot_readme.py
python results/plot_ablations.py
python results/plot_expert.py
python results/plot_world_ablations.py
```

To download published ModelScope checkpoints and run real simulator evaluations or full offline training, see [docs/artifacts.md](docs/artifacts.md) and [docs/policy.md](docs/policy.md).

## Training guides & artifacts

| Stage | Guide |
|---|---|
| Zero-demo online H-JEPA + SAC / MBPO expert collection | [docs/expert-collection.md](docs/expert-collection.md) |
| Offline episodes, Wan2.1 VAE latents, targets & views | [docs/data.md](docs/data.md) |
| FM teacher, one-way Agent CLS, DMD2 & SF-DMD / SGF+ ablations | [docs/world-model.md](docs/world-model.md) |
| Value-bootstrapped imagination PPO, ablations & 250-reset evaluation | [docs/policy.md](docs/policy.md) |
| Offline CQL baseline | [docs/cql.md](docs/cql.md) |

- **Weights & Data:** [ModelScope weights](https://modelscope.cn/models/fistre/dreamer4-pusht) · [ModelScope dataset](https://modelscope.cn/datasets/fistre/dreamer4-pusht-data) · [Artifact setup](docs/artifacts.md)
- **Raw CSVs & Notices:** [independent250.csv](results/independent250.csv) · [fixed50.csv](results/fixed50.csv) · [imagined_reward.csv](results/imagined_reward.csv) · [expert_curves.csv](results/expert_curves.csv) · [expert_ablations.csv](results/expert_ablations.csv) · [world_distill_ablations.csv](results/world_distill_ablations.csv) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
