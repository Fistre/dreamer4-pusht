# Zero-demonstration online expert collection (`expert/`)

All **200,229 offline transitions** (`934` episodes) used to train the generative Dreamer 4 world model and imagination PPO policies in this repository were collected **with zero human demonstrations** on official full-random `gym-pusht==0.1.8` (`224 × 224` RGB, `relative32_v1` control, 300-step horizon).

Before building the generative Wan2.1 + DiT offline pipeline, we explored a **non-generative self-supervised world-model route** in the `CLS` embedding space — implementing a single-level **H-JEPA** objective (`LeWorldModel` forward dynamics + `SIGReg` anti-collapse regularizer + adjacent-frame `IDM`) paired with online off-policy **SAC** and **MBPO**. The behavior and expert policies trained in this stage produced the archived replay buffer and shortest-win BC labels consumed by Stages 1–3.

![Visual prior ablations, full-random PushT online RL curves, and offline replay provenance](expert_collection.png)

---

## 1. Non-generative H-JEPA + SAC / MBPO architecture

| Component | Specification | Implementation |
|---|---|---|
| Environment & control | `gym-pusht==0.1.8` full-random resets (`224 × 224` RGB, 300 steps), `relative32_v1` ($\Delta x, \Delta y \in [-32, +32]$ px) | [`standard_env.py`](../standard_env.py) |
| Visual backbone | Pretrained **DINOv2-S/14** (`384`-d native `CLS`, projected via `384 → 2048 → 256` BatchNorm MLP); matched random-init `ViT-S/14` for scratch ablations | [`expert/jepa.py`](../expert/jepa.py) |
| Self-supervised H-JEPA loss | $\mathcal{L}_{\text{SSL}} = \mathcal{L}_{\text{FDM}} + \mathcal{L}_{\text{IDM}} + 0.09\,\mathcal{L}_{\text{SIGReg}}$ on 12-step same-episode windows (`3` history frames at stride `4`): causal 6-layer `ARPredictor` (`FDM`), adjacent-frame action regression (`IDM`), and Epps-Pulley isotropic Gaussian regularizer (`SIGReg`) | [`expert/jepa.py`](../expert/jepa.py) |
| Warm-up & online SSL clock | `5,000` uniform random steps + `1,800` warm SSL updates (`batch=32`), followed by `1` online SSL update every `64` real steps with equivariant $D_4$ dihedral + $\pm 4$ px shift augmentation (`35%` canonical retention) | [`expert/train.py`](../expert/train.py) |
| Drift-controlled CLS publication | Off-policy RL reads frozen published `256`-d `CLS` features. Every `5K` steps, a stratified `1,024`-frame cosine-similarity probe checks drift; full buffer re-encoding is deferred up to `10K` steps while `mean ≥ 0.99` and `p05 ≥ 0.95` | [`expert/replay.py`](../expert/replay.py) |
| Online reward | Running-peak coverage increment $r_t = \max(0, c_t - m_{t-1}) - 0.001 + \mathbf{1}[c_t > 0.95]$ ($m_0 = c_0$) | [`expert/replay.py`](../expert/replay.py) |
| Actor & ensemble critics | `5 × 768` residual LayerNorm-SiLU MLP actor (tanh-Gaussian, target entropy $-2$) and `5`-head batched residual Q-ensemble (`UTD = 4`, `batch = 256`, random 2-of-5 target minimum, Adam `3e-4`) | [`expert/rl.py`](../expert/rl.py) |
| Deterministic MBPO dynamics | `OneStepWorld` (`2 × 384` LayerNorm-SiLU MLP) predicts 1-step `CLS` residual, gain event/magnitude, and terminal probability with held-out least-squares shrinkage weights; **+ 4-Step FDM Aux** (`FourStepAuxHead`) supervises 4-step `CLS` residuals through the shared `state_norm` and `trunk` | [`expert/rl.py`](../expert/rl.py) |

---

## 2. Finding 1: Dependence on pretrained visual priors and `SIGReg`

To test whether pure self-supervised `H-JEPA` (`FDM + IDM + 0.09 SIGReg`) can learn control-ready representations from scratch without demonstrations, we compared public **DINOv2-S/14** against a **same-architecture random-initialized ViT-S/14** on identical `5,000`-step random trajectories (`1,800` SSL updates) and in `105K`-step online zero-demo SAC ablations (Controlled Near benchmark, 50 fixed evaluation seeds).

### Paired geometric pose probes (`500` random frames + `48` contact frames)

| Backbone & SSL stage | Pusher MAE (`500` rand, px) | Block MAE (`500` rand, px) | Block angle MAE (deg) | Contact relative-distance MAE (`48` contact, px) |
|---|---:|---:|---:|---:|
| `ViT-S` random init (Step 0) | 106.30 | 32.10 | 15.00° | 83.40 |
| `ViT-S` random init + `1.8K` H-JEPA SSL | 102.69 | 23.43 | 9.22° | 78.62 |
| `DINOv2-S` public weights (Step 0) | 36.82 | 16.09 | 4.12° | 28.63 |
| **`DINOv2-S` + `1.8K` H-JEPA SSL** | **10.42** | **8.30** | **4.91°** (`1.74°` contact) | **15.09** |

Without pretrained visual features, pure latent-prediction SSL on `512 × 512` board renderings fails to localize the small circular pusher (`102.7 px` error vs. `10.4 px` with DINOv2 + SSL — a **9.9×** gap).

### Online `105K`-step SAC representation ablations (50 fixed resets)

| Representation configuration | Mean peak coverage | Wins (`>90%`) | Strict wins (`>95%`) | Takeaway |
|---|---:|---:|---:|---|
| `ViT-S` scratch + online H-JEPA (`no_pretrain`) | 45.8% | 0/50 (0.0%) | 0/50 (0.0%) | Fails without pretrained visual prior |
| Frozen `DINOv2-S` (`trunk_locked`, no online SSL) | 52.6% | 1/50 (2.0%) | 0/50 (0.0%) | Raw pretrained `CLS` lacks fine contact geometry |
| `DINOv2-S` + online `FDM + IDM` (`no_sigreg`) | 65.5% | 10/50 (20.0%) | 3/50 (6.0%) | Collapses without `SIGReg` Gaussian regularizer |
| `DINOv2-S` + online `IDM + SIGReg` (`idm_only`) | 66.6% | 9/50 (18.0%) | 3/50 (6.0%) | Forward multi-step prediction is essential |
| **`DINOv2-S` + online H-JEPA (`FDM + IDM + 0.09 SIGReg`)** | **87.1%** | **40/50 (80.0%)** | **35/50 (70.0%)** | Full recipe (`37/50 = 74.0%` on independent 50 seeds) |
| **`DINOv2-S` + online `FDM + 0.09 SIGReg` (`no_idm`)** | **93.4%** | **46/50 (92.0%)** | **37/50 (74.0%)** | Strongest near-field variant on clean PushT |

---

## 3. Finding 2: Deterministic FDM accuracy governs MBPO's gain over SAC

On the full-random `gym-pusht==0.1.8` zero-demo benchmark, all four arms shared the exact same `DINOv2-S + online H-JEPA` representation pipeline, `5,000`-step random warm-up, and `5 × 768` SAC backbone. A run passed the official gate upon achieving **≥ 35/50 (70%) strict `>95%` wins** on two consecutive fixed-50 evaluations (`5K` steps apart) **and** on a fresh independent-50 evaluation.

| Online RL recipe | Latent FDM MSE reduction (vs. copy-`CLS`) | Fixed-50 strict wins at `270K` | Steps & wall-clock to pass gate | Independent-50 strict wins (`>95%`) at gate |
|---|---:|---:|---:|---:|
| Pure model-free `SAC` | — | 23/50 (`@300K`, 56.0% peak) | `365K` · 261.4 min | 39/50 (78.0%) · 80.9% peak |
| `1-Step MBPO` (`1`-step FDM supervision only) | 48.3% (1-step) | 22/50 (44.0%, 75.1% peak) | `360K` · 259.0 min | 45/50 (90.0%) · 92.2% peak |
| `4-Action Chunk MBPO` (`4`-step open-loop chunks) | 69.9% (4-step) | 31/50 (62.0%, 94.5% peak) | `465K` · 287.6 min | 42/50 (84.0%) · 86.8% peak |
| **`1-Step MBPO + 4-Step FDM Aux` (`mbpo_wm4_aux`)** | **52.3% (1-step) / 71.1% (4-step)** | **41/50 (82.0%, +38 pp vs. 1-step)** | **`270K` · 173.9 min** | **46/50 (92.0%) · 92.0% peak** |
| *Oracle anchor: `11D` exact-state MBPO vs. REDQ* | *Exact physics state* | *`50/50` at `250K` (`48/50` at `150K`)* | *`150K` vs. `400K` REDQ (`2.7×`)* | *50/50 (100.0%)* |

Key takeaways:
1. **Naive 1-step deterministic FDM yields almost zero speedup over model-free SAC (`360K` vs. `365K` steps).** With 1-step supervision alone, counterfactual latent transitions remain noisy (`48.3%` relative MSE reduction), giving `22/50` at `270K`.
2. **4-step multi-step FDM supervision unlocks MBPO sample efficiency.** Supervising 4-step real-window `CLS` residuals through the shared `OneStepWorld` trunk (`grad L2 norm = 0.156` at `270K`, zero gradient into detached cached features) drives held-out 4-step `CLS` MSE down to **`0.00515`** vs. **`0.01783`** copy-current (`-71.1%`) and **`0.03547`** shuffled-action. At `270K` steps, fixed-50 strict wins jump by **+38 percentage points** (`95%` bootstrap CI `[+22, +54]` pp), passing the full-random gate **90K–95K steps (`25%–26%`) and ~85 minutes (`33%`) earlier** than both 1-step MBPO and model-free SAC.

---

## 4. Provenance of the 200,229-transition offline replay

The fixed offline dataset documented in [`docs/data.md`](data.md) combines random warm-up episodes with trajectories recorded across these zero-demonstration online runs:

| Source archive | Transitions | Share | Origin |
|---|---:|---:|---|
| `rgb/warm.npy` | 5,000 | 2.5% | Initial uniform random `relative32_v1` warm-up (`seed = 125011`) |
| `rgb/dense.bin` | 150,173 | 75.0% | Online `DINOv2-S + H-JEPA + SAC` FIFO interaction buffer |
| `rgb/peak_sac.bin` | 24,703 | 12.3% | Online pure `SAC` behavior policy trajectories |
| `rgb/mbpo.bin` | 13,617 | 6.8% | Online `1-Step` / `4-Action` `MBPO` trajectories |
| `rgb/mbpo_aux.bin` | 6,736 | 3.4% | Online `1-Step MBPO + 4-Step FDM Aux` expert trajectories |
| **Total** | **200,229** | **100.0%** | **934 episodes (`684` distinct winning seeds, `0` human demonstrations)** |

For behavior cloning (`agent.phase2`) and `KL` anchoring (`agent.ppo`), `data.prepare_episodes` selects the **shortest successful trajectory per numeric reset seed** within each deterministic `80 / 10 / 10` (`train / validation / blind`) split (`40,037 / 5,006 / 5,083` BC transitions).

---

## 5. Train an online expert and export episodes for Dreamer 4

Run the recommended `mbpo_wm4_aux` zero-demonstration recipe and export collected episodes directly in the [`docs/data.md`](data.md) format (`rgb.npy`, `signals.npz`, `export.json`):

```bash
SDL_VIDEODRIVER=dummy python -m expert.train \
  --recipe mbpo_wm4_aux \
  --backbone dinov2 \
  --steps 270000 \
  --out runs/expert_mbpo_wm4 \
  --export-dir runs/expert_mbpo_wm4/export
```

Available ablations:
- `--recipe sac`: pure model-free SAC on published H-JEPA `CLS` embeddings.
- `--recipe mbpo_1step`: 1-step MBPO without 4-step auxiliary FDM supervision.
- `--backbone scratch`: random-initialized `ViT-S/14` without DINOv2 pretraining.

Feed the exported `export.json` directly into Stage 1 of the offline Dreamer 4 pipeline:

```bash
python -m data.prepare_episodes --episodes runs/expert_mbpo_wm4/export/export.json
python -m data.encode_frames --device cuda:0
python -m data.encode_frames --merge
python -m data.targets --peak-ranks inputs/artifacts/labels/archived_peak_ranks.npz
```

Regenerate [`docs/expert_collection.png`](expert_collection.png) and run the CPU unit tests:

```bash
python results/plot_expert.py
python -m pytest -q expert/test_expert.py
```
