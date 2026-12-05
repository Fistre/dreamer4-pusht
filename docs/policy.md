# Imagination PPO and official PushT evaluation

The D4 Agent checkpoint at update 1,250 contains the frozen visual teacher, coverage head, and continuous behavior-cloning actor. The PPO trainer (`agent.ppo`) starts from that actor and uses the 1-step DMD student at update 250. Policy optimization consumes only archived starting states and imagined transitions, with zero online simulator interaction.

| Setting | Default bootstrapped PPO recipe (`agent.ppo`) |
|---|---|
| Effective transitions | 10,000,000 for horizon sweeps (`H ∈ {1, 4, 8, 16, 32}`); 25,000,000 for flagship `H=8` |
| Rollout | `N` CUDA ranks (`target_starts = 5376 // H`, up to 192 concurrent lanes per micro-batch), default `H = 8` |
| Actor input | 512-dimensional current-image `Agent CLS` and one running maximum of predicted coverage, including the current frame |
| Critic input | Actor input plus episode decisions remaining divided by 300 (`remaining / 300`) |
| Reward & bootstrap | Positive increment over the previous episode record in predicted coverage; terminates imagined trajectory at predicted post-step coverage `> 0.95` or episode timeout. Live window boundaries bootstrap $V_\phi(s_H, \tau_H)$ with $\mathrm{GAE}(\gamma=0.99, \lambda=0.95)$ (`--no-bootstrap` recovers undiscounted finite-window Monte Carlo) |
| Actor and critic | 5×768 residual continuous actor, initialized with the extra record input at zero. Separate 3×512 LayerNorm-SiLU value network |
| PPO | 3 epochs, global minibatch 1,024, ratio clip 0.2, target old-to-new KL 0.015, actor Adam at `1e-5`, value Adam at `1e-4` |
| BC regularization | Reverse KL from the current policy to frozen BC with coefficient 0.3. Rollout standard deviation is half the frozen BC scale, with the original log-scale clamps |
| Validation | 1,024 fixed archived starts, every 50,000 effective transitions. Deterministic action readout with a fixed world-noise tape |

## Inputs

Extract the inference-weight and training-input bundles into a common directory. The PPO training input comprises `data/frames.npy` (`[201163,16,28,28]`, float16), `data/rows.npz` (200,229 archived transitions), the D4 weights under `artifacts/checkpoints/` and two recovered label files under `artifacts/labels/`. The training pool has 85,469 certified starts, drawn uniformly with replacement prior to the first recorded post-action crossing of 60% true coverage. Real evaluations require `selected_agent.pt`, the Wan2.1 VAE, and the chosen actor snapshot.

| File relative to the input root | SHA-256 |
|---|---|
| `data/frames.npy` | `2aee3742e4129122b2d4099d7edff1310f9475b6b689e314516ec01981cc9389` |
| `data/rows.npz` | `fb059e3b76210d1ba467a36d8a56c1e4293ff8592f98e8ccc4c9e2257eb38ea3` |
| `artifacts/labels/archived_peak_ranks.npz` | `6903cc8ab65b648c5887d1458bd0a5170ef90d547e3067ec598f427b19ee6c5b` |
| `artifacts/labels/archived_peak_ranks_validation.npz` | `26e027b4d6640521e30a77cc61f678b187c4513f30401237b10fb03489b675f4` |
| `artifacts/checkpoints/selected_agent.pt` | `f4452517eff17a9b95eecade341e8591532272b593a7b60fb72d2e2b4db7fcf6` |
| `artifacts/checkpoints/selected_fm.pt` | `d085f6bf1ea76c50610ca0d795c30db1f38ff7c57251f5e05e32854bfe26b815` |
| `artifacts/checkpoints/dmd250.pt` | `b17c998331ad38b748c66dad0dc780c2207f0973d519915e413b401353e4902a` |
| `artifacts/checkpoints/selection.json` | `10eed01b6c8caf545741fe17213e728833beec59feba009bb46bf383a0bd1d00` |
| `artifacts/checkpoints/ppo25m.pt` (`PPO H8`, 25M) | `9b403f2777c40f76a553ecf99afb344231e1859dc95c03031731307bbb546b9c` |
| `artifacts/checkpoints/ppo_h1_10m.pt` | `7105afcec935d5c71cb117a2666312c9b00cd2c0581b6b80e233dbd0610b54f7` |
| `artifacts/checkpoints/ppo_h4_10m.pt` | `1e9550a70fb384866ca55fa2ffe9da5c1a489b1dc215bf73b06cb26f41e57dbd` |
| `artifacts/checkpoints/ppo_h8_10m.pt` | `9a3be8d9e7a9687a81d0a8150a904a1dfa1b2561c8f23d7901758008532202e3` |
| `artifacts/checkpoints/ppo_h16_10m.pt` | `55a750f6c594252e6801dbdd128ac522ef96c6c1933b268616c0a10fa2d692a4` |
| `artifacts/checkpoints/ppo_h32_10m.pt` | `36ec9f09ccf5fee3c080c36cc59d55d1961af52e70fa7cc2178ec7f930fdf0ce` |
| `artifacts/checkpoints/cql.pt` | `5a92f478e446ae61f6c1e55f29919c56934284dea6dd570bc8617f37e7606cb2` |
| `wan/Wan2.1_VAE.pth` | `38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981` |

## Train or resume

From the repository root and inside the project environment, point `INPUT` at the extracted bundles. Run a single-GPU profile and a cold resume from its first boundary:

```bash
INPUT=inputs
PPO=agent.ppo
CUDA_VISIBLE_DEVICES=0 python -m "$PPO" profile --input "$INPUT" --out outputs/ppo-profile
CUDA_VISIBLE_DEVICES=0 python -m "$PPO" profile --input "$INPUT" --out outputs/ppo-profile-resumed \
  --resume outputs/ppo-profile/recovery_0000032.pt
```

Launch multi-GPU bootstrapped imagination PPO across any horizon $H \in \{1, 4, 8, 16, 32\}$:

```bash
# Default H=8 up to 10M steps (or omit --budget for the 25M default)
python -m torch.distributed.run --standalone --nproc-per-node=8 -m "$PPO" \
  train --horizon 8 --budget 10000000 --input "$INPUT" --out outputs/ppo_h8_10m

# Resume from latest.pt to a larger cumulative budget
python -m torch.distributed.run --standalone --nproc-per-node=8 -m "$PPO" \
  train --horizon 8 --budget 25000000 --input "$INPUT" --out outputs/ppo_h8_10m \
  --resume outputs/ppo_h8_10m/latest.pt
```

Each validation boundary writes `latest.pt`. Every million transitions and at the final budget, the trainer writes `actor_<steps>.pt` for evaluation and `recovery_<steps>.pt` for training resume. Pass `--no-bootstrap --gamma 1.0 --gae-lambda 1.0` to run the undiscounted finite-window Monte Carlo ablation without terminal value bootstrapping.

## Legacy finite-window ablations (`agent.imagination`)

`agent.imagination` preserves the historical single-learner, zero-bootstrap Monte Carlo implementation (`h4`, `h8`, `h16`, `h32`, `h8_ema`, `warmup`, and continuous `pmpo`) used as the no-bootstrap comparison baselines in `results/independent250.csv` and `docs/bootstrap_ablation.png`.

```bash
INPUT=inputs
CUDA_VISIBLE_DEVICES=0 python -m agent.imagination profile h8 --input "$INPUT" --out outputs/mc-h8-profile
CUDA_VISIBLE_DEVICES=0,1 python -m agent.imagination train pmpo --rollout-devices 2 \
  --input "$INPUT" --out outputs/pmpo
```

## Evaluate on real official resets

`gym-pusht==0.1.8` supplies the full random reset, dense reward, and 300-action limit (`relative32_v1`). The development panel (`--panel fixed`) has 50 seeds starting at `41000000`, and the independent benchmark (`--panel independent`) has 250 seeds starting at `42600000`.

Because imagined trajectories terminate when the frozen linear coverage probe predicts $\hat c > 0.95$ (which carries `~2–3 pp` error near goal alignment), real trajectories frequently stop around `92%–94.9%` geometric coverage. Reporting episodes with `peak_coverage > 0.90` avoids this probe-boundary distortion while `evaluate.py` also records strict `>0.95` termination in `fixed.json` and `independent.json`.

```bash
EVAL=agent.evaluate
python -m "$EVAL" evaluate --input "$INPUT" --policy bc --out outputs/real-bc --gpus 0
python -m "$EVAL" evaluate --input "$INPUT" --policy ppo \
  --checkpoint "$INPUT/artifacts/checkpoints/ppo25m.pt" --out outputs/real-ppo --gpus 0
python -m "$EVAL" evaluate --input "$INPUT" --policy cql \
  --checkpoint "$INPUT/artifacts/checkpoints/cql.pt" --out outputs/real-cql --gpus 0
python -m "$EVAL" compare outputs/real-ppo/independent.json outputs/real-bc/independent.json \
  --out outputs/ppo-vs-bc-independent.json
```

## Verification

Run the CPU checks with `python -m unittest discover -s agent -t .` (or `python -m pytest -q`). `agent/test_policy.py` verifies both the finite-window baseline and window-boundary value bootstrapping (`H=1` TD(0) and multi-step `GAE`), actor checkpoint loading (`selected_agent.pt`, `ppo25m.pt`, `cql.pt`), and frozen BC scale invariance.
