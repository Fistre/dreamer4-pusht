# Offline CQL control

The CQL policy starts from the same continuous BC Actor as PPO and sees the same state: a frozen 512-dimensional Agent token and the running maximum of predicted coverage. Its supervision comes from real archived transitions. The training reward is the positive increment in true episode peak coverage, including the reset. Of 164,784 training transitions, 164,716 have recoverable gains. The exact gains of 68 successful terminal transitions were censored in the dense source.

## Build frozen features and train

From the repository root, after preparing the archive and selecting the D4 checkpoint, run

```bash
python -m cql.prepare --data inputs/data --joint inputs/artifacts/checkpoints/selected_agent.pt \
  --gains inputs/artifacts/labels/cql_gains.npz --out outputs/cql/features.pt

python -m cql.train --joint inputs/artifacts/checkpoints/selected_agent.pt --data outputs/cql/features.pt \
  --out outputs/cql/selected-recipe --cql-weight 0.1 --bc-kl 0.3 \
  --critic-warmup 10000 --select-on-fixed50 --stop-after-updates 11288
```

The second command reproduces the selected training budget in one run. Development runs paused every 644 Actor updates to evaluate, retaining complete optimizer and RNG state for continuation with `--resume`. The selected Actor is `actor_2889728.pt`; its number counts sampled transitions, with batch size 256. The two critics each use five 768-wide residual layers, LayerNorm, a target-network minimum and Polyak updates of 0.005. During the first 10,000 Q updates the Actor and entropy temperature stay fixed. The next 1,288 updates optimize the Actor with a KL penalty to frozen BC. The CQL(H) conservative term uses ten uniform, ten current-policy and ten successor-policy proposals and corrects for their action densities. Bellman targets use the deterministic-backup variant, with no entropy term.

For an alternative archive with exact per-frame coverage, omitting `--gains` derives gains from contiguous known prefixes. For stored censored or shaped rewards, supply a file with ordered training row IDs (`row`), their true record increments (`reward`), and the SHA-256 of `rows.npz` (`rows_sha256`). The reference bundle contains this compact numeric export from the audited archive.

## Selection and interpretation

Six candidates varied the conservative coefficient, BC anchor, critic warm-up or Bellman horizon. Fixed-50 mean peak coverage selected the training checkpoint. Patience was two successive checks without a one-percentage-point gain over the last substantial improvement, starting with BC. CQL had no imagined or new simulator training transitions. Simulator scores informed development selection. Run the independent evaluation as described in the [policy guide](policy.md), with the CQL Actor passed to `--policy cql`. The [paired 250-episode table](../README.md#results) reports the selected model.
