# Matched policy rollouts

Each replay shows six policies (`BC`, `CQL`, and value-bootstrapped + GAE imagination PPO: `H4 (10M)`, `H8 (10M)`, `H16 (10M)`, and flagship `H8 (25M)`) on one official 300-step PushT reset. The labels report current geometric coverage and the highest post-action coverage so far. Each policy executes one deterministic action per observation. Playback advances three simulator steps per frame. A successful or timed-out panel holds its last observation while other policies continue.

## Paired opening 42600218 · Short-horizon `H4 (10M)` reaches goal in 57 steps

![BC, CQL, PPO H4 (10M), PPO H8 (10M), PPO H16 (10M) and PPO H8 (25M) on seed 42600218](compare_42600218.gif)

## Paired opening 42600215 · `H16 (10M)` & flagship `H8 (25M)` reach goal in 37–40 steps

![BC, CQL, PPO H4 (10M), PPO H8 (10M), PPO H16 (10M) and PPO H8 (25M) on seed 42600215](compare_42600215.gif)

All four PPO panels use **window-boundary value bootstrapping $V_\phi(s_H, \tau_H)$ and $\mathrm{GAE}(\gamma=0.99, \lambda=0.95)$** (`10M` imagined steps for `H4`, `H8`, `H16`, and `25M` imagined steps for flagship `PPO H8 (25M)`), replacing the earlier `18M` no-bootstrap Monte Carlo checkpoints. On seed `42600218` (where `BC` stalls at `79.62%` and `CQL` drops to `14.48%` final), `PPO H4 (10M)` reaches goal at step `57` with `97.89%` coverage, while `PPO H16 (10M)` (`94.90%` peak) and `PPO H8 (25M)` (`93.56%` peak) both exceed the `90%` win threshold. On seed `42600215` (where `BC` peaks at `84.17%` and `CQL` at `79.67%`), `PPO H16 (10M)` succeeds at step `37` (`96.21%`), `PPO H8 (25M)` succeeds at step `40` (`95.05%`), and `PPO H4 (10M)` reaches `92.49%` peak coverage. The 250-opening table in the main README gives the full aggregate paired comparison.

Regenerate both animations using the archived relative actions and the official simulator. The replay checks the reset image SHA-256, coverage at every step (`1e-7`), and the terminal step for all six policies.

```bash
SDL_VIDEODRIVER=dummy python examples/compare.py --out-dir docs
```
