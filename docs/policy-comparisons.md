# Matched policy rollouts

Each replay shows six policies on one official 300-step PushT reset. The labels report current geometric coverage and the highest post-action coverage so far. Each policy executes one deterministic action per observation. Playback advances three simulator steps per frame. A successful or timed-out panel holds its last observation while other policies continue.

## H16 succeeds and H8 misses

![BC, CQL, H4, H8, H16 and H32 on seed 42600218](compare_42600218.gif)

## H8 succeeds and H16 misses

![BC, CQL, H4, H8, H16 and H32 on seed 42600215](compare_42600215.gif)

H4, H8, H16 and H32 each used 18M imagined steps. On seed 42600215, H32 (18M) succeeds at step 41 with 95.39% coverage. On seed 42600218, H32 (18M) finishes at 84.31% coverage at the 300-step limit. [Earlier H32 3M replays](https://github.com/Fistre/dreamer4-pusht/blob/19572a65f35d827274d5fa404e81eaed6e657f4c/docs/policy-comparisons.md). Both openings were fixed before inspecting H32. Among the 250 paired independent openings, H16 alone succeeded against H8 on 51 and H8 alone succeeded against H16 on 19. Within each group we sorted by the H16 minus H8 peak-coverage difference, breaking ties by seed, and selected the lower median. These two deliberately outcome-conditioned examples illustrate how policies differ. The 250-opening table gives the aggregate comparison.

Regenerate both animations using the archived relative actions and the official simulator. The replay checks the reset image, coverage at every step, and the terminal step for all six policies.

```bash
SDL_VIDEODRIVER=dummy python examples/compare.py --out-dir docs
```
