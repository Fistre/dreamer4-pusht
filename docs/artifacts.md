# Reference artifacts

The source tree includes the paired evaluation CSVs and action replay scripts. Model inference and training require the companion files hosted in the [ModelScope model repository](https://modelscope.cn/models/fistre/dreamer4-pusht) and the [ModelScope dataset repository](https://modelscope.cn/datasets/fistre/dreamer4-pusht-data). Each repository provides a `RELEASE_SHA256SUMS` checksum manifest.

| File | Contents |
|---|---|
| `pusht-inference-weights.tar.gz` | Frozen Agent/BC (`selected_agent.pt`), matching FM teacher (`selected_fm.pt`), 1-step DMD student (`dmd250.pt`), flagship 25M `PPO H8` actor (`ppo25m.pt`), all five 10M horizon-sweep actors (`ppo_h1_10m.pt` .. `ppo_h32_10m.pt`), offline CQL actor (`cql.pt`), and `SHA256SUMS` |
| `ppo-h8-25m.pt` | Standalone copy of the flagship 25M `PPO H8 + Bootstrap + GAE` actor (`91.90%` mean peak, `86.77%` mean final, `200/250` wins `>90%`) |
| `pusht-training-inputs.tar.zst` | Archived latents and transition index, initial physics trunk, recovered per-split labels and CQL gains, held-out geometry, and recorded RGB frames for world-model diagnostics |
| `train_views.tar.zst` | Seven nonidentity RGB transforms encoded with the Wan VAE, plus the training frame index |
| `Wan2.1_VAE.pth` | Frozen public image codec, obtained separately as shown in [data.md](data.md) |

From the source checkout, use the ModelScope CLI to download and verify the artifacts you need:

```bash
# Inference and simulator evaluation
ms download fistre/dreamer4-pusht pusht-inference-weights.tar.gz ppo-h8-25m.pt RELEASE_SHA256SUMS --repo-type model --local-dir downloads/model
(cd downloads/model && sha256sum -c RELEASE_SHA256SUMS)
mkdir -p inputs
tar -xzf downloads/model/pusht-inference-weights.tar.gz -C inputs
(cd inputs && sha256sum -c SHA256SUMS)

# Offline training, including the eight-view fine-tuning stage
ms download fistre/dreamer4-pusht-data pusht-training-inputs.tar.zst train_views.tar.zst RELEASE_SHA256SUMS --repo-type dataset --local-dir downloads/data
(cd downloads/data && sha256sum -c RELEASE_SHA256SUMS)
tar --zstd -xf downloads/data/pusht-training-inputs.tar.zst -C inputs
mkdir -p inputs/artifacts/views
tar --zstd -xf downloads/data/train_views.tar.zst -C inputs/artifacts/views
export PUSHT_DATA_DIR="$PWD/inputs/data"
export PUSHT_ARTIFACTS="$PWD/inputs/artifacts"
export WAN_VAE_WEIGHTS="$PWD/inputs/wan/Wan2.1_VAE.pth"
```

The standalone `ppo-h8-25m.pt` (identical to `inputs/artifacts/checkpoints/ppo25m.pt`, SHA-256 `9b403f2777c40f76a553ecf99afb344231e1859dc95c03031731307bbb546b9c`) reached **91.90%** mean peak coverage, **86.77%** mean final coverage, and **200/250 (80.0%)** `>90%` wins (`75/250` strict `>95%` wins) on the 250 independent resets:

```bash
SDL_VIDEODRIVER=dummy python -m agent.evaluate evaluate --policy ppo \
  --input inputs --checkpoint downloads/model/ppo-h8-25m.pt \
  --vae "$WAN_VAE_WEIGHTS" --panel independent --out outputs/ppo-h8-25m
```

## Tested environment

Python 3.11.14, PyTorch 2.10.0+cu128, torchvision 0.25.0, NumPy 2.4.1, SciPy 1.17.0, gym-pusht 0.1.8, Gymnasium 1.4.0, Pymunk 6.11.1, pygame 2.6.1, Shapely 2.2.0, Pillow 12.1.0, einops 0.8.1 and OpenCV 4.14.0.94.
