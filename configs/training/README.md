# Training guide

Use the [main README](../../README.md#training) for setup and launch commands. The four configurations below specify the training schedules and initial learning rates.

## Models and initialization

Stage 1 trains on complete views using the corresponding pretrained model. Stage 2 loads the raw Stage 1 model weights for the same model and starts with a fresh optimizer. All four configurations start at a learning rate of `1e-4`.

| Config | Steps | Global batch | Save every | Keep |
| --- | ---: | ---: | ---: | ---: |
| [SS Stage 1](ss/stage1.json) | 50k | 16 | 1,000 | 3 |
| [SS Stage 2](ss/stage2.json) | 500k | 16 | 500 | 5 |
| [Shape-SLat Stage 1](slat/stage1.json) | 30k | 8 | 1,000 | 3 |
| [Shape-SLat Stage 2](slat/stage2.json) | 70k | 8 | 500 | 5 |

All four configurations use AdamW, gradient checkpointing and an exponential moving average of the model weights with decay `0.9999`. The save interval is measured in optimizer updates. Each stage writes to a separate output directory.

## Data preparation

Copy [corpora.example.json](corpora.example.json) to `corpora.json` in the repository root. Set `dataset_root` and the `assets` paths relative to that file. For each corpus, resolve `raw_root` and `stage2_root` from `dataset_root`. Pair indices, simulation relation indices and optional `artifact_roots` and `surface_field_root` are relative to `stage2_root`.

- **Training data.** Use prepared training pairs, renders and the simulation relation database. SS needs the R16 latent and depth sidecars. Shape-SLat needs shape latents and bounded surface fields. The [ComOb tools](../../ComOb/README.md) cover scene construction and rendering. The prepared training dataset will be released separately.
- **Model files.** Set the two `pretrained/` entries to the original Pixal3D projection weights. For Stage 2, point the matching `stage1` entry to the raw Stage 1 checkpoint. See the [inference guide](../inference/README.md#prepare-the-model-files) for DINOv3 and NAF. For SS Stage 2, set `ss_encoder` to the local SS encoder prefix with matching `.json` and `.safetensors` files.
- **Ordered scenes.** SS Stage 2 also requires ComOb and 3D-FRONT render manifests. Set `ordered_index` to the directory built below. Both manifests must reference accessible scene directories, meshes and camera metadata.

```bash
python -m pixal3d.ss_ordered.index --comob dataset/comob/scenes.jsonl \
  --front dataset/front/scenes.jsonl --output dataset/ordered
```

## Running a stage

Use `--check` to load real samples on CPU before training. The check requires the selected dataset and local feature assets. It skips denoiser loading. Launch each stage with a fresh output directory. Run Stage 1 before Stage 2 for each model.

```bash
python train.py --config configs/training/ss/stage1.json --data corpora.json --output outputs/ss/stage1 --check
torchrun --standalone --nproc-per-node=4 train.py --config configs/training/ss/stage1.json \
  --data corpora.json --output outputs/ss/stage1
```

The launcher defaults to one sample per GPU per forward pass and one data worker per rank. Set `--micro` and `--workers` to adjust these values. The global batch must be divisible by the number of GPUs times `--micro`. The trainer accumulates gradients for the remaining factor. To resume from a saved step in the same run, append `--resume STEP` and keep the model, schedule and data unchanged. SS restores the optimizer and sampler state. Shape-SLat restores the verified model and EMA weights with a fresh optimizer. Only use trusted checkpoints.

## Sampling

**View selection** controls how much of the target is visible. Both models use the following target proportions.

| View | Stage 1 | Stage 2 |
| --- | ---: | ---: |
| Complete | 100% | 25% |
| Synthetic occlusion | 0% | 25% |
| Natural occlusion | 0% | 50% |

**Dataset selection** controls where a sample comes from. The SS Stage 2 recipe draws 50% from ComOb, 25% from 3D-FRONT and 25% from the original training corpora. For a group of eight samples, this gives four ComOb examples, two room views and two examples from the original corpora.

## Geometry and generation order

Every target receives a support plane. SS Stage 2 selects neighboring geometry only from objects earlier in the generation order. For room views the configuration allows up to two neighbors. For example, when generating a cup on a table, the table can provide support if it precedes the cup. A plate scheduled after the cup cannot contribute geometry.

Training uses earlier ground-truth objects. At inference time the model receives the corresponding generated meshes. Keep the support relation explicit even when several neighboring objects are present.

## SS Stage 2 augmentation

The crop sampler assigns 20% probability to the ground-truth crop, 40% to the primitive-based crop and 40% to the visible-region crop. SS latents are encoded online after augmentation.

The depth augmentation samples a range scale from 0.7 to 1.5 with probability 0.3. Interior sampling applies with probability 0.5 and retains 10–70% of eligible pixels. For SS Stage 2, use `--reliable-depth --depth-ratio 0.5` to keep half of the eligible interior pixels or `--no-reliable-depth --depth-ratio 1` to use all valid pixels. Omit both options for the stochastic training policy.

## SS learning rate

SS Stage 2 runs for 500k steps in total. The scheduler uses `1e-4` for the first 400k steps and `2e-5` for the final **100k steps**.
