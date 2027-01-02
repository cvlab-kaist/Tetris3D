# Inference guide

For the short version, see the [inference quick start](../../README.md#inference). Run the commands below from the repository root after [installation](../../README.md#getting-started). You can check a scene on CPU without model weights. Generating meshes requires the model files and one NVIDIA GPU.

## Prepare the model files

Download the [Tetris3D weights](https://huggingface.co/jy9394/Tetris3D) with the Hugging Face CLI. For inference, you need one SS variant (7.30 GB) and the shared Shape-SLat weights (3.40 GB). The example uses SS EMA.

```bash
hf download jy9394/Tetris3D ss_ema.safetensors shape_slat.safetensors --local-dir weights
cp configs/models.example.json configs/models.local.json
```

To use the raw SS weights, run `hf download jy9394/Tetris3D ss_raw.safetensors --local-dir weights` and set `ss_checkpoint` to `../weights/ss_raw.safetensors`. Both SS variants use the same Shape-SLat weights. Keep the original filenames. Using `--local-dir` preserves them when the loader resolves paths. Hugging Face cache symlinks can resolve to extensionless files.

Inference runs offline. Paths in `configs/models.local.json` are relative to that file. The released files contain learned parameters only. The bundled configurations supply the model architecture and deterministic buffers. You can also use trusted native `.pt` checkpoints with their original filenames.

### Additional files

The example config uses the [Pixal3D decoders](https://huggingface.co/TencentARC/Pixal3D/tree/b0cb2e1b794cab9aa0ac38a95d794a4d9337437f/ckpts), a [DINOv3 ViT-L/16 snapshot](https://huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m) and [NAF](https://github.com/valeoai/NAF). Run these commands once in Bash from the repository root. Skip the NAF commands if the same files are already installed in your Torch Hub directory.

```bash
hf download TencentARC/Pixal3D \
  ckpts/ss_dec_conv3d_16l8_fp16.{json,safetensors} \
  ckpts/shape_dec_next_dc_f16c32_fp16.{json,safetensors} \
  --revision b0cb2e1b794cab9aa0ac38a95d794a4d9337437f --local-dir weights
hf download camenduru/dinov3-vitl16-pretrain-lvd1689m config.json model.safetensors \
  --revision 3c276edd87d6f6e569ff0c4400e086807d0f3881 --local-dir weights/dinov3

hub=$(python -c 'import torch; print(torch.hub.get_dir())')
mkdir -p "$hub/checkpoints"
git clone https://github.com/valeoai/NAF.git "$hub/valeoai_NAF_main"
git -C "$hub/valeoai_NAF_main" checkout --detach 37f2dfc180f2de53d98bd601109c0da0dd6b0f43
curl -fL https://github.com/valeoai/NAF/releases/download/model/naf_release.pth \
  -o "$hub/checkpoints/naf_release.pth"
```

If you keep these files elsewhere, set `ss_decoder` and `slat_decoder` to file prefixes without extensions. Each prefix needs both a `.json` and a `.safetensors` file. Set `dino` to the directory containing `config.json` and `model.safetensors`. The runner checks the DINOv3 file hashes.

The model architectures are defined in [ss.json](ss.json) and [slat.json](slat.json).

## Prepare the scene

Try one of the [included scenes](../../examples/) or create `inputs/scene.json`. The RGB image, depth array and label image must have the same height and width and use the same pixel coordinates. Paths are relative to the scene file. Replace the sample intrinsics and IDs below with values for your image.

```json
{
  "rgb": "rgb.png",
  "depth": "depth.npy",
  "labels": "labels.png",
  "K": [[800, 0, 320], [0, 800, 240], [0, 0, 1]],
  "objects": [
    {"id": "table", "instance_id": 1},
    {"id": "cup", "instance_id": 2}
  ]
}
```

Use floating-point camera-Z depth in meters, a single-channel integer label PNG and a 3 × 3 pinhole matrix `K`. Each object needs a unique string ID and a matching positive label in the PNG. Label 0 supplies candidate background pixels for floor estimation.

## Specify the generation order and relations

Create `inputs/plan.json`. List each object once in `generation_order`. For a cup on a table, generate the table first and use it as the support for the cup.

```json
{
  "generation_order": ["table", "cup"],
  "relations": [
    {"source": "floor", "target": "table", "type": "onto"},
    {"source": "table", "target": "cup", "type": "onto"}
  ]
}
```

Each source must be `floor` or an object generated before the target. Supported types are `onto`, `contact`, `contain`, `lean` and `none`. Use `"relations": []` if the scene has no labeled relationships. The floor and earlier generated meshes still provide geometry when a relation is unlabeled.

You can draft the plan with a vision-language model, Codex or Claude. Review the IDs, support directions and order. The runner rejects forward references and preserves the supplied order.

> **Tip** For more reliable relations and generation order, ask a frontier agent such as Astra or Opus to reason about support, containment and occlusion from the RGB image and numbered masks before drafting `plan.json`.

## Check inputs and generate meshes

Use a fresh output directory for each command. Run the first check without weights. Once you have set up the models, add `--models` to check their paths, DINOv3 hashes and auxiliary dependencies before generation.

```bash
inputs=(--scene inputs/scene.json --plan inputs/plan.json)
python inference.py check "${inputs[@]}" --output outputs/check
python inference.py check "${inputs[@]}" --models configs/models.local.json --output outputs/check-models

CUDA_VISIBLE_DEVICES=0 python inference.py run "${inputs[@]}" \
  --models configs/models.local.json --reliable-depth --depth-ratio 0.5 \
  --output outputs/scene
```

For heavily occluded objects, we recommend trying a higher SS classifier-free guidance (CFG) strength. In [the scene runtime](../../tetris3d/scene_runtime.py), try raising `guidance_strength` in `self.sampler` from 7.5 to 10 while keeping Shape-SLat at 7.5.

### GPU memory and multiple scenes

The default `--memory-mode auto` checks free memory before loading the models. With at least 41,000 MiB free it selects `resident`, keeping both stages on the GPU and overlapping raw GLB export with mesh postprocessing. Otherwise it selects `offload`, which moves weights to the CPU between stages. You can request either mode explicitly. Large meshes can require additional workspace. If a run exceeds VRAM, retry with `--memory-mode offload` and a new output directory.

Repeat `--scene` to process several scenes with the same weights, depth settings and seed. Provide a plan per scene in the same order, or embed the plans in all scene files. Each scene gets fresh image features, generated context and verification records.

```bash
python inference.py run --models configs/models.local.json \
  --scene inputs/a.json --plan inputs/a-plan.json \
  --scene inputs/b.json --plan inputs/b-plan.json \
  --output outputs/batch
```

In this example, results go to `outputs/batch/0000` and `outputs/batch/0001`. A single scene keeps the original output layout. The chosen memory mode appears in `inference/status.json` after completion.

### Depth selection

Reliable depth is enabled by default. The runner excludes mask boundaries and depth discontinuities, then keeps the most interior 50% of eligible pixels. Set `--border-px` to change the erosion radius (default 3) and `--depth-ratio` to a value greater than 0 and at most 1.

Use `--no-reliable-depth` to sample valid pixels without the interior filter. With `--depth-ratio 1` this retains all valid pixels. At least 64 pixels must remain for each object. If a check fails, inspect the mask and depth alignment before changing the ratio. The full eligible depth anchors the 3D cube.

For small or partly hidden targets, pass `--adaptive-depth` to both `check` and `run`. In reliable mode, it relaxes mask erosion and then the discontinuity margin only when fewer than 64 pixels remain. It preserves the selected ratio and the 64-pixel minimum.

### Support plane

By default, the runner fits a plane to background depth. To restrict the fit, supply a single-channel `floor_mask` image with nonzero pixels on the visible floor. The mask controls which pixels contribute to the fit.

Use the same `--floor-extent` setting for `check` and `run`.

- `infinite` (default) extends the plane underneath occluded objects and beyond the image. SS computes the distance to the plane analytically. Shape-SLat covers each object's entire grid and distance band with a patch of the same plane.
- `finite` uses the fitted or supplied quadrilateral for both stages. Use this for a tabletop with a known edge or to reproduce the earlier behavior.

The floor provides context in both modes. The generation cube expands toward the floor only for a direct floor relation. If the relation is `none` or omitted, the cube retains its original size, including for objects resting on other objects.

To supply the floor yourself, set `floor.cam2world_opengl` to a rigid 4 × 4 camera-to-world transform and `floor.vertices_world` to four counterclockwise vertices of a convex horizontal quad in a Z-up world. Pass `--no-floor-estimation` to both `check` and `run`. This keeps the supplied support plane in the scene.

## Inspect the results

The runner verifies the output automatically. To repeat the check, run `python -m scripts.verify_output outputs/scene`.

- `outputs/scene/inference/composited_scene.glb` contains the generated objects.
- `outputs/scene/inference/composited_scene_with_support.glb` also includes the support plane. For display, the infinite plane is clipped to the scene's grid bounds.
- `outputs/scene/verified.json` reports the number of SS cells and Shape-SLat tokens for which the floor was the nearest surface within range. Check these counts if an object with a floor relation appears to float. Per-object directories under `inference/` contain crops, masks, conditioning records and meshes.

The default seed is 0. You can change it with `--seed`. GPU mesh simplification can give slightly different results even with a fixed seed. These differences can affect later objects because each generated mesh becomes part of their context.
