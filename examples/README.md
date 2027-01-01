# Inference examples

Each scene includes an RGB image, depth in meters, instance labels, camera intrinsics in `scene.json`, and generation order and relations in `plan.json`.

| Input | Objects | Depth | Scene directory |
| --- | ---: | --- | --- |
| [<img src="3dfront/living_room/rgb.png" alt="Living room" width="200">](3dfront/living_room/) | 5 | Rendered | [3D-FRONT living room](3dfront/living_room/) |
| [<img src="messykitchen/hard_013/rgb.png" alt="hard_013" width="200">](messykitchen/hard_013/) | 8 | Estimated | [MessyKitchens hard_013](messykitchen/hard_013/) |
| [<img src="messykitchen/hard_015/rgb.png" alt="hard_015" width="200">](messykitchen/hard_015/) | 8 | Estimated | [MessyKitchens hard_015](messykitchen/hard_015/) |
| [<img src="messykitchen/hard_011/rgb.png" alt="hard_011" width="200">](messykitchen/hard_011/) | 8 | Estimated | [MessyKitchens hard_011](messykitchen/hard_011/) |

## Run a scene

From the repository root, choose a directory from the table. The CPU check works without weights. Before generating meshes, [prepare the models](../configs/inference/README.md#prepare-the-model-files). Use a new output directory for each run.

```bash
scene=examples/3dfront/living_room
# To select a kitchen instead, set scene=examples/messykitchen/hard_013
name=$(basename "$scene")
inputs=(--scene "$scene/scene.json" --plan "$scene/plan.json")
python inference.py check "${inputs[@]}" --output "outputs/$name-check"
CUDA_VISIBLE_DEVICES=0 python inference.py run "${inputs[@]}" \
  --models configs/models.local.json --reliable-depth --depth-ratio 0.5 \
  --output "outputs/$name"
```

Open `outputs/<name>/inference/composited_scene.glb` to view the result. The file ending in `_with_support.glb` shows the support plane as well. The [support plane](../configs/inference/README.md#support-plane) extends under occluded objects by default. Add `--floor-extent finite` to both commands to limit conditioning to the support quad.

## Data sources

**MessyKitchens.** These three examples were selected from 16 Hard scenes using average rank across object and scene Chamfer distances. The original views are [hard_013, img_007](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_013/images/img_007.png), [hard_015, img_008](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_015/images/img_008.png), [hard_011, img_002](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_011/images/img_002.png) from [MessyKitchens](https://huggingface.co/datasets/MessyKitchens/MessyKitchens) by Junaid Ahmed Ansari, Ran Ding, Fabio Pizzati and Ivan Laptev. The kitchen examples are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We used [MoGe-3](https://github.com/microsoft/MoGe) depth estimates, sampled the center pixel of each 3×3 block in the RGB, depth and label maps, adjusted the intrinsics, and added generation plans.

**3D-FRONT.** We rendered a living room from [3D-FRONT](https://arxiv.org/abs/2011.09127) with [3D-FUTURE](https://arxiv.org/abs/2009.09633) furniture by Fu et al. The scene targets the sofa, armchair, coffee table, dresser and side table. `floor.png` limits plane fitting to visible floor pixels. The fitted support extends beyond that mask. The original datasets and furniture meshes remain subject to their respective terms.
