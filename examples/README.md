# Inference examples

Each scene includes an RGB image, depth in meters, instance labels, camera intrinsics in `scene.json`, and generation order and relations in `plan.json`.

## Run a scene

Run the commands below from the repository root. Set `scene` to any directory in [Realistic Compositional Scene](#realistic-compositional-scene) or [3D-FRONT and MessyKitchens](#3d-front-and-messykitchens). The CPU check works without weights. Before generating meshes, [prepare the models](../configs/inference/README.md#prepare-the-model-files). Use a new output directory for each run.

```bash
scene=examples/realistic_compositional_scene/breakfast
name=$(basename "$scene")
inputs=(--scene "$scene/scene.json" --plan "$scene/plan.json")
python inference.py check "${inputs[@]}" --output "outputs/$name-check"
CUDA_VISIBLE_DEVICES=0 python inference.py run "${inputs[@]}" \
  --models configs/models.local.json --reliable-depth --depth-ratio 0.5 \
  --output "outputs/$name"
```

Open `outputs/<name>/inference/composited_scene.glb` to view the result. The file ending in `_with_support.glb` shows the support plane as well. The [support plane](../configs/inference/README.md#support-plane) extends under occluded objects by default. Add `--floor-extent finite` to both commands to limit conditioning to the support quad.

## Realistic Compositional Scene

These ten rendered scenes contain 60 target objects. Each `floor.png` marks the visible support surface for plane fitting. In Breakfast and Kitchen, this selects the tabletop and excludes the wall. The generation order in `plan.json` keeps each supporting object ahead of the objects that depend on it.

| Scene | Scene |
| :---: | :---: |
| [<img src="realistic_compositional_scene/breakfast/rgb.png" alt="Breakfast" width="320">](realistic_compositional_scene/breakfast/)<br>[Breakfast](realistic_compositional_scene/breakfast/) · 6 objects | [<img src="realistic_compositional_scene/camping_unique/rgb.png" alt="Camping" width="320">](realistic_compositional_scene/camping_unique/)<br>[Camping](realistic_compositional_scene/camping_unique/) · 6 objects |
| [<img src="realistic_compositional_scene/electronics_unique/rgb.png" alt="Electronics" width="320">](realistic_compositional_scene/electronics_unique/)<br>[Electronics](realistic_compositional_scene/electronics_unique/) · 6 objects | [<img src="realistic_compositional_scene/garden_shed_corner/rgb.png" alt="Garden Shed Corner" width="320">](realistic_compositional_scene/garden_shed_corner/)<br>[Garden Shed Corner](realistic_compositional_scene/garden_shed_corner/) · 6 objects |
| [<img src="realistic_compositional_scene/kitchen/rgb.png" alt="Kitchen" width="320">](realistic_compositional_scene/kitchen/)<br>[Kitchen](realistic_compositional_scene/kitchen/) · 6 objects | [<img src="realistic_compositional_scene/pantry_unique/rgb.png" alt="Pantry" width="320">](realistic_compositional_scene/pantry_unique/)<br>[Pantry](realistic_compositional_scene/pantry_unique/) · 6 objects |
| [<img src="realistic_compositional_scene/pencil_box/rgb.png" alt="Pencil Box" width="320">](realistic_compositional_scene/pencil_box/)<br>[Pencil Box](realistic_compositional_scene/pencil_box/) · 6 objects | [<img src="realistic_compositional_scene/stone_cairn_and_vase/rgb.png" alt="Stone Cairn &amp; Vase" width="320">](realistic_compositional_scene/stone_cairn_and_vase/)<br>[Stone Cairn & Vase](realistic_compositional_scene/stone_cairn_and_vase/) · 6 objects |
| [<img src="realistic_compositional_scene/tin_stack/rgb.png" alt="Tin Stack" width="320">](realistic_compositional_scene/tin_stack/)<br>[Tin Stack](realistic_compositional_scene/tin_stack/) · 5 objects | [<img src="realistic_compositional_scene/woodshed_corner/rgb.png" alt="Woodshed Corner" width="320">](realistic_compositional_scene/woodshed_corner/)<br>[Woodshed Corner](realistic_compositional_scene/woodshed_corner/) · 7 objects |

## 3D-FRONT and MessyKitchens

| Input | Objects | Depth | Scene directory |
| --- | ---: | --- | --- |
| [<img src="3dfront/living_room/rgb.png" alt="Living room" width="200">](3dfront/living_room/) | 5 | Rendered | [3D-FRONT living room](3dfront/living_room/) |
| [<img src="messykitchen/hard_013/rgb.png" alt="hard_013" width="200">](messykitchen/hard_013/) | 8 | Estimated | [MessyKitchens hard_013](messykitchen/hard_013/) |
| [<img src="messykitchen/hard_015/rgb.png" alt="hard_015" width="200">](messykitchen/hard_015/) | 8 | Estimated | [MessyKitchens hard_015](messykitchen/hard_015/) |
| [<img src="messykitchen/hard_011/rgb.png" alt="hard_011" width="200">](messykitchen/hard_011/) | 8 | Estimated | [MessyKitchens hard_011](messykitchen/hard_011/) |

## Data sources

**MessyKitchens.** These three examples were selected from 16 Hard scenes using average rank across object and scene Chamfer distances. The original views are [hard_013, img_007](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_013/images/img_007.png), [hard_015, img_008](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_015/images/img_008.png), [hard_011, img_002](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_011/images/img_002.png) from [MessyKitchens](https://huggingface.co/datasets/MessyKitchens/MessyKitchens) by Junaid Ahmed Ansari, Ran Ding, Fabio Pizzati and Ivan Laptev. The kitchen examples are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We used [MoGe-3](https://github.com/microsoft/MoGe) depth estimates, sampled the center pixel of each 3×3 block in the RGB, depth and label maps, adjusted the intrinsics, and added generation plans.

**3D-FRONT.** We rendered a living room from [3D-FRONT](https://arxiv.org/abs/2011.09127) with [3D-FUTURE](https://arxiv.org/abs/2009.09633) furniture by Fu et al. The scene targets the sofa, armchair, coffee table, dresser and side table. `floor.png` limits plane fitting to visible floor pixels. The fitted support extends beyond that mask. The original datasets and furniture meshes remain subject to their respective terms.
