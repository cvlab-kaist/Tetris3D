# Inference examples

Select a thumbnail to browse the input files, or [run a scene](#run-a-scene) from the command line.

## Realistic Compositional Scene

Each scene has 6 objects except Tin Stack (5) and Woodshed Corner (7).

<table>
  <tr>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/breakfast/"><img src="realistic_compositional_scene/breakfast/rgb.png" width="144" alt="Breakfast"><br><sub>Breakfast</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/camping_unique/"><img src="realistic_compositional_scene/camping_unique/rgb.png" width="144" alt="Camping"><br><sub>Camping</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/electronics_unique/"><img src="realistic_compositional_scene/electronics_unique/rgb.png" width="144" alt="Electronics"><br><sub>Electronics</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/garden_shed_corner/"><img src="realistic_compositional_scene/garden_shed_corner/rgb.png" width="144" alt="Garden Shed Corner"><br><sub>Garden Shed Corner</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/kitchen/"><img src="realistic_compositional_scene/kitchen/rgb.png" width="144" alt="Kitchen"><br><sub>Kitchen</sub></a></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/pantry_unique/"><img src="realistic_compositional_scene/pantry_unique/rgb.png" width="144" alt="Pantry"><br><sub>Pantry</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/pencil_box/"><img src="realistic_compositional_scene/pencil_box/rgb.png" width="144" alt="Pencil Box"><br><sub>Pencil Box</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/stone_cairn_and_vase/"><img src="realistic_compositional_scene/stone_cairn_and_vase/rgb.png" width="144" alt="Stone Cairn &amp; Vase"><br><sub>Stone Cairn &amp; Vase</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/tin_stack/"><img src="realistic_compositional_scene/tin_stack/rgb.png" width="144" alt="Tin Stack"><br><sub>Tin Stack</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/woodshed_corner/"><img src="realistic_compositional_scene/woodshed_corner/rgb.png" width="144" alt="Woodshed Corner"><br><sub>Woodshed Corner</sub></a></td>
  </tr>
</table>

## 3D-FRONT and MessyKitchens

3D-FRONT uses rendered depth (5 objects). MessyKitchens uses estimated depth (8 objects per scene).

<table>
  <tr>
    <td align="center" valign="top" width="213"><a href="3dfront/living_room/"><img src="3dfront/living_room/rgb.png" width="108" alt="Living Room"><br><sub>Living Room</sub></a></td>
    <td align="center" valign="top" width="213"><a href="messykitchen/hard_013/"><img src="messykitchen/hard_013/rgb.png" width="144" alt="Hard 013"><br><sub>Hard 013</sub></a></td>
    <td align="center" valign="top" width="213"><a href="messykitchen/hard_015/"><img src="messykitchen/hard_015/rgb.png" width="144" alt="Hard 015"><br><sub>Hard 015</sub></a></td>
    <td align="center" valign="top" width="213"><a href="messykitchen/hard_011/"><img src="messykitchen/hard_011/rgb.png" width="144" alt="Hard 011"><br><sub>Hard 011</sub></a></td>
  </tr>
</table>

## Run a scene

Each scene includes an RGB image, depth in meters, instance labels, camera intrinsics in `scene.json`, and generation order and relations in `plan.json`.

Run the commands below from the repository root. Set `scene` to any linked scene directory above. The CPU check works without weights. Before generating meshes, [prepare the models](../configs/inference/README.md#prepare-the-model-files). Use a new output directory for each run.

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

## Data sources

**Realistic Compositional Scene.** These ten rendered scenes contain 60 target objects. Each `floor.png` marks the visible support surface for plane fitting. In Breakfast and Kitchen, this selects the tabletop and excludes the wall. The generation order in `plan.json` keeps each supporting object ahead of the objects that depend on it.

**MessyKitchens.** These three examples were selected from 16 Hard scenes using average rank across object and scene Chamfer distances. The original views are [hard_013, img_007](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_013/images/img_007.png), [hard_015, img_008](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_015/images/img_008.png), [hard_011, img_002](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_011/images/img_002.png) from [MessyKitchens](https://huggingface.co/datasets/MessyKitchens/MessyKitchens) by Junaid Ahmed Ansari, Ran Ding, Fabio Pizzati and Ivan Laptev. The kitchen examples are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We used [MoGe-3](https://github.com/microsoft/MoGe) depth estimates, sampled the center pixel of each 3×3 block in the RGB, depth and label maps, adjusted the intrinsics, and added generation plans.

**3D-FRONT.** We rendered a living room from [3D-FRONT](https://arxiv.org/abs/2011.09127) with [3D-FUTURE](https://arxiv.org/abs/2009.09633) furniture by Fu et al. The scene targets the sofa, armchair, coffee table, dresser and side table. `floor.png` limits plane fitting to visible floor pixels. The fitted support extends beyond that mask. The original datasets and furniture meshes remain subject to their respective terms.
