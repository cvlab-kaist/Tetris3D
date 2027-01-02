# Inference examples

Select an input to browse its files, [view the 360° results](../README.md#inference-examples) or [run a scene](#run-a-scene).

## Realistic Compositional Scene

Each of these ten scenes contains five to seven objects. We use all valid depth pixels.

<table>
  <tr>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/breakfast/"><img src="media/breakfast-input.webp" width="144" alt="Breakfast input"><br><sub>Breakfast</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/camping_unique/"><img src="media/camping_unique-input.webp" width="144" alt="Camping input"><br><sub>Camping</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/electronics_unique/"><img src="media/electronics_unique-input.webp" width="144" alt="Electronics input"><br><sub>Electronics</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/garden_shed_corner/"><img src="media/garden_shed_corner-input.webp" width="144" alt="Garden Shed Corner input"><br><sub>Garden Shed Corner</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/kitchen/"><img src="media/kitchen-input.webp" width="144" alt="Kitchen input"><br><sub>Kitchen</sub></a></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/pantry_unique/"><img src="media/pantry_unique-input.webp" width="144" alt="Pantry input"><br><sub>Pantry</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/pencil_box/"><img src="media/pencil_box-input.webp" width="144" alt="Pencil Box input"><br><sub>Pencil Box</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/stone_cairn_and_vase/"><img src="media/stone_cairn_and_vase-input.webp" width="144" alt="Stone Cairn &amp; Vase input"><br><sub>Stone Cairn &amp; Vase</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/tin_stack/"><img src="media/tin_stack-input.webp" width="144" alt="Tin Stack input"><br><sub>Tin Stack</sub></a></td>
    <td align="center" valign="top" width="170"><a href="realistic_compositional_scene/woodshed_corner/"><img src="media/woodshed_corner-input.webp" width="144" alt="Woodshed Corner input"><br><sub>Woodshed Corner</sub></a></td>
  </tr>
</table>

## MessyKitchens

Three Hard scenes and two Medium scenes use 50% of the reliable pixels in the estimated depth map.

<table>
  <tr>
    <td align="center" valign="top" width="170"><a href="messykitchen/hard_013/"><img src="media/hard_013-input.webp" width="144" alt="Hard 013 input"><br><sub>Hard 013</sub></a></td>
    <td align="center" valign="top" width="170"><a href="messykitchen/hard_015/"><img src="media/hard_015-input.webp" width="144" alt="Hard 015 input"><br><sub>Hard 015</sub></a></td>
    <td align="center" valign="top" width="170"><a href="messykitchen/hard_011/"><img src="media/hard_011-input.webp" width="144" alt="Hard 011 input"><br><sub>Hard 011</sub></a></td>
    <td align="center" valign="top" width="170"><a href="messykitchen/medium_014/"><img src="media/medium_014-input.webp" width="144" alt="Medium 014 input"><br><sub>Medium 014</sub></a></td>
    <td align="center" valign="top" width="170"><a href="messykitchen/medium_030/"><img src="media/medium_030-input.webp" width="144" alt="Medium 030 input"><br><sub>Medium 030</sub></a></td>
  </tr>
</table>

## 3D-FRONT

Five room views include the camera pose and a floor plane. The 360° outputs show only the generated objects.

<table>
  <tr>
    <td align="center" valign="top" width="170"><a href="3dfront/f04/"><img src="media/F04-input.webp" width="108" alt="F04 input"><br><sub>F04</sub></a></td>
    <td align="center" valign="top" width="170"><a href="3dfront/f07/"><img src="media/F07-input.webp" width="108" alt="F07 input"><br><sub>F07</sub></a></td>
    <td align="center" valign="top" width="170"><a href="3dfront/f24/"><img src="media/F24-input.webp" width="108" alt="F24 input"><br><sub>F24</sub></a></td>
    <td align="center" valign="top" width="170"><a href="3dfront/f26/"><img src="media/F26-input.webp" width="108" alt="F26 input"><br><sub>F26</sub></a></td>
    <td align="center" valign="top" width="170"><a href="3dfront/f27/"><img src="media/F27-input.webp" width="108" alt="F27 input"><br><sub>F27</sub></a></td>
  </tr>
</table>

## Run a scene

Run these Bash commands from the repository root after [installation](../README.md#getting-started). The CPU check works without weights. [Prepare the models](../configs/inference/README.md#prepare-the-model-files) before generation. Choose any example above and use a fresh output directory.

```bash
scene=examples/realistic_compositional_scene/breakfast
name=$(basename "$scene")
inputs=(--scene "$scene/scene.json" --plan "$scene/plan.json")
case "$scene" in
  examples/realistic_compositional_scene/*) inputs+=(--no-reliable-depth --depth-ratio 1) ;;
  examples/3dfront/f*) inputs+=(--no-floor-estimation --adaptive-depth) ;;
esac
python inference.py check "${inputs[@]}" --output "outputs/$name-check"
CUDA_VISIBLE_DEVICES=0 python inference.py run "${inputs[@]}" \
  --models configs/models.local.json --output "outputs/$name"
```

Open `outputs/<name>/inference/composited_scene.glb` to view the generated objects. The file ending in `_with_support.glb` also shows the [support plane](../configs/inference/README.md#support-plane).

Realistic uses all valid depth pixels. MessyKitchens and 3D-FRONT use the default 50% of reliable pixels. The five room examples supply a floor plane and enable adaptive depth filtering for small targets. The original [living room](3dfront/living_room/) uses a mask for floor estimation.

## Data sources

**Realistic Compositional Scene.** These ten rendered scenes contain 60 target objects. Each `floor.png` marks the visible support surface for plane fitting. In Breakfast and Kitchen, this selects the tabletop and excludes the wall. The generation order in `plan.json` keeps each supporting object ahead of the objects that depend on it.

**MessyKitchens.** We selected three of 16 Hard scenes and two of 15 Medium scenes by averaging the ranks for object and scene Chamfer distances within each split. The original views are [hard_013, img_007](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_013/images/img_007.png), [hard_015, img_008](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_015/images/img_008.png), [hard_011, img_002](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/hard/hard_011/images/img_002.png), [medium_014, img_009](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/medium/medium_014/images/img_009.png), [medium_030, img_007](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/medium/medium_030/images/img_007.png) from [MessyKitchens](https://huggingface.co/datasets/MessyKitchens/MessyKitchens) by Junaid Ahmed Ansari, Ran Ding, Fabio Pizzati and Ivan Laptev. The kitchen examples are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We used [MoGe-3](https://github.com/microsoft/MoGe) depth estimates, sampled the center pixel of each 3×3 block in the RGB, depth and label maps, adjusted the intrinsics, and added generation plans.

**3D-FRONT.** We rendered five rooms from [3D-FRONT](https://arxiv.org/abs/2011.09127) with [3D-FUTURE](https://arxiv.org/abs/2009.09633) furniture by Fu et al. The original datasets and furniture meshes remain subject to their respective terms.
