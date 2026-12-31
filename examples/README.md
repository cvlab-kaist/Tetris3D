# Example scenes

Each directory contains an RGB image, camera-Z depth in meters, an instance label map, camera intrinsics in `scene.json`, and a generation order with directed relations in `plan.json`.

| [Realistic composition](realistic_composition_scenes/) | [MessyKitchens](messykitchen/) | [ComOb on Toys4K](comob-toys4k/) |
| --- | --- | --- |
| ![Crate with a ball, a block supporting a tin, and a leaning plank](realistic_composition_scenes/rgb.png) | ![Two cups and a saucer](messykitchen/rgb.png) | ![Bottle on a refrigerator](comob-toys4k/rgb.png) |
| Rendered depth, 5 objects | Estimated depth, 3 objects | Rendered depth, 2 objects |
| Estimate the support plane | Estimate the support plane | Use the supplied plane |

## Run a scene

From the repository root, select one example in Bash. The CPU check works without weights. For mesh generation, first [set up the models](../configs/inference/README.md#prepare-the-model-files). Use new output directories for each run.

```bash
name=realistic_composition_scenes  # or messykitchen or comob-toys4k
scene=examples/$name
inputs=(--scene "$scene/scene.json" --plan "$scene/plan.json")
if [[ "$name" == comob-toys4k ]]; then
  inputs+=(--no-floor-estimation)
fi

python inference.py check "${inputs[@]}" --output "outputs/$name-check"
CUDA_VISIBLE_DEVICES=0 python inference.py run "${inputs[@]}" \
  --models configs/models.local.json --output "outputs/$name"
```

Open `outputs/<name>/inference/composited_scene.glb` to inspect the result. The file ending in `_with_support.glb` also shows the support plane.

The Toys4K view has no visible floor. Its scene file supplies the virtual floor and the camera pose in the same metric frame as the depth map. Both commands need `--no-floor-estimation` for this example.

## Sources and attribution

- **Realistic composition** uses the Tetris3D Demo41 scene `crate_and_ball`. The visible support surface is background in the label map.
- **MessyKitchens** uses [easy_024, view 001](https://huggingface.co/datasets/MessyKitchens/MessyKitchens/blob/main/scenes/easy/easy_024/images/img_001.png) from [MessyKitchens](https://messykitchens.github.io/) by Junaid Ahmed Ansari, Ran Ding, Fabio Pizzati and Ivan Laptev, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This example is for noncommercial use. We sampled the center pixel of each 3×3 block, rescaled the intrinsics and provided instance labels, a plan and [MoGe-3](https://github.com/microsoft/MoGe) depth estimates.
- **ComOb on Toys4K** is our rendering of the [object-only composition](../ComOb/compositions/) `stacking-0000262`. We rescaled and positioned [House Props – Fridge](https://sketchfab.com/3d-models/house-props-fridge-2fdaa56bbd85404cb4206dcaedc16658) by Whitend and [A Green Bottle](https://sketchfab.com/3d-models/a-green-bottle-924f8dfff23d49b2b6c25271d01dffd1) by Aniket Saxena, both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), using [Toys4K](https://github.com/rehg-lab/lowshot-shapebias/tree/main/toys4k) by Stefan Stojanov, Anh Thai and James M. Rehg. The source meshes are distributed separately by their providers.
