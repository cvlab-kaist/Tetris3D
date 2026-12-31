# ComOb scene compositions on Toys4K

Each compressed JSON Lines record describes one settled scene. The records include object identifiers, poses, dimensions, pairwise relations and the selected evaluation view when available. Obtain the assets separately from [Toys4K](https://github.com/rehg-lab/lowshot-shapebias/tree/main/toys4k). The records contain no meshes, textures or renders.

| Group | All compositions | Evaluation scenes | Evaluation objects |
| --- | ---: | ---: | ---: |
| `toys-primitive` | 26,737 | 3,346 | 3,346 |
| `toys-object-only` | 1,000 | 970 | 2,052 |

## Read the records

Run from this directory with Python 3.10 or later. The reader uses the standard library.

```bash
python read_compositions.py --verify
python read_compositions.py toys-primitive --matrices --limit 1
python read_compositions.py toys-primitive --evaluated-only > primitive-eval.jsonl
python read_compositions.py toys-object-only --evaluated-only > object-only-eval.jsonl
```

```python
from read_compositions import iter_scenes, local_to_world

for scene in iter_scenes("toys-object-only", evaluated_only=True):
    if scene["scene_id"] == "stacking-0000262":
        for obj in scene["objects"]:
            print(obj["model"], local_to_world(obj))
        break
```

## Coordinates and selection

- The world is Z-up in meters. For column vectors, `local_to_world` maps a local point `v` to `R(q) @ (s * v) + position_m`. Quaternions use WXYZ order.
- Resolve each real object's `model` as a Toys4K category and model ID. The transform assumes the centered ComOb surface with unit longest extent and uses `scale_m` for `s`. Object-only records include `source_center_xyz` and `source_max_extent`. Primitive dimensions in meters already include size conditioning and use `s = 1`.
- For primitive scenes, `local_to_render` also applies `normalization.scale * (p_world - normalization.center_m)`. Object-only compositions use the settled source frame. The [example scene](../../examples/comob-toys4k/) uses this frame for the depth, camera and virtual floor.
- `evaluation` is null outside the evaluation subset. For object-only scenes, `camera_target` selects the view and `targets` lists the objects to reconstruct. The recorded contact and support flags describe geometry. Supply a generation order separately for inference.
