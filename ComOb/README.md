# ComOb

Build scenes with **stacking, leaning, touching, containing, and piled** interactions. MuJoCo settles objects before the pipeline checks their contacts and physical relations. In `primitive` mode, real objects interact with fixed geometric scaffolds. In `object-only` mode, all real objects can be targets.

We plan to release the ComOb dataset used to train Tetris3D. Until then, you can generate scenes with your own assets.

## Setup

Run the following commands from `ComOb/` on Linux with Python 3.11 and a C/C++ compiler. Dataset construction works independently of the Tetris3D model.

```bash
python3.11 -m venv .venv-engine
source .venv-engine/bin/activate
python -m pip install -r requirements.txt -r requirements-deploy.txt
python -m pytest -q tests
cp configs/example.yaml configs/local.yaml
```

Edit [the configuration](configs/example.yaml) in `configs/local.yaml`. Set `mode` and use a fresh `work_dir` for each run. Relative paths resolve from the config file. Supply your own assets using one of the following methods.

- **Mesh manifests** — Set `inputs.pools` to `[]` and list JSONL files in `inputs.manifests`. Each line describes a mesh, for example `{"dataset":"objaverse","object_id":"stable-id","mesh":"meshes/model.glb"}`. Mesh paths resolve from the manifest.
- **Prepared pools** — Set `inputs.pools` to directories containing `inventory.jsonl`, `prepare-summary.json`, and the referenced geometry. Object-only pools also need `tagged-inventory.jsonl`, `tag-summary.json`, and region data. Set `runtime.collision_cache` if reusing prepared collisions.

## Generate scenes on CPU

Inspect the resolved configuration, then generate and check scenes. The example requests one scene per interaction. The runner skips preparation and tagging for prepared pools.

```bash
python deploy.py plan --config configs/local.yaml
python deploy.py run --config configs/local.yaml --stages prepare,tag,interaction-pool,generate
WORK="$(realpath outputs/example)"  # Adjust if you changed work_dir.
python scripts/verify_run.py "$WORK/generation"
```

For a reproducibility check, use a fresh work directory, a fixed seed and `--workers 1`. With multiple workers, parallel reservations can change which objects the sampler selects.

Check `generation/summary.json` for accepted, failed, and pending counts. Each interaction has a separate quota. The verifier checks the recorded simulation steps, scene hashes, relation graph, and ground and contact evidence. It does not rerun the simulation.

## Render and verify RGB-D views

Set the following fields in `configs/local.yaml` before rendering.

- `runtime.blender` points to Blender 4.2.9. Set `runtime.render_python` to a Python environment with NumPy, Pillow, SciPy, trimesh, OpenEXR, OpenCV with EXR support, PyTorch, and a compatible build of nvdiffrast.
- The default EEVEE pipeline uses Docker, NVIDIA Container Toolkit, and an EGL-capable image. Set `runtime.container_image` and add the source, work directory, environments, Blender, and assets to `runtime.container_mounts` at their original absolute paths. Include symlink destinations.
- Pass physical GPU IDs with `--gpus`. Avoid remapping them with `CUDA_VISIBLE_DEVICES` on the host.

Continue the CPU run in the same work directory.

```bash
python deploy.py doctor --config configs/local.yaml
python deploy.py run --config configs/local.yaml --gpus 0 --workers-per-gpu 1 \
  --stages prepare-render,render,seal,verify,training-view
```

For a fresh end-to-end run, omit `--stages`. The `doctor` command checks paths. Stage logs and receipts are under `logs/` and `receipts/`.

- `raw/` holds normalized geometry, camera parameters, interaction evidence, RGB, camera-Z depth, instance labels, and the pair inventory. The target image alpha is the amodal mask. The [default policy](configs/render.json) selects up to two diverse views and adds one more only if it shows more of the target. Accepted targets have one to three views.
- `training-view/comob-scenes.jsonl` indexes the local scenes. Rebuild this view after moving the corpus.
- The optional `inference-input` stage exports one view with metric depth, a floor, and a scene plan. You can set `tetris3d.scene_id`, `target_id`, and `view_index`. The separate `tetris-check` stage requires a Tetris3D inference installation.

To compare depth samples with the original triangles, run the geometry check using the render Python and a fresh output path.

```bash
/path/to/render/bin/python tools/check_raw_geometry.py --raw "$WORK/raw" --output "$WORK/geometry.json"
```

## Scene composition reader

The [reader](tools/read_compositions.py) supports the separate ComOb compositions v1 archive. The archive is pending release. Once extracted, set `DATA` to the folder containing `manifest.json`. Use `--evaluated-only` with either Toys4K group to select evaluation scenes.

```bash
python tools/read_compositions.py "$DATA" --verify
python tools/read_compositions.py "$DATA" primitive-train --matrices --limit 1
python tools/read_compositions.py "$DATA" toys-primitive --evaluated-only --limit 1
python tools/read_compositions.py "$DATA" toys-object-only --evaluated-only --limit 1
```

The reader returns the settled pose of each object. The matrices act on column vectors, with Z up and source coordinates in metres. Real objects use canonical surfaces with unit longest extent. Primitive dimensions are in metres. Exact mesh reconstruction requires the corresponding source assets and preprocessing.
