<h1 align="center">Tetris3D: 3D Scene Generation with<br>Objects That Fit Together</h1>

<p align="center">
  <a href="https://kjae0.github.io/">Jaeyeong&nbsp;Kim</a> ·
  <a href="https://jinhyukj.github.io/">Jinhyuk&nbsp;Jang</a> ·
  <a href="https://icetea-cv.github.io/">Jongmin&nbsp;Lee</a> ·
  <a href="https://cvlab-kaist.github.io/Tetris3D/#overview">Kyehong&nbsp;Park</a> ·
  <a href="https://cvlab.kaist.ac.kr/members">Seungryong&nbsp;Kim</a><sup>†</sup>
</p>

<p align="center">KAIST&nbsp;AI<br><sub>† Corresponding author</sub></p>

<h3 align="center">ICLR 2027</h3>

<p align="center">
  <a href="https://cvlab-kaist.github.io/Tetris3D/"><img src="https://img.shields.io/badge/Project_Page-8057A2?style=flat-square" alt="Project Page"></a>
  <a href="https://cvlab-kaist.github.io/Tetris3D/assets/paper/tetris3d-paper.pdf?v=d69c4cedb978"><img src="https://img.shields.io/badge/Paper-PDF-41454D?style=flat-square" alt="Paper PDF"></a>
  <a href="https://huggingface.co/jy9394/Tetris3D"><img src="https://img.shields.io/badge/Hugging_Face-Weights-FFD21E?style=flat-square" alt="Hugging Face weights"></a>
  <a href="https://arxiv.org/abs/2610.10539"><img src="https://img.shields.io/badge/arXiv-2610.10539-B31B1B?style=flat-square" alt="arXiv 2610.10539"></a>
</p>

> **TL;DR** &nbsp; *From one image to a 3D scene whose objects fit together.*

<p align="center">
  <a href="assets/readme/demo-the-end.pdf"><img src="assets/readme/demo-the-end.webp" alt="Tetris3D object generation and qualitative comparisons with MIDI, SAM-3D, and ShapeR" width="100%"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#todo">TODO</a> · <a href="#news">News</a> · <a href="#getting-started">Setup</a> · <a href="#comob">ComOb</a> · <a href="#inference">Inference</a> · <a href="#training">Training</a> · <a href="#citation">Citation</a>
</p>

<a id="overview"></a>

## ✨ Overview

**[Tetris3D](https://arxiv.org/abs/2610.10539)** reconstructs a complete 3D scene from a single image by generating objects in physical dependency order. Each object uses its neighbors' geometry and physical relationships as context, so its shape and pose account for the scene around it—even where contact and occlusion hide parts of the object.

- **Objects that fit:** model interactions such as support, containment, and leaning during generation.
- **Complete, separate meshes:** recover individual objects together with their placement in a shared scene.

Explore [interactive Tetris3D reconstructions](https://cvlab-kaist.github.io/Tetris3D/#demos) and [compare results across methods](https://cvlab-kaist.github.io/Tetris3D/#toys4k) on the project page.

<a id="todo"></a>

## 📌 TODO

- [x] Release the paper and project page.
- [x] Release inference code.
- [x] Release training code and configurations for SS and Shape-SLat.
- [x] Release the [ComOb dataset construction code](ComOb/).
- [x] Release [pretrained weights](https://huggingface.co/jy9394/Tetris3D).
- [x] Release [ComOb scene compositions on Toys4K](ComOb/compositions/).
- [x] Release [inference examples](examples/) for Realistic Compositional Scene, MessyKitchens and 3D-FRONT.
- [ ] Release the ComOb dataset used to train Tetris3D.

<a id="news"></a>

## 📰 News

- **2026-12-31** — We released [SS and Shape-SLat weights](https://huggingface.co/jy9394/Tetris3D) and [Toys4K compositions](ComOb/compositions/).
- **2026-12-28** — We released the [ComOb construction pipeline](ComOb/) for physics-based scene generation and RGB-D rendering.
- **2026-10** — The [project page](https://cvlab-kaist.github.io/Tetris3D/) and qualitative comparisons are available.
- **2026-10-07** — Our [arXiv preprint](https://arxiv.org/abs/2610.10539) is available.

<a id="getting-started"></a>

## 🚀 Getting started

Download the [pretrained weights](https://huggingface.co/jy9394/Tetris3D) and follow the [model setup guide](configs/inference/README.md#prepare-the-model-files).

You can validate your own scene on CPU without model weights. For dataset construction, follow the [ComOb setup guide](ComOb/README.md#setup).

Use Linux, Python 3.10 and an NVIDIA GPU. The reference environment uses PyTorch 2.6.0 with CUDA 12.4 on an RTX A6000 (48 GB).

```bash
git clone https://github.com/cvlab-kaist/Tetris3D.git
cd Tetris3D
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel packaging ninja
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Prepare compatible wheels or local source trees from [Pixal3D](https://github.com/TencentARC/Pixal3D) and [TRELLIS.2](https://github.com/microsoft/TRELLIS.2). Set the variables below to their paths. The reference versions are nvdiffrast 0.4.0, CuMesh 0.0.1, FlexGEMM 1.0.0, utils3d 0.0.2 and o-voxel 0.0.1. Match the GPU architecture when compiling NATTEN (8.6 below).

```bash
python -m pip install --no-build-isolation flash-attn==2.7.3
NATTEN_CUDA_ARCH=8.6 python -m pip install --no-build-isolation natten==0.21.0
python -m pip install --no-build-isolation "$NVDIFFRAST" "$CUMESH" "$FLEXGEMM" "$UTILS3D"
python -m pip install --no-build-isolation "$O_VOXEL"
python -m pip check
```

<a id="comob"></a>

## ComOb dataset construction

[ComOb](ComOb/README.md) uses MuJoCo to settle objects in five types of interaction — stacking, leaning, touching, containing, and piled scenes. You can combine real objects with fixed geometric primitives (`primitive`) or compose scenes entirely from real objects (`object-only`).

Start with the [installation guide](ComOb/README.md#setup) and [example configuration](ComOb/configs/example.yaml). Supply your own meshes or a prepared asset pool. You can [generate and verify scenes on CPU](ComOb/README.md#generate-scenes-on-cpu) before setting up GPU rendering.

The default rendering pipeline produces one to three views per accepted target with RGB, camera-space depth, instance labels, amodal masks, and camera parameters. It also records object poses and physical relations.

The [Toys4K scene compositions](ComOb/compositions/) include object placements, relations and evaluation splits. **We will release the ComOb dataset used to train Tetris3D.**

## Inference

Choose from [14 examples](examples/), including [10 Realistic Compositional Scene inputs](examples/#realistic-compositional-scene), three MessyKitchens Hard scenes and a 3D-FRONT living room. For your own scene, follow the [inference guide](configs/inference/README.md#prepare-the-scene).

```bash
scene=examples/3dfront/living_room
inputs=(--scene "$scene/scene.json" --plan "$scene/plan.json")
python inference.py check "${inputs[@]}" --output outputs/check
CUDA_VISIBLE_DEVICES=0 python inference.py run "${inputs[@]}" \
  --models configs/models.local.json --output outputs/scene
```

Open `outputs/scene/inference/composited_scene.glb` to view the generated scene. By default the [support plane](configs/inference/README.md#support-plane) extends under occluded objects. Use `--floor-extent finite` for a bounded surface such as a tabletop.

## Training

Train sparse structure (SS) and structured latent (Shape-SLat) models in two stages. Stage 1 starts from the corresponding pretrained model and uses complete views. Stage 2 initializes from the Stage 1 weights of the same model and introduces occlusions.

> We extended training of our SS model to a total of 500k steps, using a lower learning rate for the final 100k steps.

See the [training guide](configs/training/README.md) for data preparation, sampling, geometric conditioning and augmentation.

```bash
python train.py --config configs/training/ss/stage1.json   --data corpora.json --output outputs/ss/stage1
python train.py --config configs/training/ss/stage2.json   --data corpora.json --output outputs/ss/stage2
python train.py --config configs/training/slat/stage1.json --data corpora.json --output outputs/slat/stage1
python train.py --config configs/training/slat/stage2.json --data corpora.json --output outputs/slat/stage2
```

## License and credits

See [LICENSE](LICENSE) and the [third-party notices](THIRD_PARTY_NOTICES.md). Model weights, datasets and third-party assets retain their respective licenses.

## Citation

If you find Tetris3D useful in your research, please cite:

```bibtex
@inproceedings{kim2027tetris3d,
  title     = {Tetris3D: 3D Scene Generation with Objects That Fit Together},
  author    = {Kim, Jaeyeong and Jang, Jinhyuk and Lee, Jongmin and Park, Kyehong and Kim, Seungryong},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.10539}
}
```
