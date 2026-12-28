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
- [ ] Release inference code and a runnable single-image example.
- [ ] Release training and evaluation code with configurations.
- [x] Release the [ComOb dataset construction code](ComOb/).
- [ ] Release the ComOb dataset used to train Tetris3D and the scene compositions.
- [ ] Release pretrained model checkpoints.

<a id="news"></a>

## 📰 News

- **2026-12-28** — We released the [ComOb construction pipeline](ComOb/) for physics-based scene generation and RGB-D rendering.
- **2026-10** — The [project page](https://cvlab-kaist.github.io/Tetris3D/) and examples are available.
- **2026-10-07** — Our [arXiv preprint](https://arxiv.org/abs/2610.10539) is available.

<a id="getting-started"></a>

## 🚀 Getting started

The [ComOb construction code](ComOb/) is available now. Training code, inference code, and pretrained checkpoints are coming soon.

```bash
git clone https://github.com/cvlab-kaist/Tetris3D.git
cd Tetris3D/ComOb
```

<a id="comob"></a>

## ComOb dataset construction

[ComOb](ComOb/README.md) uses MuJoCo to settle objects in five types of interaction — stacking, leaning, touching, containing, and piled scenes. You can combine real objects with fixed geometric primitives (`primitive`) or compose scenes entirely from real objects (`object-only`).

Start with the [installation guide](ComOb/README.md#setup) and [example configuration](ComOb/configs/example.yaml). Supply your own meshes or a prepared asset pool. You can [generate and verify scenes on CPU](ComOb/README.md#generate-scenes-on-cpu) before setting up GPU rendering.

The default rendering pipeline produces one to three views per accepted target with RGB, camera-space depth, instance labels, amodal masks, and camera parameters. It also records object poses and physical relations.

**We will release the ComOb dataset used to train Tetris3D.** The download link will appear here.

## Inference

🚧 To be updated

## Training

🚧 To be updated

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
