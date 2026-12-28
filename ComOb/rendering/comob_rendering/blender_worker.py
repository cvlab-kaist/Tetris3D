#!/usr/bin/env python3
"""Persistent COMOB RGB render worker inside Blender 4.2.

Launched once per render slot by ``tools/render_comob_smoke.py`` (pipeline
``fast_raster_v1``) and kept alive across scenes.  It renders only the unlit
scene/target RGBA WEBPs with EEVEE-Next; final depth/instance/amodal rasters
come from the batched nvdiffrast path in ``gpu_visibility.py``.

Protocol: one JSON object per stdin line.

    {"op": "render_views", "scene_contract": ..., "target_id": ...,
     "views_json": ..., "output_dir": ...}
    {"op": "shutdown"}

Every reply is one stdout line ``[comob-worker] RESULT {...}`` (or ``READY``
after startup).  Blender's own render chatter is interleaved on stdout and
must be skipped by the reader.

Note on GPUs: EEVEE in background mode picks its OpenGL/EGL device itself and
does not honor ``CUDA_VISIBLE_DEVICES``.  Measured on this host, all workers
share one graphics device with ample headroom; the CUDA rasters are pinned
per GPU by the orchestrator instead.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import bpy

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from comob_rendering import blender_render_target as brt  # noqa: E402


def _reply(payload: dict[str, Any]) -> None:
    print("[comob-worker] RESULT " + json.dumps(payload, ensure_ascii=False), flush=True)


def _clear_staging() -> None:
    for path in brt._STAGING_DIRECTORIES:
        shutil.rmtree(path, ignore_errors=True)
    brt._STAGING_DIRECTORIES.clear()


_SCENE_FAILURE_CACHE = None


def _failure_cache():
    global _SCENE_FAILURE_CACHE
    if _SCENE_FAILURE_CACHE is None:
        # Bound to this worker's renderer identity before importing the helper.
        if brt._sha256(Path(__file__).with_name("scene_failure_cache.py")) != "f87c137028c4c6f1a6888570f6a3a156fecf32575194e6d2a2af58b535786137":
            raise RuntimeError("Qualified scene failure cache identity mismatch")
        from comob_rendering.scene_failure_cache import SceneFailureCache
        _SCENE_FAILURE_CACHE = SceneFailureCache(lambda: {
            str(path.relative_to(WORKSPACE)): brt._sha256(path)
            for path in sorted((WORKSPACE / "comob_rendering").rglob("*.py"))
        })
    return _SCENE_FAILURE_CACHE


class _SceneState:
    """One fully built render scene, reusable across targets of one contract."""

    def __init__(self, contract_path: Path, config: dict[str, Any]) -> None:
        self.contract_path = contract_path
        started = time.monotonic()
        bpy.ops.wm.read_factory_settings(use_empty=True)
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        corpus_root = contract_path.resolve().parents[3]
        shader = brt._lighting_mode(config)
        self.shader = shader
        self.lit = shader in {"uniform-lit", "backbone-random", "mixed"}
        self.config = config
        self.objects = brt._load_objects(
            contract,
            corpus_root,
            float(config["appearance"]["emission_strength"]),
            "final",
            shader,
            config["appearance"].get("surface"),
        )
        scene = bpy.context.scene
        brt._configure_color(scene, config)
        if shader in {"uniform-lit", "backbone-random"}:
            # Replaces the black, zero-strength world that the unlit contract
            # relies on; must run after _configure_color for that reason.
            brt._configure_uniform_lighting(scene, config)
        resolution = int(config["resolution"])
        scene.render.resolution_x = resolution
        scene.render.resolution_y = resolution
        scene.render.resolution_percentage = 100
        rendering = config["rendering"]
        # EEVEE always renders on the EGL default device (GPU 0) and no
        # environment variable moves it, so a run that must stay off GPU 0
        # selects CYCLES here: it honors CUDA_VISIBLE_DEVICES and therefore
        # stays on the GPU this worker was pinned to.
        self.engine = str(rendering.get("rgb_engine", "BLENDER_EEVEE_NEXT"))
        if self.engine == "CYCLES":
            self.device = brt._configure_cycles(scene, config)
        elif self.engine == "BLENDER_EEVEE_NEXT":
            scene.render.engine = "BLENDER_EEVEE_NEXT"
            scene.eevee.taa_render_samples = int(
                rendering.get("eevee_taa_samples", rendering["cycles_samples"])
            )
            self.device = "EEVEE_NEXT_EGL_DEFAULT_GPU"
        else:
            raise RuntimeError(f"unsupported rgb_engine: {self.engine!r}")
        # glTF import enables backface culling for single-sided materials.
        # Cycles ignores that flag but EEVEE honors it, which punches holes
        # into silhouettes seen from behind; the raw contract is double-sided.
        for material in bpy.data.materials:
            material.use_backface_culling = False
        self.camera = brt._camera(scene, config)
        self.scene = scene
        self.build_seconds = time.monotonic() - started

    def render_target_views(
        self, target_id: str, views: list[dict[str, Any]], output_dir: Path
    ) -> dict[str, Any]:
        if target_id not in self.objects:
            raise RuntimeError(f"target object is absent from scene: {target_id}")
        scene_dir = output_dir / "scene"
        target_dir = output_dir / "target"
        scene_dir.mkdir(parents=True, exist_ok=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        settings = self.scene.render.image_settings
        started = time.monotonic()
        scene_id = self.contract_path.parent.name
        variant = brt.resolve_lighting_variant(self.config, scene_id, target_id)
        per_view = str(variant.get("shader")) == "backbone-random"
        if self.lit and not per_view:
            # Fixed rigs are installed once per target; only the backbone rig
            # has to be rebuilt for every view.
            brt.apply_lighting_variant(self.scene, self.config, variant)
        for view in views:
            index = int(view["view_index"])
            if self.lit and per_view:
                view = dict(view)
                view["lighting_seed"] = brt.lighting_seed(
                    self.config, scene_id, target_id, index
                )
                brt.apply_lighting_variant(self.scene, self.config, variant, view)
            brt._set_camera(self.camera, view)
            brt._set_visibility(self.objects, None)
            settings.file_format = "WEBP"
            settings.color_mode = "RGBA"
            self.scene.render.filepath = str(scene_dir / f"rgb_{index:04d}.webp")
            bpy.ops.render.render(write_still=True)
            # Target RGB goes to a lossless intermediate: the orchestrator
            # replaces its alpha with the exact raster amodal mask and encodes
            # the published WEBP once, avoiding a second lossy generation.
            # Compression 0: the file is deleted right after postprocess and
            # zlib effort at 768x768 costs more than the extra bytes.
            brt._set_visibility(self.objects, target_id)
            settings.file_format = "PNG"
            settings.color_mode = "RGBA"
            settings.compression = 0
            self.scene.render.filepath = str(target_dir / f"raw_rgba_{index:04d}.png")
            bpy.ops.render.render(write_still=True)
        return {
            "view_count": len(views),
            "render_seconds": time.monotonic() - started,
        }


def _arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args(argv)


def main() -> None:
    args = _arguments()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    state: _SceneState | None = None
    print(
        "[comob-worker] READY "
        + json.dumps({"engine": str(config["rendering"].get("rgb_engine", "BLENDER_EEVEE_NEXT")), "pid": os.getpid()}),
        flush=True,
    )
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            job = json.loads(line)
        except json.JSONDecodeError:
            _reply({"ok": False, "error_type": "protocol", "error": f"invalid job line: {line[:200]}"})
            continue
        operation = job.get("op")
        if operation == "shutdown":
            _reply({"ok": True, "op": "shutdown"})
            break
        if operation != "render_views":
            _reply({"ok": False, "error_type": "protocol", "error": f"unsupported op: {operation!r}"})
            continue
        building = False
        failure_snapshot = None
        try:
            contract_path = Path(job["scene_contract"]).resolve()
            reused = state is not None and state.contract_path == contract_path
            if not reused:
                state = None
                _clear_staging()
                cache = _failure_cache()
                failure_snapshot = cache.snapshot(contract_path, config)
                cached = cache.get(failure_snapshot)
                if cached is not None:
                    cached["output_dir"] = job.get("output_dir")
                    _reply(cached)
                    continue
                building = True
                state = _SceneState(contract_path, config)
                building = False
                cache.clear()
            selection = json.loads(
                Path(job["views_json"]).read_text(encoding="utf-8")
            )
            result = state.render_target_views(
                str(job["target_id"]),
                selection["selected"],
                Path(job["output_dir"]),
            )
            result.update(
                {
                    "ok": True,
                    "op": "render_views",
                    "output_dir": job["output_dir"],
                    "scene_reused": reused,
                    "scene_build_seconds": 0.0 if reused else state.build_seconds,
                }
            )
            _reply(result)
        except Exception as exc:  # noqa: BLE001 - worker must survive job failures
            state = None
            _clear_staging()
            payload = {
                    "ok": False,
                    "op": "render_views",
                    "output_dir": job.get("output_dir"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(limit=8),
                }
            if building:
                _failure_cache().remember(failure_snapshot, payload)
            _reply(payload)
    _clear_staging()


if __name__ == "__main__":
    main()
