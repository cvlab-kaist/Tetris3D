from __future__ import annotations

import gc
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext


def checkpoint_label(selection) -> str:
    """Never label an EMA comparison as RAW in console or exported galleries."""
    kind = f"EMA {selection.ema_rate:g}" if selection.kind == "ema" else "RAW"
    return kind if selection.step is None else f"{kind} / step {selection.step}"


def export_mesh(mesh_gpu, destination, matrix):
    from scripts import slat_sampling as shared

    return _write_mesh(*shared._mesh_arrays(mesh_gpu), destination, matrix)


def _write_mesh(vertices, faces, destination, matrix):
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(destination / "local.glb")
    mesh.apply_transform(matrix)
    mesh.export(destination / "world.glb")
    return {"vertices": len(vertices), "faces": len(faces), "bounds_world": mesh.bounds.tolist()}


class Runtime:
    """Reuse the frozen modules across objects, with optional CPU offload."""

    def __init__(self, args, selection, config, profile, *, resident=False, provider=None):
        import torch

        from scripts import slat_sampling as shared

        self.args, self.config, self.profile = args, config, profile
        self.device = torch.device("cuda:0")
        validation = getattr(args, "checkpoint_validation", "native-family")
        print(
            f"[SLAT LOAD] {checkpoint_label(selection)}; validation={validation}; strict-loading on CPU",
            flush=True,
        )
        options = {"checkpoint_validation": validation} if validation != "native-family" else {}
        self.model, self.receipt, self.gates = shared._load_denoiser(
            config, selection, device="cpu", **options
        )
        print(
            f"[SLAT LOAD OK] {selection.checkpoint}; {checkpoint_label(selection)}; strict=True",
            flush=True,
        )
        self.decoder = None
        self.resident = resident
        self.provider = provider
        if resident:
            self.model.to(self.device)
        self.conditioner = None

    def run(
        self, prepared, seed, output, *, image_context=None, initial_noise=None, mesh_exporter=None
    ):
        import numpy as np
        import torch
        from pixal3d.inference.mesh_postprocess import postprocess_mesh

        from scripts import slat_sampling as shared

        sample = prepared.sample
        if image_context is None:
            print("[SLAT IMAGE] on-the-fly DINO/NAF visible-only input", flush=True)
            if self.conditioner is None:
                self.conditioner = shared._load_image_conditioner(
                    self.config,
                    allow_model_download=self.args.allow_model_download,
                    provider=self.provider,
                )
                if self.resident:
                    self.conditioner.to(self.device)
            context = shared._extract_image_context(
                sample,
                device=self.device,
                conditioner=self.conditioner,
                resident=self.resident,
            )
        else:
            print(
                "[SLAT IMAGE] shared fixed-crop DINO/NAF context (support-only comparison)", flush=True
            )
            context = image_context
        np.savez_compressed(
            output / "image_validity.npz",
            **{
                k: context[k].cpu().numpy()
                for k in (
                    "global_image_valid_weight",
                    "proj_dino_valid_weight",
                    "proj_naf_valid_weight",
                )
            },
        )
        roles = {}
        if not self.resident:
            self.model.to(self.device)
        noise_override = {} if initial_noise is None else {"initial_noise": initial_noise}
        with torch.no_grad():
            normalized = shared._sample_shape_slat(
                sample,
                context,
                self.model,
                sampler_profile=self.profile,
                seed=seed,
                device=self.device,
                tqdm_desc=(
                    "GT SS"
                    if getattr(self.args, "ss_source", "generated") == "gt-mesh"
                    else "Generated SS"
                )
                + " → Shape-SLat",
                stats_out=roles,
                **noise_override,
            )
        del context
        if not self.resident:
            self.model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
        data_args = self.config["dataset"]["args"]
        norm = data_args.get("child_args", data_args)["normalization"]
        latent = normalized * torch.tensor(norm["std"]).reshape(1, 32) + torch.tensor(
            norm["mean"]
        ).reshape(1, 32)
        if not torch.isfinite(latent).all():
            raise RuntimeError("nonfinite generated SLat")
        np.savez_compressed(
            output / "slat.npz",
            coords=sample["coords"].numpy(),
            normalized_features=normalized.numpy(),
            features=latent.numpy(),
        )
        print("[SLAT DECODE] released shape decoder, output resolution 1024", flush=True)
        if self.decoder is None:
            self.decoder, _ = shared._load_decoder(shared.DEFAULT_DECODER_PREFIX, device="cpu")
            self.decoder.to(self.device)
        elif not self.resident:
            self.decoder.to(self.device)
        sparse = shared._sparse_tensor(sample["coords"], latent, 32, device=self.device)
        with torch.no_grad():
            mesh = self.decoder(sparse)[0]
        del sparse
        if not self.resident:
            self.decoder.cpu()
            gc.collect()
        # CuMesh uses its own workspace outside the torch allocator.
        torch.cuda.empty_cache()
        for name in ("raw", "decimated"):
            (output / name).mkdir()
        exporter = export_mesh if mesh_exporter is None else mesh_exporter
        print(f"[SLAT] Exporting raw mesh ({len(mesh.faces):,} faces)", flush=True)
        parallel = self.resident and mesh_exporter is None
        pool = ThreadPoolExecutor(max_workers=1) if parallel else nullcontext()
        with pool as worker:
            if parallel:
                # The CPU snapshot must finish before in-place GPU postprocessing.
                pending = worker.submit(
                    _write_mesh,
                    *shared._mesh_arrays(mesh),
                    output / "raw",
                    prepared.local_to_world.copy(),
                )
            else:
                raw = exporter(mesh, output / "raw", prepared.local_to_world)

            print(
                f"[SLAT] Postprocessing mesh (target {self.args.decimation_target:,} faces)",
                flush=True,
            )
            postprocessing = postprocess_mesh(
                mesh,
                target_faces=self.args.decimation_target,
                fill_holes=not self.args.no_fill_holes,
                remesh=self.args.remesh,
                band=self.args.remesh_band,
                project_back=self.args.remesh_project,
            )
            print(f"[SLAT] Exporting final mesh ({len(mesh.faces):,} faces)", flush=True)
            decimated = exporter(mesh, output / "decimated", prepared.local_to_world)
            if parallel:
                raw = pending.result()
        del mesh
        if not self.resident:
            gc.collect()
            torch.cuda.empty_cache()
        return {
            "seed": seed,
            "amodal_roles": roles,
            "sampler": self.profile,
            "raw": raw,
            "decimated": decimated,
            "remesh": self.args.remesh,
            "decimation_target": self.args.decimation_target,
            "fill_holes": not self.args.no_fill_holes,
            "mesh_postprocess_dir": "decimated",
            "postprocessing": postprocessing,
        }
