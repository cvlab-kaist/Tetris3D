"""Generate a scene autoregressively from explicit user-supplied relationships."""

import gc
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .context_proxy import clear_scene_cache, generated_context, proxy_arrays
from .contract import (
    SUPPORT_INSTANCE,
    SUPPORT_SOURCE,
    read,
    relation_bindings,
    sha,
    write,
)
from .floor import support_preview
from .frozen_geometry import crop_support_for_step, prepare_fixed_cube


def seed_for(scene, object_key):
    token = "/".join([scene["dataset"], scene["scene"], scene["frame"], object_key])
    return (
        int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "little") + scene["seed"]
    ) & 0x7FFFFFFF


def link(source, destination):
    """Publish an absolute link, preserving cross-mount input identity."""
    source, destination = Path(source), Path(destination)
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise ValueError("Conflicting output link: " + str(destination))
    elif destination.exists():
        if destination.resolve() != source.resolve():
            raise ValueError("Conflicting output: " + str(destination))
    else:
        destination.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def verify_exact_depth(condition):
    """Assert the actual model depth tensors match a fresh sparse-depth splat."""
    from pixal3d.exact_depth_floor_v1.geometry import build_exact_surface_field

    prepared = condition.prepared
    request = prepared.request
    exact = build_exact_surface_field(
        scene_depth=request.metric_depth,
        visible_mask=request.segmentation == request.target_instance_id,
        intrinsics=request.intrinsics,
        cam2world=request.cam2world,
        local_to_world=prepared.geometry.local_to_world.detach().cpu().numpy(),
    )
    parity = {}
    for name in ("depth_valid_mask", "surface_offset_cells", "ray_direction_local"):
        actual = condition.cond[name].detach().cpu().numpy()
        expected = getattr(exact, name).reshape(actual.shape)
        parity[name] = bool(actual.dtype == expected.dtype and np.array_equal(actual, expected))
    if not all(parity.values()):
        raise ValueError("Actual model depth differs from requested evidence: " + repr(parity))
    return dict(passed=True, exact_cells=int(exact.depth_valid_mask.sum()), bitwise_equal=parity)


def save_ss(folder, generation, condition, metadata):
    """Keep resume tensors and actual condition evidence; omit bulky voxel GLBs."""
    folder.mkdir(parents=True, exist_ok=False)
    tensors = folder / "tensors"
    tensors.mkdir()
    names = (
        "global_image_valid_weight",
        "image_valid_weight",
        "depth_valid_mask",
        "surface_offset_cells",
        "ray_direction_local",
        "context_surface_usdf",
        "context_surface_direction",
        "context_surface_normal",
        "context_surface_cfg_keep",
        "physical_attribute_ids",
        "physical_attribute_valid_mask",
        "physical_relation_cfg_mask",
    )
    np.savez_compressed(
        tensors / "model_condition_masks.npz",
        **{key: condition.cond[key].detach().cpu().numpy() for key in names if key in condition.cond},
    )
    arrays = {
        key: getattr(generation, key).detach().cpu().numpy()
        for key in ("occupancy_r64", "occupancy_r32", "coords_r32")
    }
    for key in ("initial_noise", "latent_r16"):
        arrays[key] = getattr(generation, key).detach().float().cpu().numpy()
    for key in ("raw_occupancy_r64", "verified_material_mask_r64"):
        if getattr(generation, key) is not None:
            arrays[key] = getattr(generation, key).detach().cpu().numpy()
    np.savez_compressed(tensors / "ss_generation.npz", **arrays)
    write(
        folder / "manifest.json",
        dict(
            **metadata,
            complete=True,
            ss_generation=generation.audit,
            condition_audit=condition.audit,
            optional_ss_voxel_preview_omitted=True,
        ),
    )


class Runtime:
    def __init__(self, plan, gpu, *, memory_mode="auto"):
        import torch
        from pixal3d.inference.contracts import SpatialInferenceSpec
        from pixal3d.modules.slat_surface_field import SurfaceFieldSpec
        from scripts import continue_ss_to_slat as slat
        from scripts import slat_sampling as shared
        from scripts import ss_conditioning as complete
        from scripts import ss_sampling as ss5

        self.plan, self.gpu = plan, gpu
        if memory_mode not in {"auto", "resident", "offload"}:
            raise ValueError("Invalid inference memory mode")
        free_mib = torch.cuda.mem_get_info(0)[0] // 2**20
        self.resident = memory_mode == "resident" or (memory_mode == "auto" and free_mib >= 41000)
        mode = "resident" if self.resident else "offload"
        self.memory_mode = mode
        print(f"[Memory] {mode} ({free_mib} MiB free at startup)", flush=True)
        self.ss5, self.complete, self.slat = ss5, complete, slat
        self.config = read(plan["ss_config"])
        self.slat_config = read(plan["slat_config"])
        self.config["trainer"]["args"]["conditioning"]["image_cond_model"]["args"]["snapshot"] = plan[
            "dino"
        ]
        self.slat_config["trainer"]["args"]["image_cond_model"]["args"]["dino_snapshot"] = plan["dino"]
        ss5.DEFAULT_DECODER_CONFIG = Path(plan["ss_decoder"] + ".json")
        ss5.DEFAULT_DECODER_WEIGHTS = Path(plan["ss_decoder"] + ".safetensors")
        shared.DEFAULT_DECODER_PREFIX = Path(plan["slat_decoder"])
        selected_checkpoint = Path(plan["ss_checkpoint"]).resolve()
        self.bundle = SimpleNamespace(
            checkpoint=selected_checkpoint,
            run_dir=selected_checkpoint.parent,
            resolved_config=Path(plan["ss_config"]).resolve(strict=True),
            step=(
                None if selected_checkpoint.suffix == ".safetensors"
                else int(selected_checkpoint.stem.rsplit("_step", 1)[1])
            ),
            family_receipt=None,
            checkpoint_validation="state-dict",
        )
        complete._validate_training_config(self.config, inference_mode="natural_stage2")
        ss5._validate_checkpoint_family(self.bundle)
        self.model, self.decoder, self.conditioner, self.ss_receipt = ss5._load_runtime(
            self.bundle, self.config, "cuda:0"
        )
        if self.resident:
            self.model.to("cuda:0")
            self.decoder.to("cuda:0")
        spatial = self.config["models"]["denoiser"]["args"]["spatial_control"]
        self.spec = SpatialInferenceSpec(
            variant="rayfill_depth_B",
            use_depth=True,
            use_occupancy=False,
            occlusion_null_capability=spatial["occlusion_null_capability"],
            occlusion_feature_mode=spatial["occlusion_feature_mode"],
        )
        self.slat_args = SimpleNamespace(
            checkpoint=Path(plan["slat_checkpoint"]),
            resolved_config=Path(plan["slat_config"]),
            family_receipt=None,
            checkpoint_validation="state-dict",
            allow_model_download=False,
            steps=12,
            guidance_strength=7.5,
            guidance_rescale=0.5,
            guidance_interval=(0.6, 1.0),
            rescale_t=3.0,
            decimation_target=1000000,
            remesh=True,
            remesh_band=1.0,
            remesh_project=0.0,
            no_fill_holes=False,
            ss_source="generated",
        )
        self.selection = shared._resolve_checkpoint(self.slat_args)
        self.profile = shared._resolve_sampler_profile(self.slat_args, self.slat_config)
        self.field_spec = SurfaceFieldSpec.from_value(
            self.slat_config["models"]["denoiser"]["args"]["surface_field_control"],
            nominal_grid_resolution=64,
        )
        self.sampler = dict(
            steps=12,
            guidance_strength=7.5,
            guidance_rescale=0.7,
            guidance_interval=(0.6, 1.0),
            rescale_t=5.0,
        )
        self.slat_runtime = None
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def run(self, task):
        from .late_conditioning import Audit

        with Audit(Path(task["output"]).parent) as audit:
            audit.callback(clear_scene_cache)
            audit.apply_ss(self.model)
            if self.slat_runtime is not None:
                audit.audit_slat(self.slat_runtime.model)
            with ThreadPoolExecutor(max_workers=1) as worker:
                self._run_scene(task, worker, audit)
            audit.finish()

    def _run_scene(self, task, worker, audit_hooks):
        import torch
        import trimesh
        from pixal3d.inference.bounded_surface_query import (
            build_bounded_inference_field,
        )
        from pixal3d.inference.cfg_audit import InferenceCfgAudit
        from pixal3d.inference.occluded_amodal import (
            LiveOccludedAmodalMesh,
            create_occluded_amodal_live_request,
        )
        from pixal3d.inference.slat_continuation import (
            coords_from_ss_occupancy,
            floor_source,
            prepare_slat_input,
        )
        from pixal3d.utils.slat_surface_field_geometry import SurfaceSourceMesh
        from scripts.surface_condition import (
            _build_3dfront_nearest_surface_condition,
        )
        from scripts.generated_context import (
            attach_generated_field,
            build_generated_field,
            publish_prefix_scene,
        )

        scene = read(task["scene_file"])
        root = Path(task["output"])
        root.mkdir(parents=True, exist_ok=True)
        write(root / "ss_load.json", self.ss_receipt)
        prepared_root = Path(scene["folder"])
        for path, expected in task["pinned_inputs"].items():
            if sha(path) != expected:
                raise ValueError("Prepared input changed: " + path)
        run_identity = hashlib.sha256(
            json.dumps(dict(task=task, plan=self.plan), sort_keys=True).encode()
        ).hexdigest()
        if (root / "run_identity.json").exists():
            if read(root / "run_identity.json")["sha256"] != run_identity:
                raise ValueError("Output belongs to a different input/protocol; use a new output root")
        else:
            write(root / "run_identity.json", dict(sha256=run_identity, task=task, plan=self.plan))
        graph = read(prepared_root / "generation_plan.json")
        frame = read(scene["support_frame"])
        rgb = np.asarray(Image.open(scene["rgb"]).convert("RGB"))
        raw = np.load(scene["depth"], allow_pickle=False)
        labels = np.asarray(Image.open(scene["instance_labels"])).astype(np.int32)
        camera, k = np.array(frame["cam2world_opengl"]), np.array(scene["K"])
        support_vertices, support_faces = np.array(frame["vertices_world"]), np.array(frame["faces"])
        infinite = frame["extent"] == "infinite"
        floor_z = float(support_vertices[0, 2]) if infinite else None
        support_path = root / "support_plane_world.glb"
        if not support_path.exists():
            preview = support_vertices
            if infinite:
                cubes = []
                for key in graph["generation_order"]:
                    audit = read(Path(task["preflight"]) / key / "geometry_audit.json")
                    cubes.append(np.asarray(audit["full_depth_cube_local_to_world"]))
                preview = support_preview(support_vertices, cubes)
            mesh = trimesh.Trimesh(vertices=preview, faces=support_faces, process=False)
            mesh.visual.face_colors = [105, 165, 205, 255]
            mesh.export(support_path)
        if not infinite:
            published = trimesh.load(support_path, force="scene", process=False).to_geometry()
            support_vertices, support_faces = np.asarray(published.vertices), np.asarray(published.faces)
            support_live = LiveOccludedAmodalMesh.create(
                instance_id=SUPPORT_INSTANCE, vertices_world=support_vertices, faces=support_faces
            )
            support_source = SurfaceSourceMesh(SUPPORT_SOURCE, support_vertices, support_faces, np.eye(4))
        support_receipt = dict(
            instance_id=SUPPORT_INSTANCE,
            object_id=SUPPORT_SOURCE,
            mesh_path=str(support_path),
            sha256=sha(support_path),
            source=scene["floor_method"] + "_support_plane",
            extent=frame["extent"],
            floor_z_world=floor_z,
            mesh_role="preview" if infinite else "conditioning",
        )
        link(prepared_root, root / "input")
        pending_proxy = None
        completed = []
        objects = {obj["object_key"]: obj for obj in scene["objects"]}
        for rank, step in enumerate(graph["steps"]):
            if step["rank"] != rank:
                raise ValueError("Non-contiguous generation plan")
            obj = objects[step["object_key"]]
            variant = task["variant"]
            output = root / step["object_key"]
            output.mkdir(exist_ok=True)
            result_file = output / "result.json"
            if result_file.exists() and read(result_file).get("complete"):
                result = read(result_file)
                if (
                    result.get("run_identity") != run_identity
                    or sha(result["decimated_world"]) != result["decimated_sha256"]
                ):
                    raise ValueError("Completed generated context no longer matches this run")
                completed.append(result)
                continue
            write(
                root / "status.json",
                dict(
                    phase="running",
                    variant=variant,
                    completed=len(completed),
                    total=len(graph["steps"]),
                    current=step["object_key"],
                    gpu=self.gpu,
                    complete=False,
                ),
            )
            print("RUN", scene["dataset"], scene["scene"], variant, step["object_key"], flush=True)
            with np.load(obj["depth_indices"], allow_pickle=False) as arrays:
                full_ids, selected_ids = arrays["full"], arrays[variant]
            full_depth = np.zeros_like(raw, dtype=np.float32)
            selected_depth = np.zeros_like(raw, dtype=np.float32)
            full_depth.ravel()[full_ids] = raw.ravel()[full_ids]
            selected_depth.ravel()[selected_ids] = raw.ravel()[selected_ids]

            def request(depth):
                return create_occluded_amodal_live_request(
                    scene_id=scene["scene"],
                    object_id=step["object_key"],
                    view_index=int(scene["frame"].removeprefix("img_")),
                    scene_rgb=rgb,
                    segmentation=labels,
                    metric_depth=depth,
                    intrinsics=k,
                    cam2world=camera,
                    target_instance_id=obj["instance_id"],
                    instance_inventory=(obj["instance_id"],),
                    scene_meshes=(),
                )

            req = request(selected_depth)
            crop_support, crop_parents = crop_support_for_step(labels, step, task["crop_mode"])
            prepared, geometry_audit = prepare_fixed_cube(
                request(full_depth),
                req,
                self.spec,
                fraction=task["ratio"],
                crop_scale=task["crop_scale"],
                crop_support_mask=crop_support,
                floor_relation=step["contexts"][0]["relation"],
                support_vertices_world=support_vertices,
            )
            geometry_audit.update(crop_mode=task["crop_mode"], crop_parent_ids=crop_parents)
            matrix = prepared.geometry.local_to_world.numpy()
            preflight = read(Path(task["preflight"]) / step["object_key"] / "geometry_audit.json")
            assert preflight["passed"]
            assert np.array_equal(matrix, np.array(preflight["full_depth_cube_local_to_world"]))
            assert np.array_equal(
                prepared.crop_box_pixel_edges, np.array(preflight["final_crop_box_pixel_edges"])
            )
            assert preflight["condition_depth_pixels"] == geometry_audit["condition_depth_pixels"]
            if pending_proxy is not None:
                pending_proxy.result()
                pending_proxy = None
            meshes, sources, receipts = generated_context(completed, obj["instance_id"])
            if infinite:
                # Every R64 query projects inside this patch, including the distance band.
                patch = floor_source(matrix, floor_z, self.field_spec.tau_cells)
                support_source = replace(patch, source_id=SUPPORT_SOURCE)
            else:
                meshes.insert(0, support_live)
            sources.insert(0, support_source)
            receipts.insert(0, support_receipt)
            ss_relations, slat_relations = relation_bindings(step, [s.source_id for s in sources])
            expected = [s["object_key"] for s in graph["steps"][:rank]]
            if [r["object_id"] for r in completed] != expected or [s.source_id for s in sources] != [
                SUPPORT_SOURCE,
                *expected,
            ]:
                raise ValueError("Expected the support plane and exactly the generated predecessors")
            field, relation = build_generated_field(
                meshes, obj["instance_id"], matrix, self.config, ss_relations,
                floor_z_world=floor_z,
            )
            link(prepared_root / obj["object_key"], output / "input")
            Image.fromarray(prepared.crop_rgb_512).save(output / "ss_input_512.png")
            Image.fromarray(prepared.scene_rgb_1024).save(output / "ss_scene_input_1024.png")
            Image.fromarray((labels == obj["instance_id"]).astype(np.uint8) * 255).save(
                output / "target_mask.png"
            )
            Image.fromarray((selected_depth > 0).astype(np.uint8) * 255).save(
                output / "depth_condition_mask.png"
            )
            Image.fromarray(crop_support.astype(np.uint8) * 255).save(output / "bbox_support_mask.png")
            np.savez_compressed(
                output / "geometry.npz",
                local_to_world=matrix,
                cam2world=camera,
                intrinsics=k,
                ss_full_to_crop=prepared.full_to_crop,
            )
            audit = dict(
                geometry=geometry_audit,
                variant=variant,
                relation_step=step,
                context=receipts,
                depth_source="user_supplied",
                gt_context_used=False,
                source_depth=scene["depth"],
                depth_ratio=task["ratio"],
                reliable_depth=task["reliable"],
                relation_source=self.plan["relation_source"],
                all_previous_generated_contexts=True,
                context_count=len(receipts),
                generation_rank=step["rank"],
                frozen_predecessors=False,
                preflight_geometry_matches=True,
            )
            write(output / "input_audit.json", audit)
            seed = seed_for(scene, obj["object_key"])
            ss_output = output / "ss"
            if not (ss_output / "manifest.json").exists():
                if ss_output.exists():
                    raise ValueError("Incomplete SS artifact needs review: " + str(ss_output))
                if not self.resident:
                    self.ss5._activate_conditioner(self.conditioner, torch)
                base = _build_3dfront_nearest_surface_condition(
                    prepared,
                    self.conditioner.provider,
                    device="cuda:0",
                    exact_config=self.config,
                    model=self.model,
                    relation_by_instance_id={},
                    allow_missing_target_mesh=True,
                )
                condition = attach_generated_field(base, field, relation, receipts)
                condition = replace(
                    condition,
                    audit=dict(
                        condition.audit,
                        nearest_surface_relation_source=self.plan["relation_source"],
                        floor_method=scene["floor_method"],
                        ss_relation_by_instance=ss_relations,
                        slat_relation_by_source=slat_relations,
                    ),
                )
                del base
                condition = self.complete._attach_stage2_amodal_roles(condition, self.model)
                write(output / "actual_depth_tensor_parity.json", verify_exact_depth(condition))
                actual = condition.cond["physical_attribute_ids"].detach().cpu().numpy().reshape(-1)
                if not np.array_equal(actual, relation["physical_attribute_ids"].reshape(-1)):
                    raise ValueError("Actual SS relation tensor differs from input dependency field")
                with InferenceCfgAudit(self.model, family="ss", profile=self.sampler) as cfg:
                    generation, condition = self.complete._sample_ss(
                        condition,
                        model=self.model,
                        decoder=self.decoder,
                        conditioner=self.conditioner,
                        device="cuda:0",
                        seed=seed,
                        sampler=self.sampler,
                        torch=torch,
                        resident=self.resident,
                    )
                save_ss(
                    ss_output,
                    generation,
                    condition,
                    dict(
                        seed=seed,
                        scene=scene["scene"],
                        object_id=obj["object_key"],
                        ss_checkpoint=self.plan["ss_checkpoint"],
                        ss_weights=self.plan["ss_weights"],
                        run_identity=run_identity,
                    ),
                )
                write(ss_output / "cfg_audit.json", cfg.report())
                del generation, condition
            elif read(ss_output / "manifest.json")["run_identity"] != run_identity:
                raise ValueError("SS resume provenance differs")
            with np.load(ss_output / "tensors/ss_generation.npz", allow_pickle=False) as data:
                coords = coords_from_ss_occupancy(data["occupancy_r64"])
            slat_prepared = prepare_slat_input(
                coords=coords,
                scene_rgb=rgb,
                segmentation=labels,
                target_instance_id=obj["instance_id"],
                instance_inventory=(obj["instance_id"],),
                target_id=obj["object_key"],
                local_to_world=matrix,
                cam2world=camera,
                intrinsics=k,
                ss_full_to_crop=prepared.full_to_crop,
                sources=sources,
                field_spec=self.field_spec,
                crop_mode="ss-projected",
                relation_by_source=slat_relations,
                surface_field_builder=partial(
                    build_bounded_inference_field,
                    progress=lambda message: print("[SLAT FIELD]", message, flush=True),
                ),
            )
            if not np.array_equal(matrix, slat_prepared.local_to_world):
                raise ValueError("SLat unexpectedly changed the SS cube")
            slat_prepared.audit["floor_extent"] = frame["extent"]
            slat_output = output / "slat"
            slat_output.mkdir(exist_ok=True)
            Image.fromarray(slat_prepared.crop_rgb_512).save(slat_output / "slat_input_512.png")
            np.savez_compressed(
                slat_output / "conditioning.npz",
                **{key: val.numpy() for key, val in slat_prepared.sample.items() if key != "cond"},
                local_to_world=matrix,
                full_to_crop=slat_prepared.full_to_crop,
            )
            write(slat_output / "input_audit.json", slat_prepared.audit)
            if self.slat_runtime is None:
                self.slat_runtime = self.slat.Runtime(
                    self.slat_args,
                    self.selection,
                    self.slat_config,
                    self.profile,
                    resident=self.resident,
                    provider=self.conditioner.provider if self.resident else None,
                )
                audit_hooks.audit_slat(self.slat_runtime.model)
            write(root / "slat_load.json", self.slat_runtime.receipt)
            with InferenceCfgAudit(self.slat_runtime.model, family="slat", profile=self.profile) as cfg:
                result = self.slat_runtime.run(slat_prepared, seed, slat_output)
            write(slat_output / "manifest.json", result)
            write(slat_output / "cfg_audit.json", cfg.report())
            mesh_path = slat_output / "decimated/world.glb"
            link(mesh_path, output / "object.glb")
            receipt = dict(
                object_id=obj["object_key"],
                instance_id=obj["instance_id"],
                rank=step["rank"],
                seed=seed,
                complete=True,
                run_identity=run_identity,
                decimated_world=str(mesh_path),
                decimated_sha256=sha(mesh_path),
                context=receipts,
                physical_dependency_step=step,
            )
            write(result_file, receipt)
            completed.append(receipt)
            if rank + 1 < len(graph["steps"]):
                # Stage the next context from the exact GLB used by the synchronous path.
                if self.resident:
                    pending_proxy = worker.submit(proxy_arrays, mesh_path, receipt["decimated_sha256"])
                publish_prefix_scene(completed, root / "composited_scene.glb")
                publish_prefix_scene(
                    [dict(object_id=SUPPORT_SOURCE, decimated_world=str(support_path)), *completed],
                    root / "composited_scene_with_support.glb",
                )
            del (
                slat_prepared,
                prepared,
                req,
                meshes,
                sources,
                field,
                relation,
                full_depth,
                selected_depth,
            )
            if not self.resident:
                gc.collect()
                torch.cuda.empty_cache()
        if pending_proxy is not None:
            pending_proxy.result()
        publish_prefix_scene(completed, root / "composited_scene.glb")
        publish_prefix_scene(
            [dict(object_id=SUPPORT_SOURCE, decimated_world=str(support_path)), *completed],
            root / "composited_scene_with_support.glb",
        )
        write(
            root / "status.json",
            dict(
                phase="complete",
                complete=True,
                gpu=self.gpu,
                memory_mode=self.memory_mode,
                completed=len(completed),
                total=len(graph["steps"]),
                variant=task["variant"],
            ),
        )
