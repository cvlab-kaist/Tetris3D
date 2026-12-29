import os
import json
from typing import *
import numpy as np
import torch
from .components import ImageConditionedMixin, ViewImageConditionedMixin
from ..modules.sparse import SparseTensor
from .structured_latent import SLatVisMixin, SLat
from ..utils.data_utils import load_balanced_group_indices
from .slat_surface_field_sidecar import (
    SLatSurfaceFieldDataError,
    SealedSurfaceFieldIndex,
    SurfaceFieldLogicalKey,
    array_payload_sha256,
    dataset_adapter_identity_digest,
    load_surface_field_sidecar,
    validate_dataset_adapter_identity,
)
from ..modules.slat_surface_field import (
    SurfaceFieldSpec,
    current_query_runtime_identity_digest,
)


class SLatShapeVisMixin(SLatVisMixin):
    def _loading_slat_dec(self):
        if self.slat_dec is not None:
            return
        from .. import models

        if self.slat_dec_path is not None:
            cfg = json.load(open(os.path.join(self.slat_dec_path, 'config.json'), 'r'))
            decoder = getattr(models, cfg['models']['decoder']['name'])(**cfg['models']['decoder']['args'])
            ckpt_path = os.path.join(self.slat_dec_path, 'ckpts', f'decoder_{self.slat_dec_ckpt}.pt')
            decoder.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
        else:
            decoder = models.from_pretrained(self.pretrained_slat_dec)
        decoder.set_resolution(self.resolution)
        self.slat_dec = decoder.cuda().eval()

    @torch.no_grad()
    def visualize_sample(
        self,
        x_0: Union[SparseTensor, dict],
        camera_angle_x: Optional[torch.Tensor] = None,
        camera_distance: Optional[torch.Tensor] = None,
        mesh_scale: Optional[torch.Tensor] = None,
    ):
        """
        Visualize shape samples.

        Args:
            x_0: SparseTensor or dict containing 'x_0'
            camera_angle_x: Optional [B] camera FOV angle in radians
            camera_distance: Optional [B] camera distance for GT view rendering
            mesh_scale: Optional [B] mesh scale factor for coordinate alignment

        Returns:
            dict with:
                'multiview': [B, 3, 1024, 1024] - 4 fixed views rendered in 2x2 grid (normal)
                'gt_view': [B, 3, 512, 512] - GT camera view (if camera params provided)
        """
        import utils3d
        from ..utils.render_utils import (
            get_renderer,
            yaw_pitch_r_fov_to_extrinsics_intrinsics,
        )

        x_0 = x_0 if isinstance(x_0, SparseTensor) else x_0['x_0']
        reps = self.decode_latent(x_0.cuda())

        yaw = [0, np.pi/2, np.pi, 3*np.pi/2]
        yaw_offset = -16 / 180 * np.pi
        yaw = [y + yaw_offset for y in yaw]
        pitch = [20 / 180 * np.pi for _ in range(4)]
        fixed_exts, fixed_ints = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaw, pitch, 2, 30)

        has_gt_camera = (
            camera_angle_x is not None and
            camera_distance is not None and
            mesh_scale is not None
        )

        renderer = get_renderer(reps[0])
        multiview_images = []
        gt_view_images = []

        for i, representation in enumerate(reps):
            image = torch.zeros(3, 1024, 1024).cuda()
            tile = [2, 2]

            verts = representation.vertices
            faces = representation.faces
            if verts.shape[0] == 0 or faces.shape[0] == 0:
                print(f"[visualize_sample] Warning: sample {i} has empty mesh, skipping")
                multiview_images.append(image)
                continue
            if faces.max() >= verts.shape[0]:
                print(f"[visualize_sample] Warning: sample {i} has out-of-bound face indices "
                      f"(max face idx={faces.max().item()}, num verts={verts.shape[0]}), skipping")
                multiview_images.append(image)
                continue
            if torch.isnan(verts).any() or torch.isinf(verts).any():
                print(f"[visualize_sample] Warning: sample {i} has NaN/Inf vertices, skipping")
                multiview_images.append(image)
                continue

            try:
                for j, (ext, intr) in enumerate(zip(fixed_exts, fixed_ints)):
                    res = renderer.render(representation, ext, intr)
                    image[:, 512 * (j // tile[1]):512 * (j // tile[1] + 1), 512 * (j % tile[1]):512 * (j % tile[1] + 1)] = res['normal']
            except RuntimeError as e:
                print(f"[visualize_sample] Warning: render failed for sample {i}: {e}")
                image = torch.zeros(3, 1024, 1024).cuda()
            multiview_images.append(image)

            if has_gt_camera:

                scale = mesh_scale[i].item()
                distance = camera_distance[i].item()
                fov = camera_angle_x[i].item()
                device = representation.vertices.device

                from ..representations import Mesh
                scaled_rep = Mesh(
                    vertices=representation.vertices / scale,
                    faces=representation.faces,
                )

                cam_pos = torch.tensor([0.0, 0.0, distance], device=device)
                look_at = torch.tensor([0.0, 0.0, 0.0], device=device)
                cam_up = torch.tensor([0.0, 1.0, 0.0], device=device)

                gt_ext = utils3d.torch.extrinsics_look_at(cam_pos, look_at, cam_up)
                gt_int = utils3d.torch.intrinsics_from_fov_xy(
                    torch.tensor(fov, device=device),
                    torch.tensor(fov, device=device)
                )

                gt_ext = gt_ext.to(device)
                gt_int = gt_int.to(device)

                mesh_half_size = 0.5 / scale
                renderer.rendering_options.near = max(0.01, distance - mesh_half_size - 0.5)
                renderer.rendering_options.far = distance + mesh_half_size + 0.5

                try:
                    gt_res = renderer.render(scaled_rep, gt_ext, gt_int)
                    gt_view_images.append(gt_res['normal'])
                except RuntimeError as e:
                    print(f"[visualize_sample] Warning: GT view render failed for sample {i}: {e}")
                    gt_view_images.append(torch.full((3, 512, 512), 0.5, device=device))

        result = {
            'multiview': torch.stack(multiview_images),
        }

        if has_gt_camera and len(gt_view_images) > 0:
            result['gt_view'] = torch.stack(gt_view_images)

        return result


class SLatShape(SLatShapeVisMixin, SLat):
    """
    structured latent for shape generation

    Args:
        roots (str): path to the dataset
        resolution (int): resolution of the shape
        min_aesthetic_score (float): minimum aesthetic score
        max_tokens (int): maximum number of tokens
        latent_key (str): key of the latent to be used
        normalization (dict): normalization stats
        pretrained_slat_dec (str): name of the pretrained slat decoder
        slat_dec_path (str): path to the slat decoder, if given, will override the pretrained_slat_dec
        slat_dec_ckpt (str): name of the slat decoder checkpoint
        skip_list (str, optional): path to a file containing sha256 hashes to skip
        skip_aesthetic_score_datasets (list, optional): list of dataset names to skip aesthetic score check
    """
    def __init__(self,
        roots: str,
        *,
        resolution: int,
        min_aesthetic_score: float = 5.0,
        max_tokens: int = 32768,
        normalization: Optional[dict] = None,
        pretrained_slat_dec: str = 'microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16',
        slat_dec_path: Optional[str] = None,
        slat_dec_ckpt: Optional[str] = None,
        skip_list: Optional[str] = None,
        skip_aesthetic_score_datasets: Optional[list] = None,
    ):
        super().__init__(
            roots,
            min_aesthetic_score=min_aesthetic_score,
            max_tokens=max_tokens,
            latent_key='shape_latent',
            normalization=normalization,
            pretrained_slat_dec=pretrained_slat_dec,
            slat_dec_path=slat_dec_path,
            slat_dec_ckpt=slat_dec_ckpt,
            skip_list=skip_list,
            skip_aesthetic_score_datasets=skip_aesthetic_score_datasets,
        )
        self.resolution = resolution


class ImageConditionedSLatShape(ImageConditionedMixin, SLatShape):
    """
    Image conditioned structured latent for shape generation
    """
    pass


class SLatShapeView(SLatShapeVisMixin, SLat):
    """View-based structured latent for shape generation."""
    def __init__(self,
        roots: str,
        *,
        resolution: int,
        min_aesthetic_score: float = 5.0,
        max_tokens: int = 32768,
        num_views: int = 2,
        normalization: Optional[dict] = None,
        pretrained_slat_dec: str = 'microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16',
        slat_dec_path: Optional[str] = None,
        slat_dec_ckpt: Optional[str] = None,
        skip_list: Optional[str] = None,
        skip_aesthetic_score_datasets: Optional[list] = None,
    ):
        self.normalization = normalization
        self.min_aesthetic_score = min_aesthetic_score
        self.max_tokens = max_tokens
        self.num_views = num_views
        self.latent_key = 'shape_latent'
        self.value_range = (0, 1)

        from .components import StandardDatasetBase
        SLatVisMixin.__init__(
            self,
            roots,
            pretrained_slat_dec=pretrained_slat_dec,
            slat_dec_path=slat_dec_path,
            slat_dec_ckpt=slat_dec_ckpt,
        )
        StandardDatasetBase.__init__(self, roots, skip_list=skip_list, skip_aesthetic_score_datasets=skip_aesthetic_score_datasets)

        self.resolution = resolution

        self.loads = []
        for _, sha256, _ in self.instances:
            if f'{self.latent_key}_tokens' in self.metadata.columns:
                try:
                    self.loads.append(self.metadata.loc[sha256, f'{self.latent_key}_tokens'])
                except:
                    self.loads.append(self.max_tokens)
            else:
                self.loads.append(self.max_tokens)

        if self.normalization is not None:
            self.mean = torch.tensor(self.normalization['mean']).reshape(1, -1)
            self.std = torch.tensor(self.normalization['std']).reshape(1, -1)

    def filter_metadata(self, metadata, dataset_name=None):
        stats = {}
        required_view_cols = [f'shape_latent_view{i:02d}_encoded' for i in range(self.num_views)]
        existing_view_cols = [col for col in required_view_cols if col in metadata.columns]

        if existing_view_cols:
            has_all_views = (metadata[existing_view_cols] == True).all(axis=1)
            metadata = metadata[has_all_views]
            stats[f'With {self.num_views} view latents'] = len(metadata)
        else:
            if f'{self.latent_key}_encoded' in metadata.columns:
                metadata = metadata[metadata[f'{self.latent_key}_encoded'] == True]
                stats['With latent'] = len(metadata)

        skip_aesthetic = (
            (dataset_name and dataset_name.lower() in [d.lower() for d in self.skip_aesthetic_score_datasets]) or
            ('aesthetic_score' not in metadata.columns)
        )
        if skip_aesthetic:
            stats[f'Aesthetic score check skipped'] = len(metadata)
        else:
            metadata = metadata[metadata['aesthetic_score'] >= self.min_aesthetic_score]
            stats[f'Aesthetic score >= {self.min_aesthetic_score}'] = len(metadata)

        tokens_col = f'{self.latent_key}_tokens'
        if tokens_col in metadata.columns:
            metadata = metadata[metadata[tokens_col] <= self.max_tokens]
            stats[f'Num tokens <= {self.max_tokens}'] = len(metadata)

        return metadata, stats

    def get_instance(self, root, instance):
        latent_dir = os.path.join(root[self.latent_key], instance)

        view_idx = np.random.randint(0, self.num_views)
        view_file = f'view{view_idx:02d}.npz'

        self._current_view_idx = view_idx
        self._current_latent_dir = latent_dir

        data = np.load(os.path.join(latent_dir, view_file))
        coords = torch.tensor(data['coords']).int()
        feats = torch.tensor(data['feats']).float()
        if self.normalization is not None:
            feats = (feats - self.mean) / self.std
        return {
            'coords': coords,
            'feats': feats,
            'view_idx': view_idx,
        }

    @staticmethod
    def collate_fn(batch, split_size=None):
        if split_size is None:
            group_idx = [list(range(len(batch)))]
        else:
            group_idx = load_balanced_group_indices([b['coords'].shape[0] for b in batch], split_size)
        packs = []
        for group in group_idx:
            sub_batch = [batch[i] for i in group]
            pack = {}
            coords = []
            feats = []
            layout = []
            start = 0
            for i, b in enumerate(sub_batch):
                coords.append(torch.cat([torch.full((b['coords'].shape[0], 1), i, dtype=torch.int32), b['coords']], dim=-1))
                feats.append(b['feats'])
                layout.append(slice(start, start + b['coords'].shape[0]))
                start += b['coords'].shape[0]
            coords = torch.cat(coords)
            feats = torch.cat(feats)
            pack['x_0'] = SparseTensor(
                coords=coords,
                feats=feats,
            )
            pack['x_0']._shape = torch.Size([len(group), *sub_batch[0]['feats'].shape[1:]])
            pack['x_0'].register_spatial_cache('layout', layout)

            keys = [k for k in sub_batch[0].keys() if k not in ['coords', 'feats']]
            for k in keys:
                if isinstance(sub_batch[0][k], torch.Tensor):
                    pack[k] = torch.stack([b[k] for b in sub_batch])
                elif isinstance(sub_batch[0][k], list):
                    pack[k] = sum([b[k] for b in sub_batch], [])
                else:
                    pack[k] = [b[k] for b in sub_batch]

            packs.append(pack)

        if split_size is None:
            return packs[0]
        return packs


class ViewImageConditionedSLatShapeView(ViewImageConditionedMixin, SLatShapeView):
    """
    Image-conditioned view-based structured latent for shape generation.

    Loads shape_latent from {sha256}/view{XX}.npz format and pairs with
    corresponding view from render_cond.

    Uses ViewImageConditionedMixin which reads mesh_scale from view{XX}_scale.json.
    """
    pass


class ViewImageConditionedSLatShapeSurfaceFieldView(
    ViewImageConditionedSLatShapeView
):
    """View-aligned Shape-SLat data with a sealed nearest-surface sidecar."""

    def __init__(
        self,
        roots: str,
        *,
        surface_field_manifest: str,
        surface_field_control: dict,
        model_nominal_grid_resolution: int,
        model_pe_mode: str,
        stage_runtime_grid_resolution: int,
        dino_projection_grid_resolution: int,
        pipeline_stage_id: str,
        decoder_output_resolution: int,
        query_runtime_identity_policy: str,
        expected_query_runtime_identity_digest: str,
        expected_dataset_adapter_identity: dict,
        expected_dataset_adapter_identity_digest: str,
        **kwargs,
    ):
        self.model_nominal_grid_resolution = int(model_nominal_grid_resolution)
        self.model_pe_mode = str(model_pe_mode)
        self.stage_runtime_grid_resolution = int(stage_runtime_grid_resolution)
        self.dino_projection_grid_resolution = int(
            dino_projection_grid_resolution
        )
        self.pipeline_stage_id = str(pipeline_stage_id)
        self.decoder_output_resolution = int(decoder_output_resolution)
        if not self.pipeline_stage_id:
            raise SLatSurfaceFieldDataError("pipeline_stage_id cannot be empty")
        self.surface_field_spec = SurfaceFieldSpec.from_value(
            surface_field_control,
            nominal_grid_resolution=self.model_nominal_grid_resolution,
        )
        self.surface_field_spec.validate_runtime_resolution(
            self.stage_runtime_grid_resolution,
            nominal_grid_resolution=self.model_nominal_grid_resolution,
            pe_mode=self.model_pe_mode,
        )
        if self.dino_projection_grid_resolution != (
            self.stage_runtime_grid_resolution
        ):
            raise SLatSurfaceFieldDataError(
                "DINO projection R must equal the Shape-SLat stage runtime R"
            )
        if query_runtime_identity_policy != "require_current_exact":
            raise SLatSurfaceFieldDataError(
                "v1 requires query_runtime_identity_policy=require_current_exact"
            )
        current_runtime_digest = current_query_runtime_identity_digest()
        if current_runtime_digest != str(expected_query_runtime_identity_digest):
            raise SLatSurfaceFieldDataError(
                "configured query runtime digest differs from the current query runtime"
            )
        expected_adapter = validate_dataset_adapter_identity(
            expected_dataset_adapter_identity, enriched=False
        )
        if len(str(expected_dataset_adapter_identity_digest)) != 64:
            raise SLatSurfaceFieldDataError(
                "expected dataset adapter digest must be SHA-256 hex"
            )
        super().__init__(roots, **kwargs)
        if int(self.resolution) != self.decoder_output_resolution:
            raise SLatSurfaceFieldDataError(
                "dataset resolution and decoder_output_resolution must match"
            )
        self.surface_field_index = SealedSurfaceFieldIndex(
            surface_field_manifest,
            expected_contract_digest=self.surface_field_spec.digest_hex,
            expected_query_runtime_identity_digest=current_runtime_digest,
            expected_dataset_adapter_identity=expected_adapter,
            expected_dataset_adapter_identity_digest=(
                expected_dataset_adapter_identity_digest
            ),
            expected_model_nominal_grid_resolution=(
                self.model_nominal_grid_resolution
            ),
            expected_model_pe_mode=self.model_pe_mode,
            expected_dino_projection_grid_resolution=(
                self.dino_projection_grid_resolution
            ),
        )
        expected_keys = [
            SurfaceFieldLogicalKey(
                dataset_name=dataset_name,
                instance_sha=instance,
                view_idx=view_idx,
                pipeline_stage_id=self.pipeline_stage_id,
                runtime_grid_resolution=self.stage_runtime_grid_resolution,
            )
            for _, instance, dataset_name in self.instances
            for view_idx in range(self.num_views)
        ]
        self.surface_field_index.validate_exact_coverage(expected_keys)
        self.surface_field_dataset_identity = {
            **self.surface_field_index.checkpoint_identity(),
            "field_contract_digest": self.surface_field_spec.digest_hex,
            "model_nominal_grid_resolution": self.model_nominal_grid_resolution,
            "model_pe_mode": self.model_pe_mode,
            "dino_projection_grid_resolution": (
                self.dino_projection_grid_resolution
            ),
            "query_runtime_identity_policy": query_runtime_identity_policy,
            "query_runtime_identity_digest": current_runtime_digest,
            "dataset_adapter_identity_digest": dataset_adapter_identity_digest(
                self.surface_field_index.adapter_identity
            ),
            "allowed_runtime_grid_resolutions": list(
                self.surface_field_spec.allowed_runtime_grid_resolutions
            ),
            "pipeline_stage_id": self.pipeline_stage_id,
            "decoder_output_resolution": self.decoder_output_resolution,
        }

    def resume_identity(self) -> dict[str, Any]:
        """Bind sampler/native resume to sealed corpus bytes, not its path."""
        return dict(self.surface_field_dataset_identity)

    def __getitem__(self, index) -> Dict[str, Any]:
        root, instance, dataset_name = self.instances[index]
        requested = f"{dataset_name}/{instance}"
        try:
            pack = self.get_instance(root, instance)
            view_idx = int(pack["view_idx"])
            key = SurfaceFieldLogicalKey(
                dataset_name=dataset_name,
                instance_sha=instance,
                view_idx=view_idx,
                pipeline_stage_id=self.pipeline_stage_id,
                runtime_grid_resolution=self.stage_runtime_grid_resolution,
            )
            entry = self.surface_field_index.get(key)
            latent_path = os.path.join(
                root[self.latent_key], instance, f"view{view_idx:02d}.npz"
            )
            with np.load(latent_path, allow_pickle=False) as latent_archive:
                raw_coords = np.ascontiguousarray(latent_archive["coords"], dtype=np.int32)
                raw_feats = np.ascontiguousarray(latent_archive["feats"])
            if not np.array_equal(raw_coords, pack["coords"].cpu().numpy()):
                raise SLatSurfaceFieldDataError(
                    "returned latent coords differ from the selected view artifact"
                )
            latent_coords_sha = array_payload_sha256(raw_coords)
            latent_payload_sha = array_payload_sha256(raw_coords, raw_feats)
            arrays, _ = load_surface_field_sidecar(
                sidecar_path=entry["sidecar_path"],
                receipt_path=entry["receipt_path"],
                expected_logical_key=key,
                expected_contract_digest=self.surface_field_spec.digest_hex,
                expected_spec=self.surface_field_spec,
                expected_query_runtime_identity_digest=(
                    self.surface_field_index.query_runtime_identity_digest
                ),
                expected_model_nominal_grid_resolution=(
                    self.model_nominal_grid_resolution
                ),
                expected_model_pe_mode=self.model_pe_mode,
                expected_dino_projection_grid_resolution=(
                    self.dino_projection_grid_resolution
                ),
                expected_latent_coords_sha256=latent_coords_sha,
                expected_latent_payload_sha256=latent_payload_sha,
                expected_receipt_sha256=entry["receipt_sha256"],
            )
            if not np.array_equal(arrays["coords"], raw_coords):
                raise SLatSurfaceFieldDataError(
                    "surface field row order differs from selected latent coords"
                )
            pack["surface_field_coords"] = torch.from_numpy(
                arrays["coords"].copy()
            ).to(torch.int32)
            pack["surface_field_features"] = torch.from_numpy(
                arrays["features"].copy()
            ).to(torch.float32)
            pack["interaction_type_ids"] = torch.zeros(
                raw_coords.shape[0], dtype=torch.int64
            )
            pack["stage_runtime_grid_resolution"] = torch.tensor(
                self.stage_runtime_grid_resolution, dtype=torch.int32
            )
            pack["surface_field_contract_digest"] = (
                self.surface_field_spec.digest_hex
            )
            pack["surface_field_logical_key"] = key.canonical_string()
            pack["_dataset_name"] = dataset_name
            pack["_sha256"] = instance
            return pack
        except SLatSurfaceFieldDataError as exc:
            raise SLatSurfaceFieldDataError(
                f"surface field sample {requested} failed: {exc}"
            ) from exc
        except Exception as exc:
            raise SLatSurfaceFieldDataError(
                f"surface field sample {requested} failed before join: {exc}"
            ) from exc

    @staticmethod
    def collate_fn(batch, split_size=None):
        """Mirror base load balancing while constructing the field in lockstep."""
        if split_size is None:
            group_idx = [list(range(len(batch)))]
        else:
            group_idx = load_balanced_group_indices(
                [sample["coords"].shape[0] for sample in batch], split_size
            )
        packs = []
        for group in group_idx:
            sub_batch = [batch[index] for index in group]
            x_coords = []
            x_feats = []
            field_coords = []
            field_feats = []
            interaction_type_ids = []
            layout = []
            start = 0
            for batch_index, sample in enumerate(sub_batch):
                if not torch.equal(
                    sample["coords"], sample["surface_field_coords"]
                ):
                    raise SLatSurfaceFieldDataError(
                        "pre-collate latent/surface coords differ"
                    )
                if (
                    sample["coords"].dtype != torch.int32
                    or sample["surface_field_coords"].dtype != torch.int32
                ):
                    raise SLatSurfaceFieldDataError(
                        "pre-collate coords must be torch.int32"
                    )
                prefix = torch.full(
                    (sample["coords"].shape[0], 1),
                    batch_index,
                    dtype=torch.int32,
                )
                x_coords.append(torch.cat([prefix, sample["coords"]], dim=-1))
                field_coords.append(
                    torch.cat([prefix, sample["surface_field_coords"]], dim=-1)
                )
                x_feats.append(sample["feats"])
                field_feats.append(sample["surface_field_features"])
                type_ids = sample.get(
                    "interaction_type_ids",
                    torch.zeros(sample["coords"].shape[0], dtype=torch.int64),
                )
                if (
                    type_ids.dtype != torch.int64
                    or type_ids.shape != (sample["coords"].shape[0],)
                    or not type_ids.is_contiguous()
                ):
                    raise SLatSurfaceFieldDataError(
                        "interaction_type_ids must be contiguous int64 [rows]"
                    )
                interaction_type_ids.append(type_ids)
                layout.append(slice(start, start + sample["coords"].shape[0]))
                start += sample["coords"].shape[0]
            x_coords_tensor = torch.cat(x_coords).contiguous()
            field_coords_tensor = torch.cat(field_coords).contiguous()
            if not torch.equal(x_coords_tensor, field_coords_tensor):
                raise SLatSurfaceFieldDataError(
                    "post-collate latent/surface coords differ"
                )
            x_0 = SparseTensor(
                coords=x_coords_tensor,
                feats=torch.cat(x_feats),
            )
            surface_field = SparseTensor(
                coords=field_coords_tensor,
                feats=torch.cat(field_feats),
            )
            x_0._shape = torch.Size(
                [len(group), *sub_batch[0]["feats"].shape[1:]]
            )
            surface_field._shape = torch.Size(
                [len(group), *sub_batch[0]["surface_field_features"].shape[1:]]
            )
            x_0.register_spatial_cache("layout", layout)
            surface_field.register_spatial_cache("layout", layout)
            pack = {
                "x_0": x_0,
                "surface_field": surface_field,
                "interaction_type_ids": torch.cat(
                    interaction_type_ids
                ).contiguous(),
            }
            excluded = {
                "coords",
                "feats",
                "surface_field_coords",
                "surface_field_features",
                "interaction_type_ids",
            }
            for key in [key for key in sub_batch[0] if key not in excluded]:
                first = sub_batch[0][key]
                if isinstance(first, torch.Tensor):
                    pack[key] = torch.stack([sample[key] for sample in sub_batch])
                elif isinstance(first, list):
                    pack[key] = sum([sample[key] for sample in sub_batch], [])
                else:
                    pack[key] = [sample[key] for sample in sub_batch]
            digests = pack["surface_field_contract_digest"]
            if len(set(digests)) != 1:
                raise SLatSurfaceFieldDataError(
                    "collated field contract digests differ"
                )
            packs.append(pack)
        return packs[0] if split_size is None else packs
