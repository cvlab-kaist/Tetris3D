from typing import *
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules.utils import convert_module_to, manual_cast, str_to_dtype
from ..modules.transformer import AbsolutePositionEmbedder
from ..modules import sparse as sp
from ..modules.sparse.transformer import ModulatedSparseTransformerCrossBlock
from .sparse_structure_flow import TimestepEmbedder
from .sparse_elastic_mixin import SparseTransformerElasticMixin
from ..modules.slat_surface_field import (
    SURFACE_FIELD_MODE,
    SurfaceFieldSpec,
    SurfaceInteractionSpec,
    validate_surface_field_condition,
)
from ..modules.conditionwise_cfg import (
    CFG_ALL_CONDITIONS,
    CFG_IMAGE_ONLY,
    normalize_cfg_mode,
)


class SLatFlowModel(nn.Module):
    """
    Structured Latent Flow Model for 3D generation.

    Supports two conditioning modes:
    - "cross": Standard cross-attention with image features
    - "proj": View-aligned projection attention with camera-aware features
    """
    def __init__(
        self,
        resolution: int,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        out_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        pe_mode: Literal["ape", "rope"] = "ape",
        rope_freq: Tuple[float, float] = (1.0, 10000.0),
        dtype: str = 'float32',
        use_checkpoint: bool = False,
        share_mod: bool = False,
        initialization: str = 'vanilla',
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        image_attn_mode: Literal["cross", "proj", "gated_proj", "spatial_control", "proj_sdf_control"] = "cross",
        proj_in_channels: Optional[int] = None,
        vae_in_channels: Optional[int] = None,
        surface_field_control: Optional[dict] = None,
        surface_field_hidden_channels: int = 256,
        surface_field_initialization_seed: int = 3407,
        surface_interaction_control: Optional[dict] = None,
        slat_occlusion_capability: str = "none",
        slat_occlusion_contract_sha256: Optional[str] = None,
        cfg_conditioning_mode: str = CFG_IMAGE_ONLY,
        **kwargs
    ):
        super().__init__()
        if image_attn_mode == "spatial_control":
            raise ValueError(
                "image_attn_mode='spatial_control' is only supported by "
                "SparseStructureFlowModel in Phase 1"
            )
        if image_attn_mode == SURFACE_FIELD_MODE:
            self.surface_field_spec = SurfaceFieldSpec.from_value(
                surface_field_control,
                nominal_grid_resolution=resolution,
            )
            self.surface_interaction_spec = SurfaceInteractionSpec.from_value(
                surface_interaction_control
            )
            if surface_field_hidden_channels <= 0:
                raise ValueError("surface_field_hidden_channels must be positive")
        else:
            if surface_field_control is not None or surface_interaction_control is not None:
                raise ValueError(
                    "surface field/interaction control is valid only with "
                    "image_attn_mode='proj_sdf_control'"
                )
            self.surface_field_spec = None
            self.surface_interaction_spec = None
        if slat_occlusion_capability not in {"none", "masked_dual_null_v1"}:
            raise ValueError("unknown Shape-SLat occlusion capability")
        if slat_occlusion_capability == "masked_dual_null_v1":
            if image_attn_mode != SURFACE_FIELD_MODE:
                raise ValueError(
                    "masked_dual_null_v1 requires image_attn_mode=proj_sdf_control"
                )
            if (
                not isinstance(slat_occlusion_contract_sha256, str)
                or len(slat_occlusion_contract_sha256) != 64
            ):
                raise ValueError(
                    "active Shape-SLat semantic-topology SHA-256 is required"
                )
            try:
                occlusion_contract_digest_bytes = bytes.fromhex(
                    slat_occlusion_contract_sha256
                )
            except ValueError as exc:
                raise ValueError(
                    "active Shape-SLat semantic-topology digest is invalid"
                ) from exc
        else:
            if slat_occlusion_contract_sha256 is not None:
                raise ValueError("capability none cannot bind an occlusion contract")
            occlusion_contract_digest_bytes = None
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.pe_mode = pe_mode
        self.rope_freq = tuple(rope_freq)
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.initialization = initialization
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.image_attn_mode = image_attn_mode
        self.proj_in_channels = proj_in_channels
        self.vae_in_channels = vae_in_channels
        self.surface_field_hidden_channels = int(surface_field_hidden_channels)
        self.surface_field_initialization_seed = int(
            surface_field_initialization_seed
        )
        self.slat_occlusion_capability = str(slat_occlusion_capability)
        self.slat_occlusion_contract_sha256 = slat_occlusion_contract_sha256
        self.cfg_conditioning_mode = normalize_cfg_mode(cfg_conditioning_mode)
        if (
            self.cfg_conditioning_mode == CFG_ALL_CONDITIONS
            and image_attn_mode != SURFACE_FIELD_MODE
        ):
            raise ValueError(
                "all-condition CFG is supported only by proj_sdf_control"
            )
        self.dtype = str_to_dtype(dtype)

        if self.surface_field_spec is not None:
            self.register_buffer(
                "surface_field_contract_digest",
                torch.tensor(
                    list(self.surface_field_spec.digest_bytes), dtype=torch.uint8
                ),
                persistent=True,
            )
        if occlusion_contract_digest_bytes is not None:
            self.register_buffer(
                "slat_occlusion_contract_digest",
                torch.tensor(
                    list(occlusion_contract_digest_bytes), dtype=torch.uint8
                ),
                persistent=True,
            )

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True)
            )

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(model_channels)

        self.input_layer = sp.SparseLinear(in_channels, model_channels)

        self.blocks = nn.ModuleList([
            ModulatedSparseTransformerCrossBlock(
                model_channels,
                cond_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode='full',
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                rope_freq=rope_freq,
                share_mod=self.share_mod,
                qk_rms_norm=self.qk_rms_norm,
                qk_rms_norm_cross=self.qk_rms_norm_cross,
                image_attn_mode=image_attn_mode,
                proj_in_channels=proj_in_channels,
                vae_in_channels=vae_in_channels,
                block_index=block_index,
                surface_field_hidden_channels=self.surface_field_hidden_channels,
                surface_field_initialization_seed=(
                    self.surface_field_initialization_seed
                ),
                surface_interaction_control=(
                    None
                    if self.surface_interaction_spec is None
                    else self.surface_interaction_spec
                ),
                slat_occlusion_capability=self.slat_occlusion_capability,
                cfg_conditioning_mode=self.cfg_conditioning_mode,
            )
            for block_index in range(num_blocks)
        ])

        self.out_layer = sp.SparseLinear(model_channels, out_channels)

        self.initialize_weights()
        if self.image_attn_mode == SURFACE_FIELD_MODE:
            for block in self.blocks:
                block.cross_attn.reset_surface_field_parameters()
        self.convert_to(self.dtype)
        self._validate_surface_field_parameter_invariants(expect_zero_gate=True)

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def convert_to(self, dtype: torch.dtype) -> None:
        """
        Convert the torso of the model to the specified dtype.
        """
        self.dtype = dtype
        self.blocks.apply(partial(convert_module_to, dtype=dtype))
        if self.image_attn_mode == SURFACE_FIELD_MODE:
            for block in self.blocks:
                block.cross_attn.surface_field_mlp.convert_to(dtype)
        self._validate_surface_field_parameter_invariants(
            expect_zero_gate=None,
        )

    def _validate_surface_field_parameter_invariants(
        self,
        *,
        expect_zero_gate: Optional[bool],
    ) -> None:
        """Hard-check the opt-in gate/encoder lifecycle without touching legacy modes."""
        if self.image_attn_mode != SURFACE_FIELD_MODE:
            return
        parameter_count = 0
        for block_index, block in enumerate(self.blocks):
            attention = block.cross_attn
            if attention.surface_field_mlp.spec != self.surface_interaction_spec:
                raise RuntimeError(
                    f"surface interaction spec {block_index} differs from model"
                )
            gate = attention.surface_field_gate
            if gate.shape != torch.Size([]) or gate.dtype != torch.float32:
                raise RuntimeError(
                    f"surface field gate {block_index} must be scalar FP32"
                )
            if not bool(torch.isfinite(gate)):
                raise RuntimeError(f"surface field gate {block_index} is non-finite")
            if expect_zero_gate and gate.detach().cpu().numpy().tobytes() != np.float32(0.0).tobytes():
                raise RuntimeError(
                    f"surface field gate {block_index} must be bitwise +0.0"
                )
            for parameter in attention.surface_field_mlp.parameters():
                if not bool(torch.isfinite(parameter).all()):
                    raise RuntimeError(
                        f"surface interaction encoder {block_index} contains non-finite values"
                    )
                parameter_count += parameter.numel()
            parameter_count += gate.numel()
            if self.slat_occlusion_capability == "masked_dual_null_v1":
                for name, shape in (
                    ("global_occlusion_null_embedding", (1024,)),
                    ("projected_occlusion_null_embedding", (2048,)),
                ):
                    value = getattr(attention, name, None)
                    if (
                        not isinstance(value, torch.Tensor)
                        or tuple(value.shape) != shape
                        or value.dtype != torch.float32
                        or not bool(torch.isfinite(value).all())
                    ):
                        raise RuntimeError(
                            f"Shape-SLat null {block_index}/{name} is invalid"
                        )
                    if expect_zero_gate and value.detach().cpu().numpy().tobytes() != (
                        torch.zeros(shape, dtype=torch.float32).numpy().tobytes()
                    ):
                        raise RuntimeError(
                            f"Shape-SLat null {block_index}/{name} must be bitwise +0"
                        )
                    parameter_count += value.numel()
            elif any(
                hasattr(attention, name)
                for name in (
                    "global_occlusion_null_embedding",
                    "projected_occlusion_null_embedding",
                )
            ):
                raise RuntimeError("capability none unexpectedly owns null state")
        if parameter_count > 15_000_000:
            raise RuntimeError(
                f"surface field branch exceeds 15M parameters: {parameter_count}"
            )

    def initialize_weights(self) -> None:
        if self.initialization == 'vanilla':
            def _basic_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            self.apply(_basic_init)

            nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

            if self.share_mod:
                nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
            else:
                for block in self.blocks:
                    nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

            nn.init.constant_(self.out_layer.weight, 0)
            nn.init.constant_(self.out_layer.bias, 0)

        elif self.initialization == 'scaled':
            def _basic_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.normal_(module.weight, std=np.sqrt(2.0 / (5.0 * self.model_channels)))
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            self.apply(_basic_init)

            def _scaled_init(module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.normal_(module.weight, std=1.0 / np.sqrt(5 * self.num_blocks * self.model_channels))
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            for block in self.blocks:
                block.self_attn.to_out.apply(_scaled_init)
                if self.image_attn_mode in ("proj", "gated_proj", SURFACE_FIELD_MODE):
                    block.cross_attn.cross_attn_block.to_out.apply(_scaled_init)
                else:
                    block.cross_attn.to_out.apply(_scaled_init)
                block.mlp.mlp[2].apply(_scaled_init)

            nn.init.normal_(self.input_layer.weight, std=1.0 / np.sqrt(self.in_channels))
            nn.init.zeros_(self.input_layer.bias)

            nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

            if self.share_mod:
                nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
            else:
                for block in self.blocks:
                    nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

            nn.init.constant_(self.out_layer.weight, 0)
            nn.init.constant_(self.out_layer.bias, 0)

    def forward(
        self,
        x: sp.SparseTensor,
        t: torch.Tensor,
        cond: Union[torch.Tensor, List[torch.Tensor], Dict[str, Union[torch.Tensor, sp.SparseTensor]], Tuple],
        concat_cond: Optional[sp.SparseTensor] = None,
        stage_runtime_grid_resolution: Optional[Union[int, torch.Tensor, List[int]]] = None,
        **kwargs
    ) -> sp.SparseTensor:
        """
        Forward pass.

        Args:
            x: SparseTensor input
            t: Timestep tensor [B]
            cond: Conditioning tensor. For "cross" mode: list of tensors or tensor.
                  For "proj" mode: dict {'global': global_cond, 'proj': proj_cond}
                  or tuple of (global_cond, proj_cond)
            concat_cond: Optional concatenation condition

        Returns:
            SparseTensor output
        """
        if concat_cond is not None:
            x = sp.sparse_cat([x, concat_cond], dim=-1)

        h = self.input_layer(x)
        h = manual_cast(h, self.dtype)
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, self.dtype)

        if self.pe_mode == "ape":
            pe = self.pos_embedder(h.coords[:, 1:])
            h = h + manual_cast(pe, self.dtype)

        if self.image_attn_mode == 'proj':
            if isinstance(cond, dict):
                global_cond = cond['global']
                proj_cond = cond['proj']
            else:
                global_cond, proj_cond = cond
            if isinstance(global_cond, list):
                global_cond = sp.VarLenTensor.from_tensor_list(global_cond)
            global_cond = manual_cast(global_cond, self.dtype)
            proj_cond = manual_cast(proj_cond, self.dtype)
            cond = (global_cond, proj_cond)
        elif self.image_attn_mode == 'gated_proj':
            global_cond = cond['global']
            if isinstance(global_cond, list):
                global_cond = sp.VarLenTensor.from_tensor_list(global_cond)
            global_cond = manual_cast(global_cond, self.dtype)
            proj_semantic = manual_cast(cond['proj_semantic'], self.dtype)
            proj_color = manual_cast(cond['proj_color'], self.dtype)
            cond = {'global': global_cond, 'proj_semantic': proj_semantic, 'proj_color': proj_color}
        elif self.image_attn_mode == SURFACE_FIELD_MODE:
            active_keys = (
                'global',
                'global_image_valid_weight',
                'proj',
                'proj_dino_valid_weight',
                'proj_naf_valid_weight',
                'surface_field',
                *(('surface_component_valid_mask',) if self.cfg_conditioning_mode == CFG_ALL_CONDITIONS else ()),
                'interaction_type_ids',
            )
            if self.slat_occlusion_capability == 'masked_dual_null_v1':
                if not isinstance(cond, dict) or tuple(cond) != active_keys:
                    raise ValueError(
                        "active proj_sdf_control requires the exact ordered "
                        f"context {active_keys}"
                    )
            else:
                base_keys = {'global', 'proj', 'surface_field'}
                typed_keys = base_keys | {'interaction_type_ids'}
                all_keys = (
                    'global',
                    'proj',
                    'surface_field',
                    'surface_component_valid_mask',
                    'interaction_type_ids',
                )
                valid_context = isinstance(cond, dict) and (
                    tuple(cond) == all_keys
                    if self.cfg_conditioning_mode == CFG_ALL_CONDITIONS
                    else frozenset(cond) in {
                        frozenset(base_keys), frozenset(typed_keys)
                    }
                )
                if not valid_context:
                    raise ValueError(
                        "proj_sdf_control requires global/proj/surface_field and "
                        "optionally interaction_type_ids"
                    )
            if stage_runtime_grid_resolution is None:
                raise ValueError(
                    "proj_sdf_control requires stage_runtime_grid_resolution"
                )
            runtime_values = torch.as_tensor(
                stage_runtime_grid_resolution,
                dtype=torch.int64,
            ).reshape(-1)
            if runtime_values.numel() == 0 or not bool(
                (runtime_values == runtime_values[0]).all()
            ):
                raise ValueError("one denoiser call must use one explicit runtime R")
            runtime_resolution = int(runtime_values[0].item())
            global_cond = cond['global']
            if self.slat_occlusion_capability == 'masked_dual_null_v1':
                if (
                    not isinstance(global_cond, torch.Tensor)
                    or global_cond.dtype != torch.float32
                ):
                    raise ValueError("active global context must remain FP32")
                proj_cond = cond['proj']
                global_weight = cond['global_image_valid_weight']
                dino_weight = cond['proj_dino_valid_weight']
                naf_weight = cond['proj_naf_valid_weight']
                surface_field = cond['surface_field']
                surface_component_valid_mask = cond.get(
                    'surface_component_valid_mask'
                )
                interaction_type_ids = cond['interaction_type_ids']
                if (
                    global_weight.dtype != torch.float32
                    or not isinstance(proj_cond, sp.SparseTensor)
                    or not isinstance(dino_weight, sp.SparseTensor)
                    or not isinstance(naf_weight, sp.SparseTensor)
                    or not isinstance(surface_field, sp.SparseTensor)
                    or any(
                        value.feats.dtype != torch.float32
                        for value in (
                            proj_cond,
                            dino_weight,
                            naf_weight,
                            surface_field,
                        )
                    )
                ):
                    raise ValueError("active sparse context must remain FP32")
                cond = {
                    'global': global_cond,
                    'global_image_valid_weight': global_weight,
                    'proj': proj_cond,
                    'proj_dino_valid_weight': dino_weight,
                    'proj_naf_valid_weight': naf_weight,
                    'surface_field': surface_field,
                    **(
                        {
                            'surface_component_valid_mask': (
                                surface_component_valid_mask
                            )
                        }
                        if surface_component_valid_mask is not None
                        else {}
                    ),
                    'interaction_type_ids': interaction_type_ids,
                }
            else:
                if isinstance(global_cond, list):
                    global_cond = sp.VarLenTensor.from_tensor_list(global_cond)
                global_cond = manual_cast(global_cond, self.dtype)
                proj_cond = cond['proj']
                surface_field = cond['surface_field']
                surface_component_valid_mask = cond.get(
                    'surface_component_valid_mask'
                )
                interaction_type_ids = cond.get('interaction_type_ids')
                if interaction_type_ids is None:
                    interaction_type_ids = torch.full(
                        (surface_field.feats.shape[0],),
                        self.surface_interaction_spec.generic_interaction_type_id,
                        device=surface_field.feats.device,
                        dtype=torch.int64,
                    )
                cond = {
                    'global': global_cond,
                    'proj': proj_cond,
                    'surface_field': surface_field,
                    **(
                        {
                            'surface_component_valid_mask': (
                                surface_component_valid_mask
                            )
                        }
                        if surface_component_valid_mask is not None
                        else {}
                    ),
                    'interaction_type_ids': interaction_type_ids,
                }
        else:
            if isinstance(cond, list):
                cond = sp.VarLenTensor.from_tensor_list(cond)
            cond = manual_cast(cond, self.dtype)

        if self.image_attn_mode == SURFACE_FIELD_MODE:
            if self.cfg_conditioning_mode == CFG_ALL_CONDITIONS:
                component_mask = cond.get('surface_component_valid_mask')
                if (
                    not isinstance(component_mask, torch.Tensor)
                    or component_mask.dtype != torch.bool
                    or component_mask.shape != (h.coords.shape[0], 4)
                    or component_mask.device != h.device
                    or not component_mask.is_contiguous()
                ):
                    raise ValueError(
                        'surface_component_valid_mask must be contiguous bool [T,4]'
                    )
            validate_surface_field_condition(
                h,
                cond['proj'],
                cond['surface_field'],
                cond['interaction_type_ids'],
                runtime_grid_resolution=runtime_resolution,
                spec=self.surface_field_spec,
                nominal_grid_resolution=self.resolution,
                pe_mode=self.pe_mode,
                condition_dtype=(
                    torch.float32
                    if self.slat_occlusion_capability == 'masked_dual_null_v1'
                    else None
                ),
            )

        for block in self.blocks:
            h = block(h, t_emb, cond)

        h = manual_cast(h, x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h)
        return h


class ElasticSLatFlowModel(SparseTransformerElasticMixin, SLatFlowModel):
    """
    SLat Flow Model with elastic memory management.
    Used for training with low VRAM.
    """
    pass
