"""Keep the original RAW/EMA/Adam topology while conditioning on prior geometry."""
from __future__ import annotations

import torch
import torch.distributed as dist

from ..amodal_robustness_v1.attention import pack_amodal_ddp_condition, unpack_amodal_ddp_condition
from ..ss_nearest_surface_field_v1.geometry import (
    SURFACE_CFG_KEEP_KEY, SURFACE_DIRECTION_KEY, SURFACE_NORMAL_KEY, SURFACE_USDF_KEY, r16_nodes_local,
)
from ..tetris_crop_runtime.runtime import TetrisNativeInteractionCropSSTrainer


def preserve_floor(values, plane, known, points, tau_cells):
    """Regenerate the floor alone after object dropout, including formerly hidden winners."""
    keep = values[SURFACE_CFG_KEEP_KEY]
    plane = plane.to(device=keep.device, dtype=torch.float64)
    normals = plane[:, None, :3]
    distance = (points[None] * normals).sum(-1, keepdim=True) + plane[:, None, 3:]
    tau = tau_cells / 15.
    near = distance.square() <= tau**2
    floor = {SURFACE_USDF_KEY: distance.abs() / tau,
             SURFACE_NORMAL_KEY: normals,
             SURFACE_DIRECTION_KEY: -torch.sign(distance) * normals}
    for key, descriptor in floor.items():
        values[key] = torch.where(keep, values[key], (descriptor * near).to(values[key].dtype))
    values[SURFACE_CFG_KEEP_KEY] = torch.ones_like(keep)
    mask = values['physical_relation_cfg_mask']
    values['physical_relation_cfg_mask'] = mask & keep & known.to(keep.device).reshape_as(mask)
    values['physical_attribute_valid_mask'] = torch.where(keep, values['physical_attribute_valid_mask'], near)
    values['physical_attribute_ids'] = torch.where(
        keep[..., 0], values['physical_attribute_ids'], near[..., 0].long())
    return values


class OrderedTrainer(TetrisNativeInteractionCropSSTrainer):
    def prepare_dataloader(self, **kwargs):
        super().prepare_dataloader(**kwargs)
        self.data_sampler.shuffle = False
        if self.batch_size_per_gpu * self.data_sampler.world_size % 8:
            raise ValueError('ordered training requires full groups of eight')

    @staticmethod
    def _take_exact_kwargs(kwargs):
        raw, audit = TetrisNativeInteractionCropSSTrainer._take_exact_kwargs(kwargs)
        audit['plane'] = kwargs.pop('ordered_plane')
        audit['known'] = kwargs.pop('ordered_relation_known')
        return raw, audit

    def _extend_condition(self, condition, *, exact_raw, audit, **kwargs):
        packed = super()._extend_condition(condition, exact_raw=exact_raw, audit=audit, **kwargs)
        values, visible, invisible, vis_drop, completion_drop = unpack_amodal_ddp_condition(packed)
        if not hasattr(self, '_ordered_points'):
            self._ordered_points = torch.as_tensor(r16_nodes_local(), device=values['global'].device)
        values = preserve_floor(values, audit['plane'], audit['known'], self._ordered_points,
                                self.ss_nearest_surface_field_spec.tau_cells)
        return pack_amodal_ddp_condition(
            values, amodal_visible_token_mask=visible, amodal_invisible_token_mask=invisible,
            visibility_depth_dropped=vis_drop, amodal_completion_dropped=completion_drop)

    def run_step(self, data_list):
        """Verify actual rank batches at launch and every checkpoint boundary."""
        if not hasattr(self, '_checked_batches'):
            self._checked_batches = 0
        if self._checked_batches < 2 or (self.step + 1) % 500 == 0:
            source = torch.cat([batch['ordered_source'].reshape(-1) for batch in data_list])
            variant = torch.cat([batch['ordered_variant'].reshape(-1) for batch in data_list])
            counts = torch.stack([(x == i).sum() for x in [source, variant] for i in range(3)])
            if dist.is_initialized():
                dist.all_reduce(counts)
            values = counts.tolist()
            group = sum(values[:3]) // 4
            if values != [group*2, group, group, group, group, group*2]:
                raise RuntimeError(f'ordered global batch quota drift: {values}')
            if self.is_master:
                print(f'[ORDERED] step={self.step + 1} comob/front/legacy={values[:3]} '
                      f'complete/synthetic/natural={values[3:]}', flush=True)
            self._checked_batches += 1
        return super().run_step(data_list)

    def training_losses(self, x_0, cond=None, **kwargs):
        kwargs.pop('ordered_variant')
        source = kwargs.pop('ordered_source')
        neighbors = kwargs.pop('ordered_neighbors')
        unknown = ~kwargs['ordered_relation_known']
        terms, status = super().training_losses(x_0, cond=cond, **kwargs)
        status = dict(status)
        for i, name in enumerate(['comob', 'front', 'legacy']):
            status['ordered/' + name] = (source == i).float().mean()
        status['ordered/neighbor_count'] = neighbors.float().mean()
        status['ordered/unknown_cells'] = unknown.float().mean()
        return terms, status
