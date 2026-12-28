"""Region-conditioned proposals and measured balance for the interaction pilot.

These are proposal filters, never pose corrections after release. The engine's
source-contact checks and label-independent relation reducer remain authoritative.
"""
from __future__ import annotations
from collections import Counter
import copy
import math
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from comob_v2.contracts.errors import ContractError

POLICY = {
    'name': 'regions-balance-v3',
    'drop_gap_m': {'stacking': [.001, .003], 'containing': [.005, .020], 'piled': [.010, .030]},
    'drop_fraction': {'stacking': [.005, .010], 'containing': [.03, .05], 'piled': [.05, .10]},
    'support_footprint_ratio': [.25, .85],
    'balance_force_residual_weight_max': .15,
    'balance_torque_residual_weight_length_max': .08,
    'density_kg_m3': 500.,
    'mass_model': 'uniform_density_collision_geometry_approximation',
}


def gap(category, length, rng):
    low, high = POLICY['drop_fraction'][category]
    return float(np.clip(rng.uniform(low, high)*length, *POLICY['drop_gap_m'][category]))


def polygon_margin(points, point):
    """Signed distance to the nearest edge of a true contact convex hull."""
    points = np.unique(np.asarray(points, float)[:, :2], axis=0)
    if len(points) < 3:
        return -1., []
    try:
        hull = ConvexHull(points)
    except QhullError:
        return -1., []
    distances = -(hull.equations[:, :2] @ np.asarray(point)[:2] + hull.equations[:, 2])
    return float(distances.min()), points[hull.vertices].tolist()


def provider_options(row):
    from . import composition as e
    result = []
    for w in row.record['stack_provider']['witnesses']:
        if not w.get('support_square_polygon_normalized') or not w.get('sample_frame'):
            continue
        stable = sorted(row.record['stable_standing']['witnesses'], key=lambda s:
                        e._quaternion_angle_degrees(s['final_quaternion_wxyz'], w['orientation_quaternion_wxyz']))
        if stable and e._quaternion_angle_degrees(stable[0]['final_quaternion_wxyz'], w['orientation_quaternion_wxyz']) <= 12:
            result.append((w, stable[0]))
    return result


def selected_witness(row, provider=None, stable=None, cavity=None):
    from .composition import InventoryRow
    record = dict(row.record)
    if provider is not None:
        record['stack_provider'] = {**record['stack_provider'], 'witnesses': [provider]}
    if stable is not None:
        record['stable_standing'] = {**record['stable_standing'], 'witnesses': [stable]}
    if cavity is not None:
        record['can_contain'] = {**record['can_contain'], 'witnesses': [cavity]}
    return InventoryRow(row.item_id, row.asset_id, row.surface_id, record)


def select(inventory, category, ordinal, attempt, seed, failures, selection_index):
    """Choose provider/region first, then size payloads to that region."""
    from . import composition as e
    if category not in ('stacking', 'containing'):
        return e._select_rows(inventory, Counter(), failures, 16, category, ordinal, attempt, seed,
                              selection_index=selection_index)
    rng = np.random.default_rng(e._hash_u64(seed, category, ordinal, attempt, 'region-selection'))
    scales = np.array([float(x) for x in e.SCALE_BINS])
    used, selected = set(), []
    if category == 'stacking':
        # Sample physical regions uniformly; duplicate pose witnesses must not
        # make a physical patch more likely to be selected.
        providers = [(row, provider_options(row)) for row in inventory if row.record['stack_provider']['eligible']]
        providers = [(row, opts) for row, opts in providers if opts]
        if not providers:
            raise ContractError('empty_candidate_pool:stacking:provider')
        row, opts = providers[int(rng.integers(len(providers)))]
        groups = sorted({w.get('physical_group_id', w['region_id']) for w, _ in opts})
        group = groups[int(rng.integers(len(groups)))]
        choices = [(w, s) for w, s in opts if w.get('physical_group_id', w['region_id']) == group]
        witness, stable = choices[int(rng.integers(len(choices)))]
        scale_index = int(rng.choice([4,5,6,7]))
        row = selected_witness(row, witness, stable)
        selected.append((row, 'provider', scale_index)); used.add(row.surface_id)
        upper_count = 1 + ordinal % 2
        for index in range(upper_count):
            parent, _, parent_scale = selected[-1]
            side = float(parent.record['stack_provider']['witnesses'][0]['measurements']['usable_square_side_normalized'])*scales[parent_scale]
            candidates = []
            for candidate in inventory:
                if candidate.surface_id in used:
                    continue
                intermediate = index < upper_count-1
                options = provider_options(candidate) if intermediate else [(None, s) for s in candidate.record['stable_standing']['witnesses']]
                for w, s in options:
                    orientation = w['orientation_quaternion_wxyz'] if w else s['final_quaternion_wxyz']
                    ext = np.abs(e._rotation_matrix(orientation)) @ np.array([e._fraction_value(v) for v in candidate.record['general_object']['normalized_extent_xyz']])
                    for k in e._eligible_scale_bins(candidate):
                        ratio = float(max(ext[:2])*scales[k]/side)
                        if POLICY['support_footprint_ratio'][0] <= ratio <= POLICY['support_footprint_ratio'][1]:
                            candidates.append((candidate, w, s, k))
            if not candidates:
                raise ContractError('empty_candidate_pool:stacking:region_payload')
            candidate, w, s, k = candidates[int(rng.integers(len(candidates)))]
            selected.append((selected_witness(candidate, w, s), 'provider' if intermediate else 'top', k))
            used.add(candidate.surface_id)
    else:
        containers = []
        for row in inventory:
            if not e._role_eligible(row, 'container'):
                continue
            validations = row.record.get('interaction_collision', {}).get('cavity_validations', [])
            valid = {v['region_id'] for v in validations if v['valid']}
            for witness in row.record['can_contain']['witnesses']:
                if validations and witness.get('region_id', witness['candidate_id']) not in valid:
                    continue
                for k in (4,5,6,7):
                    radius = e._float_from_bits(witness['aperture_inradius_f64_be_bits'])*e._float_from_bits(witness['frame']['extent_f64_be_bits'])*scales[k]
                    if radius >= .025:
                        containers.append((row, witness, k, radius))
        if not containers:
            raise ContractError('empty_candidate_pool:containing:container')
        row, witness, k, radius = containers[int(rng.integers(len(containers)))]
        selected.append((selected_witness(row, cavity=witness), 'container', k)); used.add(row.surface_id)
        payload_count = 1
        for _ in range(payload_count):
            candidates = [(r, scale) for r in inventory if r.surface_id not in used
                for scale in e._eligible_scale_bins(r)
                if .25*radius <= e._payload_radius(r, scale) <= 1.15*radius/math.sqrt(payload_count)]
            if not candidates:
                raise ContractError('empty_candidate_pool:containing:region_payload')
            row, k = candidates[int(rng.integers(len(candidates)))]
            selected.append((row, 'payload', k)); used.add(row.surface_id)
    return tuple(selected)


def properties(objects, config):
    import mujoco
    from . import composition as e
    model = e._build_spec(objects, config).compile()
    result = {}
    for obj in objects:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.object_id)
        result[obj.object_id] = {'mass_kg': float(model.body_mass[body]),
            'local_com_m': model.body_ipos[body].tolist(), 'principal_inertia_kg_m2': model.body_inertia[body].tolist()}
    return result


def world_com(obj, physical):
    from .composition import _rotation_matrix
    return np.array(physical[obj.object_id]['local_com_m']) @ _rotation_matrix(obj.quaternion).T + obj.position


def bottom_points(obj):
    from .composition import _rotation_matrix
    vertices = obj.materialized.surface_vertices*obj.scale @ _rotation_matrix(obj.quaternion).T + obj.position
    low = float(vertices[:,2].min())
    return vertices[vertices[:,2] <= low + max(.0005, .005*obj.scale)]


def stack_proposal_balance(objects, physical):
    checks = []
    for index, obj in enumerate(objects):
        upper = objects[index:]
        masses = np.array([physical[o.object_id]['mass_kg'] for o in upper])
        com = np.average([world_com(o, physical) for o in upper], axis=0, weights=masses)
        points = bottom_points(obj)
        margin, polygon = polygon_margin(points, com)
        height = max(.001, float(com[2] - points[:,2].min()))
        if margin < .001:
            raise ContractError(f'initial_stack_balance:{obj.object_id}:margin={margin:.6g}')
        checks.append({'body': obj.object_id, 'loaded_bodies': [o.object_id for o in upper],
            'combined_com_xyz_m': com.tolist(), 'support_polygon_xy_m': polygon,
            'margin_m': margin, 'com_height_m': height, 'margin_over_height': margin/height})
    return checks


def place(objects, category, ordinal, attempt, seed, config):
    from . import composition as e
    rng = np.random.default_rng(e._hash_u64(seed, category, ordinal, attempt, 'region-placement'))
    if category != 'stacking':
        params = e._place(objects, category, ordinal, attempt, seed)
        if category in ('containing','piled'):
            start = 1 if category == 'containing' else params['ground_layer_count']
            support_top = max(float(o.position[2]+e._rotated_bounds(o)[1][2]) for o in objects[:start])
            gaps = []
            for obj in objects[start:]:
                low, high = e._rotated_bounds(obj)
                distance = gap(category, obj.scale, rng)
                obj.position[2] = support_top-low[2]+distance
                support_top = float(obj.position[2]+high[2])
                gaps.append(distance)
            params['drop_gaps_m'] = gaps
            params['drop_release_bottom_z_m'] = [float(o.position[2]+e._rotated_bounds(o)[0][2]) for o in objects[start:]]
        params['placement_policy'] = POLICY
        return params
    for obj in objects:
        e._ground(obj)
    physical = properties(objects, config)
    gaps, offsets, selected_regions = [], [], []
    for index in range(1, len(objects)):
        lower, upper = objects[index-1], objects[index]
        witness = lower.provider_witness
        polygon = e._stackable_region_world(lower)
        # Work in the actual provider's horizontal patch basis after yaw.
        origin = polygon[0,:2]
        u, v = polygon[1,:2]-origin, polygon[3,:2]-origin
        lengths = np.array([np.linalg.norm(u),np.linalg.norm(v)])
        basis = np.array([u/lengths[0], v/lengths[1]])
        vertices = upper.materialized.bounds_vertices
        if vertices is None:
            vertices = upper.materialized.surface_vertices
        rotated = vertices*upper.scale @ e._rotation_matrix(upper.quaternion).T
        xy = rotated[:,:2] @ basis.T
        low, high = xy.min(0), xy.max(0)
        safe_low, safe_high = -low+.001, lengths-high-.001
        if np.any(safe_low >= safe_high):
            raise ContractError('stack_region_rotated_footprint_does_not_fit')
        distance = gap('stacking', upper.scale, rng)
        # A tall COM or narrow bottom shrinks the candidate offset domain.
        contact = bottom_points(upper)
        com = world_com(upper, physical)
        margin, _ = polygon_margin(contact, com)
        height = max(.001,float(com[2]-contact[:,2].min()))
        spread = float(np.clip(margin/height, .15, 1.))
        center = (safe_low+safe_high)/2
        coordinate = center + rng.uniform(-1,1,2)*(safe_high-safe_low)*.5*spread
        upper.position[:2] = origin+coordinate @ basis
        # Enforce sampled mask membership and actual surface headroom.
        frame = witness['sample_frame']
        frame_rotation = e._rotation_matrix(tuple(frame['quaternion']))
        rotation = e._rotation_matrix(lower.quaternion)
        candidate_world = rotated+upper.position
        local = (candidate_world-lower.position) @ rotation/lower.scale
        sample_xy = (local @ frame_rotation.T - frame['minimum'])[:,:2]/frame['extent']*64
        cells = np.array(witness['usable_sample_cells'])
        cell_xy = np.c_[cells%64,cells//64]+.5
        # A conservative footprint query covers holes, not just four corners.
        lo, hi = np.floor(sample_xy.min(0)).astype(int), np.floor(sample_xy.max(0)).astype(int)
        mask = np.zeros((64,64),bool); mask.flat[cells]=True
        if np.any(lo<0) or np.any(hi>=64) or not mask[lo[1]:hi[1]+1,lo[0]:hi[0]+1].all():
            raise ContractError('stack_region_footprint_crosses_unusable_cells')
        inside = (cell_xy[:,0]>=lo[0])&(cell_xy[:,0]<hi[0]+1)&(cell_xy[:,1]>=lo[1])&(cell_xy[:,1]<hi[1]+1)
        heights = np.array(witness['usable_sample_heights'])[inside]
        headroom = np.array(witness['usable_sample_headroom'])[inside]
        finite = headroom[headroom>=0]*frame['extent']*lower.scale
        if len(finite) and finite.min() < np.ptp(rotated[:,2])+distance:
            raise ContractError('stack_region_insufficient_headroom')
        # Maximum measured height prevents initial intersection with small
        # steps inside a merged region. No collider is flattened or enlarged.
        z = float(heights.max())
        source_point = (np.array([0.,0.,z])*frame['extent']+frame['minimum']) @ frame_rotation
        plane_z = float((source_point*lower.scale @ rotation.T+lower.position)[2])
        upper.position[2] = plane_z-rotated[:,2].min()+distance
        gaps.append(distance)
        offsets.append((upper.position[:2]+(rotated[:,:2].min(0)+rotated[:,:2].max(0))/2-polygon[:,:2].mean(0)).tolist())
        selected_regions.append({'provider':lower.object_id,'upper':upper.object_id,'region_id':witness['region_id'],
            'physical_group_id':witness.get('physical_group_id'),'square_polygon_xyz_m':polygon.tolist(),
            'footprint_cells_xy_bounds':[lo.tolist(),hi.tolist()], 'randomness_spread':spread})
    checks = stack_proposal_balance(objects, physical)
    return {'placement_policy': POLICY, 'attempt':attempt,'proposal_ordinal':ordinal,
        'drop_gaps_m':gaps,'provider_xy_offsets_m':offsets,'selected_support_regions':selected_regions,
        'initial_balance':checks,'physical_properties':physical,
        'stackable_region_initial_checks':e._validate_stackable_regions(objects)}


class BalanceRecorder:
    """Sample measured contact wrenches throughout the final quiet window."""
    def __init__(self, model, body_ids, names, scales, static, category):
        self.model=model; self.ids=list(body_ids); self.names=list(names); self.scales=np.asarray(scales)
        self.static=list(static); self.category=category
        self.index={int(b):i for i,b in enumerate(body_ids)}
        self.masses=np.asarray([model.body_mass[b] for b in body_ids])
        self.samples=0; self.max_force=0.; self.max_torque=0.; self.minimum_margin=None
        self.last={}; self.initial={}

    def start(self, data):
        import mujoco
        mujoco.mj_forward(self.model,data)
        worst=min((float(data.contact[i].dist) for i in range(data.ncon)), default=0.)
        if worst < -.001:
            raise ContractError(f'initial_collision_penetration:distance={worst:.7g}')
        self.initial={'minimum_contact_distance_m':worst,'objects':[{'object_id':name,
            'mass_kg':float(self.masses[i]),'com_xyz_m':data.xipos[self.ids[i]].tolist(),
            'principal_inertia_kg_m2':self.model.body_inertia[self.ids[i]].tolist(),
            'static':self.static[i]} for i,name in enumerate(self.names)]}

    def capture(self,data):
        import mujoco
        mujoco.mj_forward(self.model,data)
        com=data.xipos[self.ids].copy()
        forces=np.zeros((len(self.ids),3));torques=np.zeros_like(forces); contacts=[]
        for k in range(data.ncon):
            contact=data.contact[k]
            left=self.index.get(int(self.model.geom_bodyid[contact.geom1]))
            right=self.index.get(int(self.model.geom_bodyid[contact.geom2]))
            if left==right:continue
            wrench=np.zeros(6);mujoco.mj_contactForce(self.model,data,k,wrench)
            frame=np.asarray(contact.frame).reshape(3,3)
            force=frame.T@wrench[:3];torque=frame.T@wrench[3:]
            if np.linalg.norm(force)<1e-9:continue
            for member,sign in ((left,-1),(right,1)):
                if member is not None:
                    forces[member]+=sign*force
                    torques[member]+=np.cross(contact.pos-com[member],sign*force)+sign*torque
            contacts.append({'left':left,'right':right,'position_xyz_m':contact.pos.tolist(),'force_on_right_n':force.tolist()})
        forces+=self.masses[:,None]*np.asarray(self.model.opt.gravity)
        dynamic=np.array([not s for s in self.static])
        weights=np.maximum(self.masses*9.81,1e-12)
        residual=np.linalg.norm(forces,axis=1)/weights
        torque_residual=np.linalg.norm(torques,axis=1)/(weights*self.scales)
        self.max_force=max(self.max_force,float(residual[dynamic].max()))
        self.max_torque=max(self.max_torque,float(torque_residual[dynamic].max()))
        cuts=[]
        if self.category=='stacking':
            for start in range(len(self.ids)):
                if self.static[start]:continue
                upper=set(range(start,len(self.ids)))
                points=[]
                for contact in contacts:
                    left,right=contact['left'],contact['right']
                    if (left in upper)==(right in upper):continue
                    upward=contact['force_on_right_n'][2]*(1 if right in upper else -1)
                    if upward>1e-7:points.append(contact['position_xyz_m'])
                center=np.average(com[start:],axis=0,weights=self.masses[start:])
                margin,polygon=polygon_margin(points,center) if points else (-1.,[])
                self.minimum_margin=margin if self.minimum_margin is None else min(self.minimum_margin,margin)
                cuts.append({'loaded_bodies':self.names[start:],'combined_com_xyz_m':center.tolist(),
                    'contact_polygon_xy_m':polygon,'contact_plane_z_m':float(np.mean(np.asarray(points)[:,2])) if points else None,
                    'margin_m':margin})
        self.samples+=1
        self.last={'objects':[{'object_id':name,'com_xyz_m':com[i].tolist(),'mass_kg':float(self.masses[i]),
            'force_residual_weight_fraction':float(residual[i]),'torque_residual_weight_length_fraction':float(torque_residual[i])}
            for i,name in enumerate(self.names) if not self.static[i]],'contacts':contacts,'stack_interfaces':cuts}

    def finish(self):
        if not self.samples:raise ContractError('missing_balance_samples')
        if self.max_force>POLICY['balance_force_residual_weight_max']:
            raise ContractError(f'balance_force_residual:{self.max_force:.6g}')
        if self.max_torque>POLICY['balance_torque_residual_weight_length_max']:
            raise ContractError(f'balance_torque_residual:{self.max_torque:.6g}')
        if self.minimum_margin is not None and self.minimum_margin < -.0002:
            raise ContractError(f'stack_load_outside_contact_polygon:{self.minimum_margin:.6g}')
        return {'policy':POLICY,'samples':self.samples,'initial':self.initial,'final':self.last,
            'maximum_force_residual_weight_fraction':self.max_force,
            'maximum_torque_residual_weight_length_fraction':self.max_torque,
            'minimum_stack_margin_m':self.minimum_margin}
