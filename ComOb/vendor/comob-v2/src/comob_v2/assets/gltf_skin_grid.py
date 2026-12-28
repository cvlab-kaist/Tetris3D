"""Recover only a complete canonical surface invariant to encoded skin weights.

The strict decoder and all valid inputs retain their existing behavior. This
fallback uses isolated decoder instances for proof witnesses. It returns a
representative only after the full original face filtering and normalization
are proved identical for all accepted encoded nonnegative blends. Witness
weights never replace source weights or alter the source bytes.
"""
from fractions import Fraction
import ctypes
import importlib.util
import math
from pathlib import Path
import sys
import uuid

import numpy as np

POLICY = 'full-canonical-grid-invariant-over-encoded-declared-skin-blends-v1'
AMBIGUOUS_IMAGE_ERRORS = frozenset({
    'Malformed skin blend has different declared joint images',
    'Malformed skin blend has different declared influence basis positions',
})

def decode_rest_pose_with_grid_recovery(data, document, *, max_vertices, max_faces, include_legacy=False):
    """Keep strict decoding first, then require the full canonical certificate."""
    from . import gltf_rest_pose
    try:
        return gltf_rest_pose.decode_rest_pose(data, document, max_vertices=max_vertices,
            max_faces=max_faces, include_legacy=include_legacy)
    except gltf_rest_pose.RestPoseError as exc:
        if str(exc) not in AMBIGUOUS_IMAGE_ERRORS:
            raise
    return recover_grid_invariant_pose(data, document, max_vertices=max_vertices,
        max_faces=max_faces, include_legacy=include_legacy)


def recover_grid_invariant_pose(data, document, *, max_vertices, max_faces, include_legacy=False):
    """Use an isolated strict decoder; no global parser class is replaced."""
    from . import gltf_rest_pose
    from .importer import Y_UP_TO_Z_UP
    from ..tags import general
    name = '_comob_skin_grid_reference_' + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, Path(gltf_rest_pose.__file__))
    strict = importlib.util.module_from_spec(spec)
    sys.modules[name] = strict
    try:
        spec.loader.exec_module(strict)
        # A box already inconclusive before rounding-error expansion cannot
        # satisfy this sufficient interval certificate after expansion. Keep
        # the complete source topology in this inexpensive first check.
        basis = influence_basis_box(data, document, strict, max_vertices=max_vertices, max_faces=max_faces)
        basis_ends = np.stack([basis['lower'] @ Y_UP_TO_Z_UP.T, basis['upper'] @ Y_UP_TO_Z_UP.T])
        invariant_canonical_surface(basis['vertices'] @ Y_UP_TO_Z_UP.T, basis['faces'],
            basis_ends.min(0), basis_ends.max(0), general)
        del basis, basis_ends
        value = full_blend_box(data, document, strict, max_vertices=max_vertices, max_faces=max_faces)
        require(value['recovered_vertices'] > 0, 'No malformed skin blend to recover')
        require(np.isin(Y_UP_TO_Z_UP, [-1, 0, 1]).all()
                and np.all(np.abs(Y_UP_TO_Z_UP).sum(0) == 1)
                and np.all(np.abs(Y_UP_TO_Z_UP).sum(1) == 1), 'Unknown coordinate permutation')
        vertices = value['vertices'] @ Y_UP_TO_Z_UP.T
        endpoints = np.stack([value['lower'] @ Y_UP_TO_Z_UP.T, value['upper'] @ Y_UP_TO_Z_UP.T])
        proof = invariant_canonical_surface(vertices, value['faces'], endpoints.min(0), endpoints.max(0), general)
        evidence = dict(policy=POLICY, full_canonical_proof=proof,
            malformed_vertices=value['recovered_vertices'], influence_basis_checks=value['influence_basis_checks'],
            arithmetic_evidence=value['arithmetic_evidence'], weights_modified=False,
            joint_assignments_modified=False, source_bytes_modified=False,
            world_coordinates_are_canonical_equivalence_representative=True)
        return gltf_rest_pose.RestPoseGeometry(value['vertices'], value['faces'], len(strict.active_nodes(document)),
            value['primitives'], [dict(canonical_grid_recovery=evidence)],
            value['legacy_vertices'] if include_legacy else None)
    finally:
        sys.modules.pop(name, None)


class OutsideProofScope(ValueError):
    pass


def require(value, message):
    if not value:
        raise OutsideProofScope(message)


def rational(value):
    return Fraction.from_float(float(value))


def outward(value, direction):
    rounded = float(value)
    require(math.isfinite(rounded), 'Bound does not fit binary64')
    represented = rational(rounded)
    if (direction < 0 and represented > value) or (direction > 0 and represented < value):
        rounded = float(np.nextafter(rounded, -np.inf if direction < 0 else np.inf))
    require(math.isfinite(rounded), 'Outward bound does not fit binary64')
    return rounded


def binary64_environment():
    require(np.finfo(np.float64).nmant == 52, 'Requires IEEE binary64')
    # Linux/glibc FE_TONEAREST is zero. Refuse an unknown rounding environment.
    function = ctypes.CDLL(None).fegetround
    function.restype = ctypes.c_int
    require(function() == 0, 'Requires rounding to nearest')


def bound_declared_blends(matrices, homogeneous, sum_tolerance):
    """Enclose all valid *encoded* weights for one already-evaluated point.

    For N slots, each coordinate sums 4N triple products. The original einsum
    and attribute-set additions use fewer than 16N+16 rounded operations on
    any term's path, irrespective of reduction order or fused multiply-add.
    Thus |error_i| <= gamma_m * S * max_k sum_j |M[k,i,j]*p[j]|.

    FLOAT32 and decoded normalized uint8/uint16 weights are on a dyadic
    lattice no finer than 2**-149. Matrix/point input lattices give an exact
    lower bound on any nonzero intermediate, proving no underflow before
    applying the relative-error model. Separate magnitude bounds prove no
    overflow, and a lattice/denominator bound covers the final division.

    Positive homogeneous joint images make the exact Cartesian blend a
    convex combination. Its interval plus the derived arithmetic error is
    independent of unknown weights. No vertex weights are selected here.
    """
    binary64_environment()
    matrices = np.asarray(matrices, dtype=np.float64)
    homogeneous = np.asarray(homogeneous, dtype=np.float64)
    require(matrices.ndim == 3 and matrices.shape[1:] == (4, 4)
            and len(matrices) > 0 and len(matrices) % 4 == 0, 'Incomplete declared slots')
    require(homogeneous.shape == (4,), 'Invalid homogeneous point')
    require(np.isfinite(matrices).all() and np.isfinite(homogeneous).all(), 'Nonfinite operands')
    tolerance = rational(sum_tolerance)
    require(0 <= tolerance < Fraction(1, 2), 'Sum tolerance outside proof scope')
    n = len(matrices)
    unit = Fraction(1, 2**53)
    operation_bound = 16*n + 16
    require(operation_bound*unit < Fraction(1, 4), 'Too many rounded operations')
    gamma = operation_bound*unit / (1-operation_bound*unit)
    mm = [[[rational(x) for x in row] for row in matrix] for matrix in matrices]
    pp = [rational(x) for x in homogeneous]
    matrix_bits = max(x.denominator.bit_length()-1 for matrix in mm for row in matrix for x in row)
    point_bits = max(x.denominator.bit_length()-1 for x in pp)
    lattice_bits = 149 + matrix_bits + point_bits
    require(lattice_bits <= 1022, 'Cannot prove product/addition underflow absent')
    products = [[[x*y for x, y in zip(row, pp)] for row in matrix] for matrix in mm]
    images = [[sum(row) for row in matrix] for matrix in products]
    absolute = [[sum(abs(x) for x in row) for row in matrix] for matrix in products]
    require(all(row[3] > 0 for row in images), 'Nonpositive homogeneous joint image')
    magnitude = [max(row[i] for row in absolute) for i in range(4)]
    errors = [gamma*x for x in magnitude]
    denominator_min = min(row[3] for row in images)
    require(denominator_min > errors[3], 'Denominator sign is not proved')

    # Positive summation and the original < 0.5 sum tolerance imply these
    # deliberately broad bounds on the exact sum S of accepted weights.
    sum_low, sum_high = (1-tolerance)/2, 2*(1+tolerance)
    maximum = rational(np.finfo(np.float64).max)
    multiplication_bounds = [
        sum_high*max(abs(x) for matrix in mm for row in matrix for x in row),
        sum_high*max(abs(x) for x in pp),
        max(abs(x) for matrix in products for row in matrix for x in row),
        sum_high*max(magnitude),
    ]
    require(max(multiplication_bounds) < maximum/8, 'Cannot prove intermediate overflow absent')
    denominator_high = sum_high*(magnitude[3]+errors[3])
    minimum_nonzero = Fraction(1, 2**lattice_bits)
    require(minimum_nonzero/denominator_high >= rational(np.finfo(np.float64).tiny),
            'Cannot prove division underflow absent')
    lower, upper, radii = [], [], []
    for axis in range(3):
        ratios = [row[axis]/row[3] for row in images]
        exact_low, exact_high = min(ratios), max(ratios)
        radius = (errors[axis] + max(abs(exact_low), abs(exact_high))*errors[3]) / (denominator_min-errors[3])
        lo, hi = exact_low-radius, exact_high+radius
        rounding = unit*max(abs(lo), abs(hi))
        lo -= rounding; hi += rounding
        require(max(abs(lo), abs(hi)) < maximum/2, 'Cannot prove division overflow absent')
        lower.append(outward(lo, -1)); upper.append(outward(hi, 1)); radii.append(outward(radius+rounding, 1))
    return dict(lower=np.array(lower), upper=np.array(upper),
        evidence=dict(declared_slots=n, operation_bound=operation_bound,
            gamma_upper=outward(gamma, 1), encoded_weight_lattice_bits=149,
            product_lattice_bits=lattice_bits, no_underflow_proved=True, no_overflow_proved=True,
            real_weight_sum_enclosure=[outward(sum_low, -1), outward(sum_high, 1)],
            cartesian_rounding_error_upper=radii,
            arithmetic='exact-rational-gamma-and-dyadic-no-underflow-v1'))


def full_blend_box(data, document, strict, *, max_vertices, max_faces):
    """Preserve the complete original scene and expand only malformed rows."""
    value = influence_basis_box(data, document, strict, max_vertices=max_vertices, max_faces=max_faces)
    access = strict.Accessors(data, document, max(16*max_vertices, 3*max_faces, 65536))
    transforms = strict.Transforms(document)
    skins, evidence = {}, []
    offset = 0
    for node_id in strict.active_nodes(document):
        node = document['nodes'][node_id]
        if 'mesh' not in node:
            continue
        mesh = document['meshes'][node['mesh']]
        for primitive_id, primitive in enumerate(mesh['primitives']):
            if primitive.get('mode', 4) not in (4, 5, 6):
                continue
            attrs = primitive['attributes']
            original = access.get(attrs['POSITION'])
            ids = access.get(primitive['indices']).reshape(-1) if 'indices' in primitive else np.arange(len(original))
            if not len(ids):
                continue
            referenced = np.unique(ids)
            if 'skin' in node:
                sets = sorted(int(k.split('_')[1]) for k in attrs if k.startswith('WEIGHTS_'))
                totals = np.zeros(len(referenced)); bad = np.zeros(len(referenced), dtype=bool)
                tolerance = 1e-5
                for number in sets:
                    definition = document['accessors'][attrs[f'WEIGHTS_{number}']]
                    component = definition['componentType']
                    require(component == 5126 or (component in (5121, 5123) and definition.get('normalized')),
                            'Weight encoding outside proof scope')
                    weights = access.get(attrs[f'WEIGHTS_{number}'])[referenced].astype(np.float64)
                    bad |= ~np.isfinite(weights).all(axis=1) | (weights < 0).any(axis=1)
                    totals += weights.sum(axis=1)
                    if component != 5126:
                        tolerance += 2./(255 if component == 5121 else 65535)
                bad |= ~np.isfinite(totals) | (totals <= 0) | (np.abs(totals-1.) > tolerance)
                if bad.any():
                    points = original[referenced].astype(np.float64)
                    targets = primitive.get('targets', [])
                    morph = np.asarray(node.get('weights', mesh.get('weights', [0.]*len(targets))), dtype=np.float64)
                    for weight, target in zip(morph, targets):
                        if weight != 0 and 'POSITION' in target:
                            points += weight*access.get(target['POSITION'])[referenced]
                    homogeneous = np.c_[points, np.ones(len(points))]
                    skin_id = node['skin']
                    if skin_id not in skins:
                        skin = document['skins'][skin_id]; joints = skin['joints']
                        if 'inverseBindMatrices' in skin:
                            inverse = access.get(skin['inverseBindMatrices'])[:len(joints)].reshape(-1, 4, 4).transpose(0, 2, 1)
                        else:
                            inverse = np.tile(np.eye(4), (len(joints), 1, 1))
                        skins[skin_id] = np.stack([transforms.global_matrix(joint) @ inverse[j] for j, joint in enumerate(joints)])
                    joint_ids = np.concatenate([access.get(attrs[f'JOINTS_{number}'])[referenced] for number in sets], axis=1)
                    for row in np.flatnonzero(bad):
                        bound = bound_declared_blends(skins[skin_id][joint_ids[row]], homogeneous[row], tolerance)
                        index = offset+int(row)
                        require(np.all(bound['lower'] <= value['lower'][index])
                                and np.all(bound['upper'] >= value['upper'][index]), 'Basis escaped full arithmetic enclosure')
                        value['lower'][index] = bound['lower']; value['upper'][index] = bound['upper']
                        evidence.append(dict(node=node_id, primitive=primitive_id, source_row=int(referenced[row]),
                            output_row=index, **bound['evidence']))
            offset += len(referenced)
    require(offset == len(value['vertices']) and len(evidence) == value['recovered_vertices'], 'Scene coverage mismatch')
    value['arithmetic_evidence'] = evidence
    return value


def invariant_canonical_surface(vertices, faces, lower, upper, general):
    """Prove source face filtering and every original grid iteration invariant."""
    binary64_environment()
    require(vertices.shape == lower.shape == upper.shape and np.isfinite(lower).all()
            and np.isfinite(upper).all() and np.all(lower <= vertices)
            and np.all(vertices <= upper), 'Invalid full-scene enclosure')
    distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])
    candidate = faces[distinct]
    original_mask = general._nondegenerate_faces(vertices, candidate)
    uncertain = np.any((lower != upper)[candidate], axis=(1, 2))
    selected = candidate[uncertain]
    if len(selected):
        down = lambda x: np.nextafter(x, -np.inf)
        up = lambda x: np.nextafter(x, np.inf)
        a, b, c = selected.T
        e1 = (down(lower[b]-upper[a]), up(upper[b]-lower[a]))
        e2 = (down(lower[c]-upper[a]), up(upper[c]-lower[a]))
        def product(a0, a1, b0, b1):
            values = np.stack([a0*b0, a0*b1, a1*b0, a1*b1])
            return down(values.min(0)), up(values.max(0))
        cl, ch = [], []
        for i, j in ((1, 2), (2, 0), (0, 1)):
            p = product(e1[0][:, i], e1[1][:, i], e2[0][:, j], e2[1][:, j])
            q = product(e1[0][:, j], e1[1][:, j], e2[0][:, i], e2[1][:, i])
            cl.append(down(p[0]-q[1])); ch.append(up(p[1]-q[0]))
        cl, ch = np.stack(cl, axis=1), np.stack(ch, axis=1)
        require(np.isfinite(cl).all() and np.isfinite(ch).all(), 'Nonfinite cross-product enclosure')
        require(np.all(np.any((cl > 0) | (ch < 0), axis=1)) and original_mask[uncertain].all(),
                'Source nondegenerate-face predicate is not invariant over enclosure')
    active = candidate[original_mask]
    iterations = []
    while len(active):
        referenced, inverse = np.unique(active, return_inverse=True)
        surface_faces = inverse.reshape(-1, 3).astype('<u4')
        box = normalized_grid_box(lower[referenced], upper[referenced], general.GRID_DENOMINATOR)
        require(box['same_grid_over_input_box'], 'Original normalized grid differs over full arithmetic enclosure')
        points = vertices[referenced]
        minimum, maximum = points.min(0), points.max(0)
        center = (minimum+maximum)*.5
        extent = float((maximum-minimum).max())
        grid = np.rint((points-center)*(general.GRID_DENOMINATOR/extent)).astype('<i8')
        kept = general._grid_nondegenerate_faces(grid, surface_faces)
        iterations.append(dict(vertices=len(points), faces=len(active), grid_faces_removed=int((~kept).sum()),
            maximum_grid_interval_width=box['maximum_grid_interval_width']))
        if kept.all():
            reference = general._canonical_surface(vertices, faces)
            require(np.array_equal(reference.vertices_int, grid) and np.array_equal(reference.faces, surface_faces),
                    'Canonical reference replay differs')
            return dict(canonical_surface_invariant_over_encoded_blends=True,
                source_vertices=len(vertices), source_faces=len(faces),
                uncertain_source_faces=int(uncertain.sum()), repeated_index_faces_removed=int((~distinct).sum()),
                source_degenerate_faces_removed=int((~original_mask).sum()), iterations=iterations,
                canonical_surface_equivalence_id=reference.surface_equivalence_id,
                canonical_vertices=len(grid), canonical_faces=len(surface_faces),
                grid_denominator=general.GRID_DENOMINATOR, source_publication_qualified=False)
        active = active[kept]
    raise OutsideProofScope('Source has no surviving canonical surface')


def influence_basis_box(data, document, strict, *, max_vertices, max_faces):
    """Measure all original-decoder influence-basis outputs without qualifying a repair."""
    import numpy as np
    accessor_class = strict.Accessors
    access = accessor_class(data, document, max(16*max_vertices, 3*max_faces, 65536))
    vertices_out, faces_out, legacy_out, lower_out, upper_out = [], [], [], [], []
    offset = recovered = basis_checks = primitives = 0
    for node_id in strict.active_nodes(document):
        node = document['nodes'][node_id]
        if 'mesh' not in node:
            continue
        mesh = document['meshes'][node['mesh']]
        for primitive in mesh['primitives']:
            if primitive.get('mode', 4) not in (4, 5, 6):
                continue
            attrs = primitive['attributes']
            positions = access.get(attrs['POSITION'])
            ids = access.get(primitive['indices']).reshape(-1) if 'indices' in primitive else np.arange(len(positions))
            if not len(ids):
                continue
            referenced = np.unique(ids)
            # Isolate one instance while preserving its complete node/joint
            # hierarchy, mesh defaults, transforms and original binary data.
            isolated = dict(document)
            isolated['nodes'] = [{k:v for k,v in n.items() if k != 'mesh'} for n in document['nodes']]
            isolated['nodes'][node_id]['mesh'] = len(document['meshes'])
            isolated['meshes'] = document['meshes'] + [dict(mesh, primitives=[primitive])]
            sets = []
            original_weights = {}
            malformed = np.zeros(len(referenced), dtype=bool)
            if 'skin' in node:
                sets = sorted(int(k.split('_')[1]) for k in attrs if k.startswith('WEIGHTS_'))
                totals = np.zeros(len(referenced))
                tolerance = 1e-5
                for number in sets:
                    wa = attrs[f'WEIGHTS_{number}']
                    values = access.get(wa)
                    original_weights[wa] = values
                    selected = values[referenced].astype(np.float64)
                    malformed |= (~np.isfinite(selected).all(axis=1)) | (selected < 0).any(axis=1)
                    totals += selected.sum(axis=1)
                    component = document['accessors'][wa]['componentType']
                    if component != 5126:
                        tolerance += 2. / (255 if component == 5121 else 65535)
                malformed |= ~np.isfinite(totals) | (totals <= 0) | (np.abs(totals-1.) > tolerance)
            bad_rows = referenced[malformed]
            recovered += len(bad_rows)
            baseline = None
            choices = 4*len(sets) if len(bad_rows) else 1
            for slot in range(choices):
                overrides = {}
                if len(bad_rows):
                    # One-hot vectors are the vertices of the space of all
                    # valid blends. Check every slot, including original zeros.
                    assert len(original_weights) == len(sets), 'Shared weight accessors require separate proof'
                    for number in sets:
                        wa = attrs[f'WEIGHTS_{number}']
                        values = original_weights[wa].copy()
                        values[bad_rows] = 0
                        if number == slot // 4:
                            values[bad_rows, slot % 4] = 1
                        overrides[wa] = values

                class WitnessAccessors(accessor_class):
                    def get(self, index):
                        return overrides[index] if index in overrides else super().get(index)

                strict.Accessors = WitnessAccessors
                try:
                    value = strict.decode_rest_pose(data, isolated, max_vertices=max_vertices,
                        max_faces=max_faces, include_legacy=True)
                finally:
                    strict.Accessors = accessor_class
                if baseline is None:
                    baseline = value
                    lower = value.vertices.copy(); upper = value.vertices.copy()
                else:
                    if not (np.array_equal(value.faces, baseline.faces)
                            and np.array_equal(value.legacy_vertices, baseline.legacy_vertices)):
                        raise ValueError('Original decoder influence bases have different topology or legacy geometry')
                    lower = np.minimum(lower, value.vertices); upper = np.maximum(upper, value.vertices)
                if len(bad_rows):
                    basis_checks += 1
            vertices_out.append(baseline.vertices)
            lower_out.append(lower); upper_out.append(upper)
            faces_out.append(baseline.faces + offset)
            legacy_out.append(baseline.legacy_vertices)
            offset += len(baseline.vertices)
            primitives += 1
    vertices = np.concatenate(vertices_out)
    faces = np.concatenate(faces_out)
    assert len(vertices) <= max_vertices and len(faces) <= max_faces
    return dict(vertices=vertices, faces=faces, legacy_vertices=np.concatenate(legacy_out),
        lower=np.concatenate(lower_out), upper=np.concatenate(upper_out),
        recovered_vertices=recovered, influence_basis_checks=basis_checks, primitives=primitives)


def normalized_grid_box(lower, upper, denominator):
    """Conservatively enclose the original normalization of the supplied box.

    Only the input box is established here. In particular, this does not claim
    that all floating skinning evaluations or face-filtering outcomes lie in it.
    """
    import numpy as np
    assert lower.shape == upper.shape and lower.ndim == 2 and lower.shape[1] == 3 and len(lower)
    assert np.isfinite(lower).all() and np.isfinite(upper).all() and np.all(lower <= upper)
    down=lambda x:np.nextafter(x,-np.inf)
    up=lambda x:np.nextafter(x,np.inf)
    minimum_low, minimum_high = lower.min(0), upper.min(0)
    maximum_low, maximum_high = lower.max(0), upper.max(0)
    center_low=down(down(minimum_low+maximum_low)*.5)
    center_high=up(up(minimum_high+maximum_high)*.5)
    extent_low=float(down(maximum_low-minimum_high).max())
    extent_high=float(up(maximum_high-minimum_low).max())
    if not 0 < extent_low <= extent_high < np.inf:
        return dict(positive_extent_proved=False,same_grid_over_input_box=False,source_publication_qualified=False)
    scale_low=down(denominator/extent_high);scale_high=up(denominator/extent_low)
    delta_low=down(lower-center_high);delta_high=up(upper-center_low)
    products=np.stack([delta_low*scale_low,delta_low*scale_high,delta_high*scale_low,delta_high*scale_high])
    scaled_low=down(products.min(0));scaled_high=up(products.max(0))
    assert np.isfinite(scaled_low).all() and np.isfinite(scaled_high).all()
    agree=np.all(np.rint(scaled_low)==np.rint(scaled_high),axis=1)
    return dict(positive_extent_proved=True,same_grid_over_input_box=bool(agree.all()),
        vertices=len(lower),vertices_crossing_grid_cells=int((~agree).sum()),
        maximum_grid_interval_width=float((scaled_high-scaled_low).max()),
        normalization_extent_interval=[extent_low,extent_high],grid_denominator=denominator,
        arithmetic='float64-outward-each-normalization-operation-v1',
        source_publication_qualified=False,
        remaining_proof_requirements=['Bound arbitrary valid blend arithmetic, beyond evaluated basis endpoints.',
            'Prove the original referenced/degenerate-face filtering and normalization iteration invariant.',
            'Independently replay complete original source geometry, metadata, colliders and consumer before any publication.'])


