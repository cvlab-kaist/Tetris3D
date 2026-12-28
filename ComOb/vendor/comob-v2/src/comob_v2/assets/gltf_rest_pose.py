"""Evaluate default GLB skin and morph geometry before rigid normalization.

Animation channels are not sampled. Skin vertices use joint-global times
inverse-bind matrices, without the mesh node's global transform. Rigid
instances still use their own node transforms. No instance or triangle is
selected by appearance, size or downstream physics outcomes.
"""
from dataclasses import dataclass
import struct

import numpy as np
from scipy.spatial.transform import Rotation


class RestPoseError(ValueError):
    pass


UNIQUE_DECLARED_IMAGE_POLICY = 'exact-common-position-of-all-declared-joint-slots-v1'


def require(condition, message):
    if not condition:
        raise RestPoseError(message)


def active_nodes(document):
    nodes = document.get('nodes', [])
    scenes = document.get('scenes', [])
    selected = document.get('scene', 0)
    require(type(selected) is int and 0 <= selected < len(scenes), 'Invalid default scene')
    pending = list(scenes[selected].get('nodes', []))
    visited = set()
    while pending:
        index = pending.pop()
        require(type(index) is int and 0 <= index < len(nodes) and index not in visited,
                'Invalid, repeated or cyclic default-scene node')
        visited.add(index)
        pending.extend(nodes[index].get('children', []))
    return sorted(visited)


def needs_rest_pose(document):
    # Leave the existing parser and ordering entirely alone for ordinary files.
    nodes = document.get('nodes', [])
    meshes = document.get('meshes', [])
    if not any('skin' in n or any(n.get('weights', [])) for n in nodes) and not any(any(m.get('weights', [])) for m in meshes):
        return False
    for index in active_nodes(document):
        node = nodes[index]
        if 'mesh' in node:
            mesh = meshes[node['mesh']]
            if 'skin' in node or any(node.get('weights', mesh.get('weights', []))):
                return True
    return False


class Accessors:
    """Bounded GLB accessors, including strides, normalized and sparse values."""
    DTYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
    WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}

    def __init__(self, data, document, max_elements):
        self.document = document
        self.max_elements = max_elements
        chunks = []
        offset = 12
        while offset < len(data):
            require(offset + 8 <= len(data), 'Truncated GLB chunk')
            size, kind = struct.unpack_from('<II', data, offset)
            offset += 8
            require(offset + size <= len(data), 'Truncated GLB payload')
            if kind == 0x004E4942:
                chunks.append(memoryview(data)[offset:offset+size])
            offset += size
        buffers = document.get('buffers', [])
        require(len(chunks) == len(buffers) == 1 and 'uri' not in buffers[0],
                'Rest pose requires one embedded GLB buffer')
        require(0 <= buffers[0]['byteLength'] <= len(chunks[0]), 'Invalid GLB buffer length')
        self.binary = chunks[0][:buffers[0]['byteLength']]
        self.cache = {}

    def view(self, index):
        views = self.document.get('bufferViews', [])
        require(type(index) is int and 0 <= index < len(views), 'Invalid buffer view')
        view = views[index]
        require(view.get('buffer') == 0 and not view.get('extensions'), 'Unsupported buffer view layout')
        start = view.get('byteOffset', 0)
        length = view['byteLength']
        require(type(start) is type(length) is int and start >= 0 and length >= 0
                and start + length <= len(self.binary), 'Buffer view exceeds its buffer')
        return self.binary[start:start+length], view

    def array(self, view_index, offset, count, width, dtype, *, sparse=False):
        raw, view = self.view(view_index)
        stride = view.get('byteStride', dtype.itemsize * width)
        require(not sparse or 'byteStride' not in view, 'Sparse data cannot be interleaved')
        require(type(offset) is type(count) is type(stride) is int and offset >= 0 and count >= 0
                and stride >= dtype.itemsize * width and stride % dtype.itemsize == 0,
                'Invalid accessor dimensions or stride')
        require(count * width <= self.max_elements, 'Accessor resource limit exceeded')
        end = offset + (count-1)*stride + width*dtype.itemsize if count else offset
        require(end <= len(raw), 'Accessor exceeds its buffer view')
        return np.ndarray((count, width), dtype=dtype, buffer=raw,
                          offset=offset, strides=(stride, dtype.itemsize))

    def get(self, index):
        if index in self.cache:
            return self.cache[index]
        definitions = self.document.get('accessors', [])
        require(type(index) is int and 0 <= index < len(definitions), 'Invalid accessor index')
        item = definitions[index]
        require(item['type'] in self.WIDTHS and item['componentType'] in self.DTYPES,
                'Unsupported accessor type')
        dtype = np.dtype(self.DTYPES[item['componentType']])
        width, count = self.WIDTHS[item['type']], item['count']
        require(type(count) is int and 0 <= count and count*width <= self.max_elements,
                'Accessor resource limit exceeded')
        if 'bufferView' in item:
            value = self.array(item['bufferView'], item.get('byteOffset', 0), count, width, dtype)
        else:
            require(item.get('byteOffset', 0) == 0, 'Accessor without a view has an offset')
            value = np.zeros((count, width), dtype=dtype)
        sparse = item.get('sparse')
        if sparse:
            number = sparse['count']
            require(type(number) is int and 0 <= number <= count, 'Invalid sparse count')
            indices = sparse['indices']
            require(indices['componentType'] in (5121, 5123, 5125), 'Invalid sparse index type')
            positions = self.array(indices['bufferView'], indices.get('byteOffset', 0), number, 1,
                                   np.dtype(self.DTYPES[indices['componentType']]), sparse=True).reshape(-1)
            require(not len(positions) or (positions[-1] < count and np.all(positions[1:] > positions[:-1])),
                    'Sparse indices are not ordered or exceed the accessor')
            changes = sparse['values']
            replacement = self.array(changes['bufferView'], changes.get('byteOffset', 0), number, width, dtype, sparse=True)
            value = value.copy()
            value[positions] = replacement
        if item.get('normalized'):
            require(dtype.kind in 'ui' and dtype.itemsize <= 2, 'Invalid normalized accessor component type')
            value = value.astype(np.float64) / np.iinfo(dtype).max
            if dtype.kind == 'i':
                value = np.maximum(value, -1.)
        self.cache[index] = value
        return value


class Transforms:
    def __init__(self, document):
        self.nodes = document.get('nodes', [])
        self.parents = {}
        self.cache = {}
        for index, node in enumerate(self.nodes):
            for child in node.get('children', []):
                require(type(child) is int and 0 <= child < len(self.nodes) and child not in self.parents,
                        'Invalid node parent hierarchy')
                self.parents[child] = index

    def global_matrix(self, index, visiting=frozenset()):
        require(type(index) is int and 0 <= index < len(self.nodes) and index not in visiting,
                'Invalid or cyclic joint hierarchy')
        if index in self.cache:
            return self.cache[index]
        node = self.nodes[index]
        if 'matrix' in node:
            require(not any(name in node for name in ('translation', 'rotation', 'scale')),
                    'Node mixes matrix and TRS transforms')
            matrix = np.asarray(node['matrix'], dtype=np.float64)
            require(matrix.shape == (16,), 'Invalid node matrix')
            matrix = matrix.reshape(4, 4).T
        else:
            q = np.asarray(node.get('rotation', [0, 0, 0, 1]), dtype=np.float64)
            position = np.asarray(node.get('translation', [0, 0, 0]), dtype=np.float64)
            scale = np.asarray(node.get('scale', [1, 1, 1]), dtype=np.float64)
            require(q.shape == (4,) and position.shape == scale.shape == (3,)
                    and np.isfinite(q).all() and abs(float(q @ q)-1.) <= 1e-5,
                    'Invalid node TRS transform')
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(q).as_matrix() @ np.diag(scale)
            matrix[:3, 3] = position
        require(np.isfinite(matrix).all() and np.max(np.abs(matrix[3]-[0, 0, 0, 1])) < 1e-7,
                'Nonfinite or non-affine node transform')
        if index in self.parents:
            matrix = self.global_matrix(self.parents[index], visiting | {index}) @ matrix
        self.cache[index] = matrix
        return matrix


@dataclass
class RestPoseGeometry:
    vertices: np.ndarray
    faces: np.ndarray
    node_count: int
    instance_count: int
    instances: list
    legacy_vertices: np.ndarray | None = None


def unique_declared_joint_positions(access, attributes, sets, referenced, homogeneous,
                                    joint_matrices, malformed):
    """Recover only a position independent of every declared joint weight.

    Every JOINTS slot participates, including zero-weight slots and later
    attribute sets. If all of their Cartesian images are exactly equal, every
    valid normalized nonnegative blend over those slots has that same image.
    No new weights, joint assignments, pose samples or geometric tolerance are
    introduced. Ambiguous vertices reject the complete source.
    """
    indices = np.flatnonzero(malformed)
    recovered = np.empty((len(indices), 3), dtype=np.float64)
    for start in range(0, len(indices), 8192):
        selected = indices[start:start+8192]
        common = None
        accumulator_common = None
        for number in sets:
            joints = access.get(attributes[f'JOINTS_{number}'])[referenced[selected]]
            matrices = joint_matrices[joints]
            images = np.einsum('nkij,nj->nki', matrices, homogeneous[selected])
            require(np.isfinite(images).all() and np.all(images[:, :, 3] > 0),
                    'Malformed blend has invalid declared joint images')
            positions = images[:, :, :3] / images[:, :, 3, None]
            require(np.isfinite(positions).all(), 'Malformed blend has nonfinite declared joint images')
            if common is None:
                common = positions[:, 0].copy()
            require(np.all(positions == common[:, None, :]),
                    'Malformed skin blend has different declared joint images')
            # Match the existing decoder's accumulation order exactly. These
            # influence bases prove the common image; they are not estimated
            # source weights. Also require exact agreement in this arithmetic.
            for slot in range(4):
                basis = np.broadcast_to(np.eye(4)[slot], (len(selected), 4))
                value = np.einsum('nk,nkij,nj->ni', basis, matrices, homogeneous[selected])
                require(np.isfinite(value).all() and np.all(value[:, 3] > 0),
                        'Malformed blend has invalid influence basis positions')
                value = value[:, :3] / value[:, 3, None]
                if accumulator_common is None:
                    accumulator_common = value.copy()
                require(np.array_equal(value, accumulator_common),
                        'Malformed skin blend has different declared influence basis positions')
        recovered[start:start+len(selected)] = accumulator_common
    return recovered


def decode_rest_pose(data, document, *, max_vertices, max_faces, include_legacy=False):
    """Evaluate every referenced triangle in the default scene in glTF Y-up."""
    access = Accessors(data, document, max(16*max_vertices, 3*max_faces, 65536))
    transforms = Transforms(document)
    active = active_nodes(document)
    nodes = document.get('nodes', [])
    vertices_out, faces_out, legacy_out, evidence = [], [], [], []
    vertex_count = face_count = 0
    skins = {}
    for index in active:
        node = nodes[index]
        if 'mesh' not in node:
            continue
        require(not node.get('extensions'), 'Unsupported deformation node extension')
        mesh_index = node['mesh']
        meshes = document.get('meshes', [])
        require(type(mesh_index) is int and 0 <= mesh_index < len(meshes), 'Invalid mesh index')
        mesh = meshes[mesh_index]
        matrix = transforms.global_matrix(index)
        for primitive_index, primitive in enumerate(mesh['primitives']):
            mode = primitive.get('mode', 4)
            if mode not in (4, 5, 6):
                continue
            require(not (set(primitive.get('extensions', {})) - {'KHR_materials_variants'}),
                    'Unsupported deformation primitive extension')
            attributes = primitive['attributes']
            original = access.get(attributes['POSITION'])
            require(original.ndim == 2 and original.shape[1] == 3, 'Invalid position accessor')
            if 'indices' in primitive:
                ids = access.get(primitive['indices'])
                require(ids.ndim == 2 and ids.shape[1] == 1 and ids.dtype.kind == 'u', 'Invalid triangle index accessor')
                ids = ids.reshape(-1)
            else:
                ids = np.arange(len(original), dtype=np.int64)
            if not len(ids):
                continue
            require(ids.min() >= 0 and ids.max() < len(original), 'Triangle index exceeds positions')
            if mode == 4:
                require(len(ids) % 3 == 0, 'Incomplete triangle index triplet')
                triangles = ids.reshape(-1, 3)
            else:
                require(len(ids) >= 3, 'Incomplete triangle strip or fan')
                if mode == 5:
                    triangles = np.column_stack((ids[:-2], ids[1:-1], ids[2:]))
                    triangles[1::2] = triangles[1::2, (1, 0, 2)]
                else:
                    triangles = np.column_stack((np.full(len(ids)-2, ids[0]), ids[1:-1], ids[2:]))
            referenced, inverse = np.unique(triangles, return_inverse=True)
            faces = inverse.reshape(-1, 3).astype(np.int64)
            vertex_count += len(referenced)
            face_count += len(faces)
            require(vertex_count <= max_vertices and face_count <= max_faces, 'Decoded geometry resource limit exceeded')
            vertices = original[referenced].astype(np.float64)
            require(np.isfinite(vertices).all(), 'Nonfinite source positions')
            source_h = np.c_[vertices, np.ones(len(vertices))]
            if include_legacy:
                old = source_h @ matrix.T
                legacy_out.append(old[:, :3] / old[:, 3, None])
            targets = primitive.get('targets', [])
            weights = np.asarray(node.get('weights', mesh.get('weights', [0.]*len(targets))), dtype=np.float64)
            require(weights.shape == (len(targets),) and np.isfinite(weights).all(), 'Invalid default morph weights')
            for weight, target in zip(weights, targets):
                if weight != 0 and 'POSITION' in target:
                    delta = access.get(target['POSITION'])
                    require(delta.shape == original.shape and np.isfinite(delta[referenced]).all(), 'Invalid morph positions')
                    vertices += weight * delta[referenced]
            if 'skin' in node:
                skin_index = node['skin']
                definitions = document.get('skins', [])
                require(type(skin_index) is int and 0 <= skin_index < len(definitions), 'Invalid skin index')
                skin = definitions[skin_index]
                if skin_index not in skins:
                    joints = skin['joints']
                    require(len(joints) > 0 and len(set(joints)) == len(joints), 'Invalid skin joints')
                    if 'inverseBindMatrices' in skin:
                        definition = document['accessors'][skin['inverseBindMatrices']]
                        require(definition['type'] == 'MAT4' and definition['componentType'] == 5126,
                                'Inverse bind matrices must be floating MAT4 values')
                        inverse_bind = access.get(skin['inverseBindMatrices'])
                        require(len(inverse_bind) >= len(joints) and inverse_bind.shape[1:] == (16,),
                                'Incomplete inverse bind matrices')
                        inverse_bind = inverse_bind[:len(joints)].reshape(-1, 4, 4).transpose(0, 2, 1)
                    else:
                        inverse_bind = np.tile(np.eye(4), (len(joints), 1, 1))
                    require(np.isfinite(inverse_bind).all()
                            and np.max(np.abs(inverse_bind[:, 3, :]-[0, 0, 0, 1])) < 1e-7,
                            'Invalid affine inverse bind matrices')
                    skins[skin_index] = np.stack([transforms.global_matrix(joint) @ inverse_bind[j]
                                                 for j, joint in enumerate(joints)])
                joint_matrices = skins[skin_index]
                sets = sorted(int(name.split('_')[1]) for name in attributes if name.startswith('JOINTS_'))
                weight_sets = sorted(int(name.split('_')[1]) for name in attributes if name.startswith('WEIGHTS_'))
                require(sets and sets == weight_sets == list(range(len(sets))), 'Incomplete joint/weight attribute sets')
                homogeneous = np.c_[vertices, np.ones(len(vertices))]
                positioned = np.zeros_like(homogeneous)
                totals = np.zeros(len(vertices))
                negative_weights = np.zeros(len(vertices), dtype=bool)
                sum_tolerance = 1e-5
                for number in sets:
                    joint_definition = document['accessors'][attributes[f'JOINTS_{number}']]
                    weight_definition = document['accessors'][attributes[f'WEIGHTS_{number}']]
                    require(joint_definition['type'] == weight_definition['type'] == 'VEC4'
                            and joint_definition['componentType'] in (5121, 5123)
                            and not joint_definition.get('normalized'), 'Invalid joint accessor encoding')
                    component = weight_definition['componentType']
                    require(component == 5126 or (component in (5121, 5123) and weight_definition.get('normalized')),
                            'Invalid weight accessor encoding')
                    if component != 5126:
                        sum_tolerance += 2. / (255 if component == 5121 else 65535)
                    joint_values = access.get(attributes[f'JOINTS_{number}'])
                    weight_values = access.get(attributes[f'WEIGHTS_{number}'])
                    require(joint_values.shape == weight_values.shape == (len(original), 4)
                            and joint_values.dtype.kind == 'u', 'Invalid skin attributes')
                    for start in range(0, len(referenced), 8192):
                        selected = referenced[start:start+8192]
                        joint = joint_values[selected]
                        weight = weight_values[selected].astype(np.float64)
                        require(np.isfinite(weight).all() and joint.max() < len(joint_matrices),
                                'Invalid joint weights or indices')
                        negative_weights[start:start+len(selected)] |= (weight < 0).any(axis=1)
                        positioned[start:start+len(selected)] += np.einsum('nk,nkij,nj->ni', weight,
                            joint_matrices[joint], homogeneous[start:start+len(selected)])
                        totals[start:start+len(selected)] += weight.sum(axis=1)
                # Preserve the existing arithmetic and quantization bound for
                # valid blends. A malformed blend is usable only if its image
                # is independent of all weights over its declared joint slots.
                malformed = negative_weights | ~np.isfinite(totals) | (totals <= 0) | (np.abs(totals-1.) > sum_tolerance)
                valid = ~malformed
                require(np.all(np.abs(positioned[valid, 3]-totals[valid]) < 1e-6),
                        'Skinning produced non-affine positions')
                transformed = np.empty((len(vertices), 3), dtype=np.float64)
                transformed[valid] = positioned[valid, :3] / positioned[valid, 3, None]
                if malformed.any():
                    transformed[malformed] = unique_declared_joint_positions(access, attributes, sets,
                        referenced, homogeneous, joint_matrices, malformed)
            else:
                positioned = np.c_[vertices, np.ones(len(vertices))] @ matrix.T
                require(np.all(positioned[:, 3] != 0), 'Node produced zero homogeneous coordinates')
                transformed = positioned[:, :3] / positioned[:, 3, None]
                if np.linalg.det(matrix[:3, :3]) < 0:
                    faces = faces[:, (0, 2, 1)]
            require(np.isfinite(transformed).all(), 'Nonfinite evaluated rest positions')
            faces_out.append(faces + vertex_count-len(referenced))
            vertices_out.append(transformed)
            evidence.append(dict(node=index, mesh=mesh_index, primitive=primitive_index,
                skin=node.get('skin'), vertices=len(referenced), faces=len(faces),
                morph_weights=weights.tolist(), primitive_mode=mode,
                maximum_weight_sum_error=float(np.max(np.abs(totals-1.))) if 'skin' in node else None))
            if 'skin' in node and malformed.any():
                evidence[-1]['skin_weight_recovery'] = dict(policy=UNIQUE_DECLARED_IMAGE_POLICY,
                    vertices=int(malformed.sum()), declared_slots_per_vertex=4*len(sets),
                    negative_weight_vertices=int(negative_weights.sum()),
                    zero_total_vertices=int((totals == 0).sum()), exact_joint_image_agreement=True,
                    weights_modified=False, joint_assignments_modified=False, triangles_removed=0)
    require(vertices_out, 'Default scene contains no triangle geometry')
    vertices = np.concatenate(vertices_out)
    require(np.ptp(vertices, axis=0).max() > 0, 'Zero extent rest geometry')
    return RestPoseGeometry(vertices, np.concatenate(faces_out), len(nodes), len(evidence), evidence,
                            np.concatenate(legacy_out) if include_legacy else None)
