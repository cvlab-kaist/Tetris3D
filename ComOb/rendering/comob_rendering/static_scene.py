"""Flatten eligible static glTF hierarchies without changing mesh payloads."""
import numpy as np


def _local_matrix(node):
    if 'matrix' in node:
        if any(key in node for key in ('translation', 'rotation', 'scale')):
            raise ValueError('Mixed matrix and TRS')
        values = np.asarray(node['matrix'], dtype=np.float64)
        if values.shape != (16,):
            raise ValueError('Invalid matrix')
        matrix = values.reshape(4, 4).T.copy()
    else:
        position = np.asarray(node.get('translation', [0, 0, 0]), dtype=np.float64)
        scale = np.asarray(node.get('scale', [1, 1, 1]), dtype=np.float64)
        quaternion = np.asarray(node.get('rotation', [0, 0, 0, 1]), dtype=np.float64)
        if (position.shape != (3,) or scale.shape != (3,) or quaternion.shape != (4,)
                or not np.isfinite(quaternion).all()
                or abs(float(quaternion @ quaternion) - 1) > 1e-5):
            raise ValueError('Invalid TRS')
        x, y, z, w = quaternion / np.linalg.norm(quaternion)
        rotation = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
            [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
        ])
        matrix = np.eye(4)
        matrix[:3, :3] = rotation * scale
        matrix[:3, 3] = position
    if (not np.isfinite(matrix).all()
            or np.max(np.abs(matrix[3] - [0, 0, 0, 1])) >= 1e-7):
        raise ValueError('Non-affine or nonfinite transform')
    return matrix


def flattened_document(document, minimum_nodes=4096):
    """Return (document, source-node mapping), or None to use the original.

    Skinning, morphs, animation, node extensions, multiple scenes and sheared
    global transforms retain the original importer. Blender decomposes imported
    node matrices into TRS, so a sheared hierarchy must not be flattened here.
    The threshold selects an optimization only, never dataset eligibility.
    """
    nodes = document.get('nodes', [])
    meshes = document.get('meshes', [])
    scenes = document.get('scenes', [])
    if (len(nodes) < minimum_nodes or len(scenes) != 1
            or document.get('scene', 0) != 0 or document.get('skins')
            or document.get('animations')
            or any(node.get('extensions') or node.get('weights') or 'skin' in node for node in nodes)
            or any(mesh.get('weights') or any(p.get('targets') for p in mesh.get('primitives', []))
                   for mesh in meshes)):
        return None
    flat = []
    mapping = []
    visited = set()
    stack = [(index, np.eye(4)) for index in reversed(scenes[0].get('nodes', []))]
    try:
        while stack:
            index, parent = stack.pop()
            if type(index) is not int or index < 0 or index >= len(nodes) or index in visited:
                raise ValueError('Invalid, cyclic or repeated source node')
            visited.add(index)
            node = nodes[index]
            world = parent @ _local_matrix(node)
            if not np.isfinite(world).all():
                raise ValueError('Nonfinite world transform')
            if 'mesh' in node:
                mesh_index = node['mesh']
                if type(mesh_index) is not int or not 0 <= mesh_index < len(meshes):
                    raise ValueError('Invalid mesh reference')
                basis = world[:3, :3]
                lengths = np.linalg.norm(basis, axis=0)
                if not np.isfinite(lengths).all() or np.any(lengths <= 0):
                    raise ValueError('Degenerate world transform')
                unit = basis / lengths
                if np.max(np.abs(unit.T @ unit - np.eye(3))) > 1e-10:
                    raise ValueError('World shear needs the original hierarchy')
                leaf = dict(node)
                for key in ('children', 'translation', 'rotation', 'scale'):
                    leaf.pop(key, None)
                leaf['matrix'] = world.T.reshape(-1).tolist()
                mapping.append(index)
                flat.append(leaf)
            stack.extend((child, world) for child in reversed(node.get('children', [])))
    except (ValueError, TypeError, KeyError, IndexError):
        return None
    if not flat or len(flat) == len(visited):
        return None
    result = dict(document)
    result['nodes'] = flat
    result['scenes'] = [dict(scenes[0], nodes=list(range(len(flat))))]
    return result, mapping
