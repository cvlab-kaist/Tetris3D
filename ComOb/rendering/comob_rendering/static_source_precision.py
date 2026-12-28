"""Stage static source geometry using the canonical source loader transform rules."""
from pathlib import Path
import copy
import json
import struct

import numpy as np

from comob_rendering.static_scene import flattened_document


def centered_static_glb(source, output, *, canonicalize_source_world=True):
    raw = Path(source).read_bytes()
    magic, version, size = struct.unpack_from('<4sII', raw)
    assert magic == b'glTF' and version == 2 and size == len(raw)
    json_size, json_kind = struct.unpack_from('<II', raw, 12)
    assert json_kind == 0x4E4F534A
    document = json.loads(raw[20:20 + json_size])
    # An identity parent also admits already-flat static scenes; the existing
    # flattener deliberately skips those as a performance-only optimization.
    graph = copy.deepcopy(document)
    if len(graph.get('scenes', [])) != 1:
        return None
    root_index = len(graph.get('nodes', []))
    graph.setdefault('nodes', []).append({'children': list(graph['scenes'][0].get('nodes', []))})
    graph['scenes'][0]['nodes'] = [root_index]
    flattened = flattened_document(graph, minimum_nodes=0)
    if flattened is None:
        return None
    doc, mapping = flattened
    doc = copy.deepcopy(doc)
    assert len(doc['buffers']) == 1 and 'uri' not in doc['buffers'][0]
    assert all('uri' not in image or image['uri'].startswith('data:') for image in doc.get('images', []))
    offset = 20 + json_size
    binary_size, binary_kind = struct.unpack_from('<II', raw, offset)
    assert binary_kind == 0x004E4942 and offset + 8 + binary_size == len(raw)
    binary = raw[offset + 8:]
    payload = bytearray(binary)
    mesh_ids = sorted({n['mesh'] for n in doc['nodes']})
    centers = {}
    records = []
    for mesh_id in mesh_ids:
        mesh = doc['meshes'][mesh_id]
        assert not mesh.get('extensions')
        accessors = sorted({p['attributes']['POSITION'] for p in mesh['primitives']})
        assert all(not p.get('extensions') and p.get('mode', 4) == 4 for p in mesh['primitives'])
        positions = {}
        for index in accessors:
            accessor = doc['accessors'][index]
            assert accessor['componentType'] == 5126 and accessor['type'] == 'VEC3'
            assert not accessor.get('sparse') and not accessor.get('normalized') and not accessor.get('extensions')
            view = doc['bufferViews'][accessor['bufferView']]
            assert view.get('buffer', 0) == 0 and not view.get('extensions')
            start = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
            stride = view.get('byteStride', 12)
            count = accessor['count']
            assert count > 0 and 12 <= stride <= 252 and stride % 4 == 0 and start + (count-1)*stride + 12 <= view.get('byteOffset', 0) + view['byteLength']
            data = np.ndarray((count, 3), dtype='<f4', buffer=binary, offset=start, strides=(stride, 4)).astype(np.float64)
            assert np.isfinite(data).all()
            positions[index] = data
        center = (np.min([a.min(0) for a in positions.values()], axis=0)
                  + np.max([a.max(0) for a in positions.values()], axis=0)) / 2
        centers[mesh_id] = center
        replacements = {}
        for old_index, data in positions.items():
            centered = (data - center).astype('<f4')
            assert np.isfinite(centered).all()
            payload.extend(b'\0' * (-len(payload) % 4))
            start = len(payload)
            payload.extend(centered.tobytes())
            view_index = len(doc['bufferViews'])
            doc['bufferViews'].append({'buffer': 0, 'byteOffset': start, 'byteLength': centered.nbytes, 'target': 34962})
            accessor = copy.deepcopy(doc['accessors'][old_index])
            accessor.update(bufferView=view_index, byteOffset=0,
                            min=centered.min(0).tolist(), max=centered.max(0).tolist())
            replacements[old_index] = len(doc['accessors'])
            doc['accessors'].append(accessor)
            records.append({'mesh': mesh_id, 'accessor': old_index, 'center': center.tolist(),
                            'maximum_local_roundtrip_error': float(np.max(np.abs(centered.astype(np.float64) + center - data)))})
        for primitive in mesh['primitives']:
            primitive['attributes']['POSITION'] = replacements[primitive['attributes']['POSITION']]
    for node in doc['nodes']:
        matrix = np.asarray(node['matrix'], dtype=np.float64).reshape(4, 4).T
        if canonicalize_source_world:
            # Match the source loader's documented SceneGraph transform evaluation.
            # No cache coordinates or fitted transform participate in this stage.
            defect = np.max(np.abs(matrix[:3, :3] @ matrix[:3, :3].T - np.eye(3)))
            if 1e-13 < defect < 1e-5:
                left, _, right = np.linalg.svd(matrix[:3, :3])
                repaired = np.eye(4)
                repaired[:3, :3] = left @ right
                repaired[:3, 3] = matrix[:3, 3]
                assert np.allclose(repaired, matrix, atol=1e-5)
                matrix = repaired
        matrix[:3, 3] += matrix[:3, :3] @ centers[node['mesh']]
        node['matrix'] = matrix.T.reshape(-1).tolist()
    doc['buffers'][0]['byteLength'] = len(payload)
    payload.extend(b'\0' * (-len(payload) % 4))
    assert payload[:len(binary)] == binary
    document_bytes = json.dumps(doc, separators=(',', ':')).encode()
    document_bytes += b' ' * (-len(document_bytes) % 4)
    length = 12 + 8 + len(document_bytes) + 8 + len(payload)
    Path(output).write_bytes(struct.pack('<4sII', b'glTF', 2, length)
                            + struct.pack('<II', len(document_bytes), 0x4E4F534A) + document_bytes
                            + struct.pack('<II', len(payload), 0x004E4942) + payload)
    return {'source_nodes': len(document['nodes']), 'flat_nodes': len(mapping),
            'canonical_source_world_evaluation': canonicalize_source_world,
            'original_binary_prefix_unchanged': True, 'recentered_accessors': records}


