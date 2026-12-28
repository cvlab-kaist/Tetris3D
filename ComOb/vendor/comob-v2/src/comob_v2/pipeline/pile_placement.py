"""Release a random payload over two genuinely contacting, stable foundations."""
import numpy as np


def orient(objects, ordinal, attempt, seed):
    from . import composition as e
    for obj in objects[:2]:
        obj.quaternion = obj.stable_quaternion
    objects[2].quaternion = e._uniform_quaternion(seed, ordinal, attempt, 2, 'pile-orientation')


def place(objects, ordinal, attempt, seed, config):
    import mujoco
    from . import composition as e, region_placement as previous
    rng = np.random.default_rng(e._hash_u64(seed, ordinal, attempt, 'connected-pile'))
    for obj in objects:
        e._ground(obj)
    axis = int(rng.integers(2))
    first, second, upper = objects
    low0, high0 = e._rotated_bounds(first)
    low1, high1 = e._rotated_bounds(second)
    second.position[axis] = first.position[axis] + high0[axis] - low1[axis] + .001
    # AABB adjacency alone leaves curved/sparse meshes far apart. Refine
    # actual native geometry before release, just as for touching proposals.
    model = e._build_spec(objects[:2], config).compile()
    data = mujoco.MjData(model)
    ids, addresses, _ = e._body_maps(model, objects[:2])
    refinement = e._close_pair(model, data, ids, addresses, broadphase=True)
    for obj, address in zip(objects[:2], addresses):
        obj.position[:] = data.qpos[address:address+3]
    centers = np.array([obj.position[:2] + .5*(e._rotated_bounds(obj)[0][:2]+e._rotated_bounds(obj)[1][:2])
                        for obj in objects[:2]])
    center = centers.mean(0)
    for obj in objects[:2]:
        obj.position[:2] -= center
    low, high = e._rotated_bounds(upper)
    jitter = rng.uniform(-.025, .025, 2)
    upper.position[:2] = jitter - .5*(low[:2]+high[:2])
    top = max(obj.position[2]+e._rotated_bounds(obj)[1][2] for obj in objects[:2])
    distance = previous.gap('piled', upper.scale, rng)
    upper.position[2] = top - low[2] + distance
    return {'attempt': attempt, 'proposal_ordinal': ordinal, 'ground_layer_count': 2,
            'upper_layer_count': 1, 'drop_gaps_m': [distance],
            'drop_release_bottom_z_m': [float(top+distance)],
            'pile_policy': 'stable-ground-contact-chain-v1',
            'base_contact_refinement_m': refinement, 'contact_axis': 'xy'[axis],
            'upper_xy_jitter_m': jitter.tolist(),
            'sampled_quaternions_wxyz': [list(obj.quaternion) for obj in objects]}
