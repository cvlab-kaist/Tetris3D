"""Small per-proposal source working sets from the complete catalog."""
from functools import lru_cache
from .interaction_catalog import Catalog


@lru_cache(maxsize=1)
def context(path):
    from .generate import CachedMaterializer
    return Catalog(path,readonly=True), CachedMaterializer(maximum_entries=8,physics=True)


def load(task):
    from .generate import inventory_rows
    catalog,materializer=context(task['catalog_path'])
    primary=catalog.record(task['anchor_source_key'])
    category=task['interaction']
    kind={'stacking':'provider','containing':'container','leaning':'reference','touching':'general','piled':'reference'}[category]
    seed=[task['seed'],task['anchor_source_key'],category,task.get('candidate_round',0)]
    def companions(role,selection_seed,count):
        keys=catalog.candidates(role,selection_seed,count,max_faces=task.get('companion_face_budget',1_000_000))
        # Complexity only bounds reusable partners. Every planned primary,
        # including the largest sources, retains its own two-scene quota.
        if len(keys)<min(count,8):keys=catalog.candidates(role,selection_seed,count)
        return keys
    keys=companions(kind,seed,task.get('candidate_count',64))
    if ((category=='stacking' and primary['stack_provider']['eligible']) or
            (category=='containing' and primary['can_contain']['eligible'])):
        keys+=companions('general',[*seed,'anchor-can-provide'],32)
    records=[primary];seen={primary['general_object']['surface_equivalence_id']}
    for key in keys:
        raw=catalog.record(key);surface=raw['general_object']['surface_equivalence_id']
        if surface not in seen:records.append(raw);seen.add(surface)
    return inventory_rows(records),None,materializer
