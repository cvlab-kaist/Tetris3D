"""Preserve measured relation direction; never infer contact from an AABB."""
FIELDS = ('observed_contact','support_source_to_target','support_target_to_source',
    'full_contains_source_to_target','full_contains_target_to_source',
    'rim_held_source_to_target','rim_held_target_to_source',
    'lean_source_to_target','lean_target_to_source')

def evidence(record):
    value=record['evidence'];ids={o['object_id'] for o in record['objects']};seen=set()
    if value['classification']!=record['interaction']:raise ValueError('Evidence classification differs from scene')
    for edge in value['relations']['pairs']:
        a,b=edge['source'],edge['target'];key=tuple(sorted((a,b)))
        if a==b or a not in ids or b not in ids or key in seen:raise ValueError('Invalid or duplicate evidence edge')
        seen.add(key)
        if any(type(edge.get(k)) is not bool for k in FIELDS):raise ValueError('Relation evidence must contain nine booleans')
    return value

def relations(record):
    value=evidence(record);kind=record['interaction'];result=[]
    for edge in value['relations']['pairs']:
        a,b=edge['source'],edge['target']
        for source,target,direction in [(a,b,'source_to_target'),(b,a,'target_to_source')]:
            if kind in ('stacking','piled') and edge['support_'+direction]:result.append((source,target,'onto'))
            elif kind=='containing' and (edge['full_contains_'+direction] or edge['rim_held_'+direction]):result.append((source,target,'contain'))
        if kind=='touching' and edge['observed_contact']:result.append((a,b,'contact'))
        if kind=='leaning' and (edge['lean_source_to_target'] or edge['lean_target_to_source']):
            result.append((a,b,'lean'))
    return result

def plan(record, object_ids):
    ids=list(object_ids);valid=set(ids);edges=[e for e in relations(record) if set(e[:2])<=valid]
    directed=[e for e in edges if e[2] in ('onto','contain')]
    order=[]
    while len(order)<len(ids):
        available=[x for x in ids if x not in order and all(a in order for a,b,_ in directed if b==x)]
        if not available:raise ValueError('Support/contain evidence contains a cycle; review generation order')
        order.append(available[0])
    rows=[]
    for node in evidence(record)['relations']['nodes']:
        if node['object_id'] in valid and node.get('ground') is True:
            rows.append(dict(source='floor',target=node['object_id'],type='onto'))
    for a,b,kind in edges:
        if order.index(a)>order.index(b):
            if kind in ('onto','contain'):raise ValueError('Directional relation would be reversed')
            a,b=b,a
        row=dict(source=a,target=b,type=kind)
        if row not in rows:rows.append(row)
    return dict(generation_order=order,relations=rows)
