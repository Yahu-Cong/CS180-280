"""Frozen edge/vertex evaluation on the supplied FLUX held-out generator."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from PIL import Image

from .dataset import digest, write_json
from .evaluate import auc
from .protocol_evaluate import export_score_csv, _bootstrap_sample
from .vertex_faces import JunctionSettings, read_rows, propose as vertex_propose, score_image
from .candidates import propose as edge_propose, configuration, score_candidates
from .geometry import Settings


def evaluate_flux(rows, iterations=1000, seed=180):
    """One generator vs all supplied real records; missing scores stay missing."""
    grouped=defaultdict(lambda:defaultdict(list)); seen=set()
    for row in rows:
        source=row['source']; key=(row['caption_group'],source,row['instance'])
        if source not in ('real','flux') or key in seen:
            raise ValueError('invalid_or_duplicate_flux_record')
        if row['split']!='test' or row['label']!=int(source=='flux'):
            raise ValueError('invalid_flux_split_or_label')
        seen.add(key); grouped[row['caption_group']]
        if row['score'] is not None:
            if not np.isfinite(row['score']):raise ValueError('nonfinite_score')
            grouped[row['caption_group']][source].append(row['score'])
    groups=sorted(grouped)
    values={s:[v for g in grouped.values() for v in g[s]] for s in ('real','flux')}
    point=auc(values['real'],values['flux']); samples=[]
    rng=np.random.default_rng(seed)
    for _ in range(iterations):
        counts=np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups))
        real,generated=_bootstrap_sample(grouped,groups,'flux',counts)
        value=auc(real,generated)
        if value is not None:samples.append(value)
    return {'auroc':point,'ci95':np.quantile(samples,[.025,.975]).tolist() if samples else None,
            'sources':{s:{'total':sum(r['source']==s for r in rows),'scored':len(values[s])} for s in values},
            'caption_groups':len(groups),'bootstrap_iterations':iterations,'bootstrap_seed':seed,
            'bootstrap_unit':'caption group','valid_bootstrap_resamples':len(samples),
            'score_direction':'higher predicts generated; unchanged from original method',
            'positive_class':'flux','pooled_definition':'not pooled; one held-out generator'}


def prepare(root, edge, vertex, method):
    target=(edge if method=='edge' else vertex)/'flux';target.mkdir(exist_ok=True)
    original=read_rows(edge/'test/manifest.jsonl')
    real={(r['caption_group'],r['instance']):r for r in original if r['source']=='real'}
    files=sorted((root/'flux/test').glob('*/*.jpg')); records=[]; proposals=[]
    selection=json.loads((vertex/'selection.json').read_text())
    junction=JunctionSettings(**selection['selected_junction'])
    for path in files:
        key=(path.parent.name,int(path.stem.split('_')[-1])); source=real[key]
        rel=path.relative_to(root).as_posix()
        row={k:source[k] for k in ['split','caption_group','caption_id','instance']}
        row.update(source='flux',label=1,path=rel,image_sha256=digest(path),
                   id=hashlib.sha256(f'indoor_flux_v1|{rel}'.encode()).hexdigest()[:16])
        with Image.open(path) as image:
            assert image.size==(256,256)
            candidates=edge_propose(image) if method=='edge' else vertex_propose(image,junction)
        records.append(row);proposals.append({'id':row['id'],'candidates':candidates})
    assert len(files)==220 and len({r['id'] for r in records})==220
    available={(r['caption_group'],r['instance']) for r in records}
    assert set(real)-available=={('c1409',0)}
    if (target/'scores.jsonl').exists():
        assert records==read_rows(target/'manifest.jsonl')
        assert proposals==read_rows(target/'candidates.jsonl')
        return
    for name,rows in [('manifest',records),('candidates',proposals)]:
        (target/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    import cv2
    write_json(target/'protocol.json',{
        'registered_at_utc':datetime.now(timezone.utc).isoformat(),
        'method':method,'generated_images':220,'caption_groups':217,
        'missing_generation':['c1409_0'],'primary_comparison':'all 221 original test real images',
        'secondary_comparison':'220 real records whose caption instance has a supplied FLUX image',
        'original_five_generator_pooled_unchanged':True,'tuned_on_flux':False,
        'candidates':configuration() if method=='edge' else asdict(junction),
        'geometry':asdict(Settings()),'radius':None if method=='edge' else selection['selected_radius'],
        'manifest_sha256':digest(target/'manifest.jsonl'),'candidates_sha256':digest(target/'candidates.jsonl'),
        'opencv':cv2.__version__,'numpy':np.__version__,'python':platform.python_version(),
        'candidate_input':'RGB only; frozen before FLUX depth/score calculation',
        'original_real_scores_sha256':digest(edge/'test/scores.jsonl' if method=='edge' else vertex/'test/radius_32/scores.jsonl')})
    print(method,'frozen candidates:',len(records),'images;',sum(bool(r['candidates']) for r in proposals),'with candidates',flush=True)


def infer(root, edge, vertex, models):
    from .full_experiment import Predictor
    for parent in (edge,vertex):
        protocol=json.loads((parent/'flux/protocol.json').read_text())
        assert digest(parent/'flux/candidates.jsonl')==protocol['candidates_sha256']
    predictor=Predictor((models/'depth-anything-v2-metric-indoor-small').resolve(),
                        (models/'geocalib-pinhole.tar').resolve(),'cuda',4)
    original=json.loads((edge/'test/settings.json').read_text())['inference']
    for k in ['depth_weights_sha256','calibration_sha256','model_config','seed_per_image','dtype']:
        assert predictor.provenance[k]==original[k],k
    cache=edge/'flux/depth';cache.mkdir(exist_ok=True)
    for i,row in enumerate(read_rows(edge/'flux/manifest.jsonl'),1):
        path=root/row['path'];assert digest(path)==row['image_sha256']
        with Image.open(path) as image:predictor.predict(image.convert('RGB'),cache/f"{row['id']}.npz",row['image_sha256'])
        if i%10==0:print(f'FLUX depth/K {i}/220',flush=True)
    write_json(edge/'flux/inference.json',{'inference':predictor.provenance,'fingerprint':predictor.fingerprint,
               'completed_at_utc':datetime.now(timezone.utc).isoformat(),'images':220,
               'shared_cache_for_both_methods':True})


def score(edge,vertex,method):
    target=(edge if method=='edge' else vertex)/'flux'
    protocol=json.loads((target/'protocol.json').read_text())
    assert digest(target/'manifest.jsonl')==protocol['manifest_sha256']
    assert digest(target/'candidates.jsonl')==protocol['candidates_sha256']
    rows=read_rows(target/'manifest.jsonl');proposals={r['id']:r['candidates'] for r in read_rows(target/'candidates.jsonl')}
    inference=json.loads((edge/'flux/inference.json').read_text())
    result=[]
    for i,row in enumerate(rows,1):
        with np.load(edge/'flux/depth'/f"{row['id']}.npz") as cache:
            assert str(cache['image_sha256'])==row['image_sha256']
            assert str(cache['fingerprint'])==inference['fingerprint']
            depth,K=cache['depth'],cache['K']
            scored=score_candidates(depth,K,proposals[row['id']]) if method=='edge' else score_image(depth,K,proposals[row['id']],protocol['radius'])
        result.append({**row,**scored})
        if i%25==0:print(method,'score',i,'/220',flush=True)
    (target/'scores.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in result))
    original_path=edge/'test/scores.jsonl' if method=='edge' else vertex/'test/radius_32/scores.jsonl'
    assert digest(original_path)==protocol['original_real_scores_sha256']
    real=[r for r in read_rows(original_path) if r['source']=='real']
    keys={(r['caption_group'],r['instance']) for r in result}
    combined=real+result
    matched=[r for r in real if (r['caption_group'],r['instance']) in keys]+result
    metrics={'all_test_real':evaluate_flux(combined),'available_pairs':evaluate_flux(matched)}
    write_json(target/'metrics.json',metrics)
    export_score_csv(result,target/'flux_scores.csv')
    export_score_csv(combined,target/'test_scores.csv')
    export_score_csv(matched,target/'matched_test_scores.csv')
    reason_key='edges' if method=='edge' else 'vertices'
    write_json(target/'coverage.json',{'images':220,'scored':sum(r['score'] is not None for r in result),
        'image_statuses':dict(Counter(r['status'] for r in result)),
        'candidate_rejections':dict(Counter(v['reason'] for r in result for v in r[reason_key] if v['status']!='ok'))})
    write_json(target/'validation.json',{'all_checks_passed':True,'images':220,
        'score_sha256':digest(target/'scores.jsonl'),'candidates_sha256':digest(target/'candidates.jsonl'),
        'original_real_scores_sha256':digest(original_path),'shared_inference_fingerprint':inference['fingerprint'],
        'code_sha256':{name:digest(Path(__file__).parent/name) for name in
                       ['flux_experiment.py','candidates.py','vertex_faces.py','geometry.py']}})
    print(json.dumps(metrics,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','infer','score'],required=True)
    p.add_argument('--method',choices=['edge','vertex'],default='edge')
    p.add_argument('--root',type=Path,default=Path('../dataset'))
    p.add_argument('--edge',type=Path,default=Path('results/intersection_reproj'))
    p.add_argument('--vertex',type=Path,default=Path('results/vertex_reproj'))
    p.add_argument('--models',type=Path,default=Path('../models'))
    args=p.parse_args()
    if args.stage=='prepare':prepare(args.root,args.edge,args.vertex,args.method)
    elif args.stage=='infer':infer(args.root,args.edge,args.vertex,args.models)
    else:score(args.edge,args.vertex,args.method)


if __name__=='__main__':main()
