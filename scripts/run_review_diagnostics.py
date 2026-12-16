"""Post-hoc descriptive ranks and resource payloads from immutable artifacts."""
import hashlib,json,math,argparse
from pathlib import Path
import numpy as np

import sys
SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE/'src'))
from gait_transfer.review_diagnostics import rank_positions
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--project-root',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True,help='New directory for aggregate diagnostics')
args=parser.parse_args()
ROOT=args.project_root.resolve();OUT=args.output.resolve()
PLAN=SOURCE/'review_analysis/review_diagnostics_plan.json'
plan=json.loads(PLAN.read_text())
assert plan['primary_endpoint_unchanged'] and not plan['new_fits_or_score_computation']
if OUT.exists():raise FileExistsError('Preserve existing output; select a new diagnostics directory')
OUT.mkdir(parents=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Synthetic fixtures check ties and a known fifth-position boundary, not gait performance.
fixture=np.array([[0.,0.,0.,0.,0.,0.],[5.,4.,3.,2.,1.,0.]])
np.testing.assert_array_equal(rank_positions(fixture,np.arange(1,7),np.array([5,1])),[5,6])
scores=np.load(ROOT/'results/test/v1/scores.npz',allow_pickle=False)
selection=json.loads((ROOT/'results/development/v1/selection.json').read_text())
reference=json.loads((ROOT/'results/test/v1/summary.json').read_text())
rows=[]
for backbone in ('pca_then_regularized_lda','pca'):
    for condition in ('nm','bg','cl'):
        for method,w in [('full',None),('equal',.5),('bag_selected',selection[backbone]['upper_weight_bg']),('normal_selected',selection[backbone]['upper_weight_nm_control']),('upper_only',1.),('lower_only',0.)]:
            counts=[];per_view=[]
            for view in (54,90):
                prefix=f'{backbone}_full_{view}'
                gallery=scores[prefix+'_gallery_ids'];people=scores[prefix+'_'+condition+'_probe_ids']
                d=scores[prefix+'_'+condition+'_distances'] if w is None else w*scores[f'{backbone}_upper_{view}_{condition}_distances']+(1-w)*scores[f'{backbone}_lower_{view}_{condition}_distances']
                positions=rank_positions(d,gallery,people)
                assert len(positions)==94 and len(np.unique(people))==47
                for p in np.unique(people):assert np.sum(people==p)==2
                rank1=float(np.mean(positions<=1));rank5=float(np.mean(positions<=5))
                assert rank5>=rank1
                ref=reference['rank1'][backbone][condition][method]['per_view_rank1'][0 if view==54 else 1]
                assert abs(rank1-ref)<1e-14
                counts.append(int(np.sum(positions<=5)))
                per_view.append({'view':view,'rank1':rank1*100,'rank5':rank5*100,'rank5_correct':counts[-1],'probes':94})
            rows.append({'backbone':backbone,'condition':condition,'method':method,'rank5_percent':sum(counts)/188*100,'rank5_correct':sum(counts),'probes':188,'per_view':per_view})
robust=json.loads((ROOT/'results/robustness/v1/summary.json').read_text())
spread={}
for key in ('lda_cl_delta_equal','lda_cl_delta_lower_only','pca_cl_delta_equal','pca_cl_delta_lower_only'):
    values=[r[key] for r in robust['rows']]
    mean=math.fsum(values)/10;sd=math.sqrt(math.fsum((x-mean)**2 for x in values)/9)
    assert abs(sd-float(np.std(values,ddof=1)))<1e-12
    spread[key]={'mean_pp':mean,'sample_sd_pp':sd,'n_overlapping_splits':10}
payload=[]
for view in (54,90):
    for region in ('full','upper','lower'):
        path=ROOT/f'results/development/v1/pca_then_regularized_lda_{region}_{view:03d}.npz'
        model=np.load(path,allow_pickle=False)
        payload.append({'file':str(path.relative_to(ROOT)),'sha256':sha(path),'array_bytes':sum(model[k].nbytes for k in ('mean','components','spectrum'))})
report={'status':'completed_post_hoc_descriptive_diagnostics','plan_sha256':sha(PLAN),'script_sha256':sha(Path(__file__)),'rank5_rows':rows,'split_spread':spread,'memory':{'primary_models_both_views_array_bytes':sum(x['array_bytes'] for x in payload),'one_distance_matrix_bytes':94*47*8,'unit':'binary bytes; divide by 1024 for KiB or 1048576 for MiB','scope':'retained numerical payload, not peak process RAM','models':payload},'verification':{'rank1_replays':72,'independent_rank_checks':72,'synthetic_tie_and_boundary_fixture':True},'sources':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'results/test/v1/scores.npz',ROOT/'results/test/v1/summary.json',ROOT/'results/development/v1/selection.json',ROOT/'results/robustness/v1/summary.json']}}
(OUT/'review_diagnostics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('Primary coat Rank-5:',[(r['method'],round(r['rank5_percent'],2)) for r in rows if r['backbone']=='pca_then_regularized_lda' and r['condition']=='cl'])
print('Split spread:',spread)
print('Model array payload MiB:',report['memory']['primary_models_both_views_array_bytes']/1048576)
