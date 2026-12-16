"""Verify aggregate review diagnostics against published numeric references."""
import argparse,json,math
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--report',required=True,type=Path)
args=parser.parse_args()
expected=json.loads((SOURCE/'review_analysis/aggregate_reference.json').read_text())
actual=json.loads(args.report.read_text())
def compare(a,b,path='root'):
    if isinstance(a,dict):
        for key,value in a.items():compare(value,b[key],path+'/'+key)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
    elif isinstance(a,bool) or a is None or isinstance(a,str):assert a==b,path
    else:assert math.isfinite(float(b)) and abs(a-b)<=1e-10,path
compare(expected,actual)
print('Review diagnostics matched: 36 aggregate Rank-5 cells, four split SDs and array payloads.')
