"""Estimate one window from q, counts, tilts in a portable NPZ file.

q: concatenated local displacements (N,D); counts: retained samples per segment;
tilts: actual applied tilts (S,D); beta: optional inverse thermal energy scalar.
Example: python examples/estimate_from_segments.py observations.npz root.json
"""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from pbts import estimate_root

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--observable',choices=['population','mean'],default='population')
    args=parser.parse_args()
    with np.load(args.input,allow_pickle=False) as z:
        counts=z['counts'].astype(int)
        if counts.sum()!=len(z['q']):raise ValueError('counts do not match q')
        segments=np.split(z['q'],np.cumsum(counts)[:-1])
        root,diag=estimate_root(z['tilts'],segments,beta=float(z['beta']) if 'beta' in z else 1.,observable=args.observable)
    args.output.write_text(json.dumps({'root':None if root is None else root.tolist(),'diagnostics':diag},indent=2))
    print(args.output)

if __name__=='__main__':main()
