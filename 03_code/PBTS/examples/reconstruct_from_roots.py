"""Example CLI: python examples/reconstruct_from_roots.py roots.npz result.npz.

Input keys: centers (M,), roots (M,), grid (G,). Optional scalar keys: beta, period.
No reference free energy is required to reconstruct a free-energy curve.
"""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from pbts import reconstruct_1d

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    with np.load(args.input,allow_pickle=False) as data:
        period=float(data['period']) if 'period' in data else None
        beta=float(data['beta']) if 'beta' in data else 1.
        fes,correction=reconstruct_1d(data['centers'],data['roots'],data['grid'],period=period,beta=beta)
        np.savez_compressed(args.output,grid=data['grid'],fes_kbt=fes,closure_correction=correction)
    print(args.output)

if __name__=='__main__':main()
