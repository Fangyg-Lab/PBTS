from pathlib import Path
import re,subprocess,time,hashlib
import numpy as np
H=Path(__file__).resolve().parents[1]
INP=H/"inputs"
ENV='source "${GMX_ENV:?Set GMX_ENV to the GROMACS environment script}" && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMPI_MCA_btl=self,vader UCX_TLS=sm && unset OMP_PROC_BIND OMP_PLACES && ulimit -c 0'
def wrap(x):return np.arctan2(np.sin(x),np.cos(x))
def mdp_text(nsteps: int, gen_vel: bool, seed: int, continuation: bool):
    text = (INP / "md.mdp").read_text()
    replacements = {
        "nsteps": str(nsteps),
        "gen_vel": "yes" if gen_vel else "no",
        "gen_seed": str(seed),
        "continuation": "yes" if continuation else "no",
        "nstxout-compressed": "250",
        "nstlog": "2500",
        "nstenergy": "2500",
    }
    for key, value in replacements.items():
        pattern = rf"(?im)^\s*{re.escape(key).replace('_', '[_-]')}\s*=.*$"
        replacement = f"{key} = {value}"
        text, count = re.subn(pattern, replacement, text)
        if count == 0:
            text += f"\n{replacement}\n"
    return text
def read_colvar(path):
    fields=path.read_text().splitlines()[0].replace('#! FIELDS','').split()
    a=np.loadtxt(path,comments='#!',ndmin=2)
    return dict(zip(fields,a.T))
def command(cmd,d,log):
    start=time.monotonic()
    with (d/log).open('w') as f:
        p=subprocess.run(['bash','-c',ENV+' && '+cmd],cwd=d,stdout=f,stderr=subprocess.STDOUT)
    sec=time.monotonic()-start
    if p.returncode:raise RuntimeError(f'Command exit {p.returncode}: {cmd}; {d/log}')
    return sec

def plumed(center,arm,k):
    text=f'''MOLINFO STRUCTURE={INP}/input.AD.pdb
phi: TORSION ATOMS=@phi-2
psi: TORSION ATOMS=@psi-2
omega1: TORSION ATOMS=2,5,7,9
omega2: TORSION ATOMS=9,15,17,19
q: CUSTOM ARG=phi FUNC=atan2(sin(x-({center:.14f})),cos(x-({center:.14f}))) PERIODIC=NO
'''
    if arm=='pbts':
        text+=f'''tilt: COMBINE ARG=q COEFFICIENTS={-k:.14f} PERIODIC=NO
pot: BIASVALUE ARG=tilt
lw: LOWER_WALLS ARG=q AT=-0.13 KAPPA=1200 EXP=2
uw: UPPER_WALLS ARG=q AT=0.13 KAPPA=1200 EXP=2
PRINT ARG=phi,psi,q,pot.bias,lw.bias,uw.bias,omega1,omega2 STRIDE=50 FMT=%.12g FILE=COLVAR
'''
    else:
        text+='''us: RESTRAINT ARG=q AT=0 KAPPA=100
PRINT ARG=phi,psi,q,us.bias,omega1,omega2 STRIDE=50 FMT=%.12g FILE=COLVAR
'''
    return text

def simulate(d,source,center,arm,k,seed,ps,continuation=False):
    d.mkdir(parents=True,exist_ok=False)
    steps=round(ps*500)
    mdp=mdp_text(steps,not continuation,seed,continuation)
    for key,value in [('ld_seed',seed+12345),('nstlist',10),('tinit',0),('init_step',0)]:
        pattern=r'(?im)^\s*'+key.replace('_','[_-]')+r'\s*=.*$'
        mdp,n=re.subn(pattern,f'{key} = {value}',mdp)
        if not n:mdp+=f'\n{key} = {value}\n'
    (d/'md.mdp').write_text(mdp);(d/'plumed.dat').write_text(plumed(center,arm,k))
    restart=f' -t {source.with_suffix(".cpt")}' if continuation else ''
    prep=command(f'gmx_mpi grompp -f md.mdp -c {source}{restart} -p {INP}/topol.top -o md.tpr -pp processed.top -maxwarn 5',d,'grompp.log')
    start=time.monotonic()
    engine=command('gmx_mpi mdrun -deffnm md -plumed plumed.dat -ntomp 1 -pin off',d,'engine.log')
    a=read_colvar(d/'COLVAR');local=a['time']-a['time'][0]
    assert abs(local[-1]-ps)<.001,(local[-1],ps)
    assert len(a['time'])==round(ps/.1)+1
    error=float(np.max(abs(a['q']-wrap(a['phi']-center))))
    if arm=='pbts':
        error_bias=max(float(np.max(abs(a['pot.bias']+k*a['q']))),
                       float(np.max(abs(a['lw.bias']-1200*np.minimum(a['q']+.13,0)**2))),
                       float(np.max(abs(a['uw.bias']-1200*np.maximum(a['q']-.13,0)**2))))
    else:error_bias=float(np.max(abs(a['us.bias']-50*a['q']**2)))
    assert error<1e-8 and error_bias<1e-6,(error,error_bias)
    return dict(preparation_seconds=prep,engine_seconds=engine,ps=ps,steps=steps,
                q_error=error,bias_error=error_bias,continuation=continuation,
                source=str(source),seed=seed,topology_sha256=hashlib.sha256((d/'processed.top').read_bytes()).hexdigest()),a,d/'md.gro'
