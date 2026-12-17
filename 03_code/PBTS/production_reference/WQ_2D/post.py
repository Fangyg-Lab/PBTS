from pathlib import Path
import os,json,hashlib,shutil,csv
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
sources=json.loads((D/'SOURCES.json').read_text());roots=np.full((3,250,20,20,2),np.nan);audits=[];incomplete=[]
for row in sources:
    r=row['rep']-1;w=row['window'];i,j=divmod(w,20)
    dest=D/'raw'/f'rep{r+1:02d}'/f'window{w:03d}'
    p=dest if (dest/'RESULT.json').exists() and (dest/'TRAJECTORY.npz').exists() else Path(row['directory'])
    try:
        m=json.loads((p/'RESULT.json').read_text());z=np.load(p/'TRAJECTORY.npz');f=z['frames'];ks=z['k_used']
        initial=json.loads((D/'initial_records'/f'rep{r+1:02d}_w{w:03d}.json').read_text())
        assert m['method']=='bounded_mbar' and m['status']=='COMPLETE_FIXED_BUDGET' and m['ps_per_window']==500 and len(m['history'])==250
        assert m['seed']==initial['seed'] and np.array_equal(f[0,0],initial['initial']) and np.array_equal(z['center'],initial['center'])
        assert f.shape==(250,21,4) and ks.shape==(250,2) and np.isfinite(f).all() and np.isfinite(ks).all()
        assert np.max(abs(f[1:,0]-f[:-1,-1]))<1e-12 and np.array_equal(ks[0],np.zeros(2))
        for t,h in enumerate(m['history']):
            assert h['round']==t+1 and np.array_equal(ks[t],h['k_used'])
            if t<249:assert np.array_equal(ks[t+1],h['next_k'])
            assert np.max(abs(np.array(h['next_k'])-ks[t]))<=12/(.00831446261815324*300)+1e-8
            if h['root'] is not None:
                root=np.asarray(h['root']);d=h['fit']
                assert root.shape==(2,) and np.isfinite(root).all() and d['root_residual']<1e-7 and d['svmin']>1e-10 and max(abs(root))<999.99
                roots[r,t,i,j]=root
        for n,h in row.get('sha256',{}).items():assert sha(p/n)==h
        dest.mkdir(parents=True,exist_ok=True)
        if p.resolve()!=dest.resolve():
            for n in ['RESULT.json','TRAJECTORY.npz']:shutil.copy2(p/n,dest/n)
        hashes={n:sha(dest/n) for n in ['RESULT.json','TRAJECTORY.npz']};dump(dest/'SHA256.json',hashes)
        audits.append(dict(rep=r+1,window=w,reused=row['reused'],endpoint_valid=bool(np.isfinite(roots[r,-1,i,j]).all()),sha256=hashes))
    except Exception as e:incomplete.append(dict(rep=r+1,window=w,error=repr(e)))
dump(D/'reports/AUDIT.json',dict(verified=len(audits),incomplete=incomplete,rows=audits))
if incomplete:raise RuntimeError(f'{len(incomplete)} incomplete/invalid records; no full FES reconstruction')
axis=np.linspace(-3,3,201);o=np.load(D/'inputs/OPERATORS.npz');valid=np.isfinite(roots).all(axis=(2,3,4));fes=np.full((3,250,201,201),np.nan)
for r in range(3):
    ts=np.flatnonzero(valid[r]);print('reconstruct',r+1,len(ts),flush=True)
    if len(ts):
        coarse=(roots[r,ts].reshape(len(ts),-1)@o['T2'].T).reshape(-1,20,20)
        fes[r,ts]=(o['J2']@coarse)@o['J2'].T
x,y=np.meshgrid(axis,axis,indexing='ij')
ref=1.34549*x**4+1.90211*x**3*y+3.92705*x*x*y*y-6.44246*x*x-1.90211*x*y**3+5.58721*x*y+1.33481*x+1.34549*y**4-5.55754*y*y+.904586*y+19
ref-=ref.min();mask=ref<10
# Test reconstruction with exact center gradients.
cx,cy=np.meshgrid(np.linspace(-3,3,20),np.linspace(-3,3,20),indexing='ij')
gx=4*1.34549*cx**3+3*1.90211*cx**2*cy+2*3.92705*cx*cy**2-2*6.44246*cx-1.90211*cy**3+5.58721*cy+1.33481
gy=1.90211*cx**3+2*3.92705*cx**2*cy-3*1.90211*cx*cy**2+5.58721*cx+4*1.34549*cy**3-2*5.55754*cy+.904586
exactgrad=np.stack([gx,gy],axis=-1)
exact_rebuild=o['J2']@(o['T2']@exactgrad.ravel()).reshape(20,20)@o['J2'].T
dump(D/'reports/REFERENCE_OPERATOR_CHECK.json',dict(exact_center_gradient_full_grid_RMSE=float(np.std(exact_rebuild-ref)),exact_center_gradient_region_RMSE=float(np.std((exact_rebuild-ref)[mask])),note='Reconstruction error for exact center gradients on the fixed grid. This diagnostic does not bound the total error.'))
rmse=np.std((fes-ref).reshape(3,250,-1),axis=-1);low=np.std((fes-ref)[:,:,mask],axis=-1)
np.savez_compressed(D/'data/ANALYSIS.npz',axis=axis,roots=roots,fes_kbt=fes,reference_kbt=ref,valid=valid,rmse_kbt=rmse,region_rmse_kbt=low,ps_per_window=np.arange(1,251)*2,total_md_ns=np.arange(1,251)*.8)
clean=lambda a:[float(v) if np.isfinite(v) else None for v in a]
result=dict(status='COMPLETE_FIXED_BUDGET',convergence_assessed=False,controller='bounded_mbar',eta=.5,segment_ps=2,ps_per_window=500,total_md_ns=600,new_md_ns=425,reused=350,new=850,endpoint_valid_roots=np.isfinite(roots[:,-1]).all(axis=-1).sum(axis=(1,2)).tolist(),valid_endpoint=valid[:,-1].tolist(),endpoint_rmse_kbt=clean(rmse[:,-1]),region='exact reference <10 kBT; offset fitted separately within region',region_endpoint_rmse_kbt=clean(low[:,-1]),missing_prefixes=(~valid).sum(axis=1).tolist(),reference_used_in_controller=False)
dump(D/'reports/RESULTS.json',result)
with (D/'data/RMSE_time.csv').open('w',newline='') as h:
    wr=csv.writer(h);wr.writerow(['replicate','ps_per_window','total_md_ns','valid_windows','RMSE_kBT','RMSE_reference_below10_kBT'])
    for r in range(3):
        for t in range(250):wr.writerow([r+1,(t+1)*2,(t+1)*.8,int(np.isfinite(roots[r,t]).all(axis=-1).sum()),*['' if not np.isfinite(v) else v for v in (rmse[r,t],low[r,t])]])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(D/'figures'/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
fig,axs=plt.subplots(3,3,figsize=(13,12),layout='constrained')
for r in range(3):
    good=valid[r,-1];aligned=fes[r,-1]-np.mean(fes[r,-1]-ref) if good else fes[r,-1]
    for c,z,title in [(0,ref,'Exact potential / FES'),(1,aligned,'PBTS'),(2,aligned-ref,'PBTS minus exact')]:
        ax=axs[r,c]
        if c and not good:ax.text(.5,.5,'Missing root(s): FES omitted',ha='center',transform=ax.transAxes)
        else:
            view=np.ma.masked_where(ref>30,z)
            im=ax.contourf(axis,axis,view.T,levels=np.linspace(-2,2,41) if c==2 else np.linspace(0,30,61),cmap='RdBu_r' if c==2 else 'YlGnBu_r',extend='both')
            fig.colorbar(im,ax=ax,label='kBT')
        ax.set(xlabel='x',ylabel='y',title=f'Replicate {r+1}: {title}',xlim=(-3,3),ylim=(-3,3));ax.set_aspect('equal')
fig.suptitle('WQ model | Uniform bounded MBAR update | eta=0.5 | 500 ps/window\nDisplay: exact F < 30 kBT; one full-grid additive offset per reconstructed surface')
save(fig,'WQ_2D_FES_reference_difference')
fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
for ax,arr,title in zip(axs,[rmse,low],['Full CV grid','Exact reference F < 10 kBT']):
    for r in range(3):ax.plot(np.arange(1,251)*.8,arr[r],label=f'Replicate {r+1}')
    ax.set(xlabel='Cumulative MD per replicate / ns',ylabel='Shape RMSE / kBT',title=title,xlim=(0,200));ax.legend();ax.grid(alpha=.2)
    ax.secondary_xaxis('top',functions=(lambda x:x*2.5,lambda x:x/2.5)).set_xlabel('MD per window / ps')
fig.suptitle('Uniform MBAR-guided PBTS | gaps retained when any root is missing')
save(fig,'WQ_2D_RMSE_time')
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
for r in range(3):ax.plot(np.arange(1,251)*2,np.isfinite(roots[r]).all(axis=-1).sum(axis=(1,2)),label=f'Replicate {r+1}')
ax.set(xlabel='MD per window / ps',ylabel='Windows with valid roots',ylim=(0,405));ax.legend();ax.grid(alpha=.2);save(fig,'WQ_2D_valid_roots')
print(json.dumps(result),flush=True)
