"""Relecture PR 73, commit a2122d4f. Python 3 + NumPy.
  python relire_pr73.py                     # 16 fenêtres de S/full incluses
  python relire_pr73.py /chemin/window_means.csv    # cinq ensembles, même tirage sur tous
Source : docs/mesures/sub1bit-2026-12-25/mainsession-2026-12-31/window_means.csv
Aucun appel réseau. Les intervalles ne couvrent que les 16 fenêtres.
"""
import csv
from pathlib import Path
import sys
import io
import numpy as np
# S/full, index croissant 0 à 15. KL(P||X) puis KL(REAL||X) pour CUT et REFIT.
FULL="""2.15355769,6.60288197,2.32617119,8.0717255,2.91325735,0.27328024,0.2245602
2.16866075,5.59293213,2.27873034,6.79783703,2.77378843,0.31750509,0.22828315
2.45070234,7.51860121,2.66597862,9.03812716,3.23589684,0.38384587,0.26121711
2.58377466,8.20590572,3.00632206,9.98446148,3.51475777,0.38544502,0.31556986
2.31980677,6.18920078,2.61107929,7.37897157,2.99906963,0.352493,0.2214635
3.03231992,8.74010953,3.01345299,10.16391998,3.68816746,0.42025341,0.24936258
2.97904223,8.74069919,3.23066753,10.0980382,3.9308752,0.33252976,0.26451913
2.19887531,5.97969116,2.43415775,7.52330258,2.86921903,0.35818819,0.24012746
2.99145871,8.7199855,2.98053333,10.67833857,3.88674968,0.4386176,0.29283608
2.84196668,7.84505309,2.92453629,9.02068414,3.6878565,0.35058021,0.25138526
2.72737409,7.16494395,3.12035652,8.35562484,3.44822715,0.52204568,0.33343958
2.57867346,6.3868805,2.71489356,7.63364695,3.32265566,0.35652342,0.25275236
2.7182243,7.34231374,3.09912922,8.99158461,3.43993422,0.50389532,0.30155022
2.28167987,6.90766644,2.57545315,8.33647166,3.12981483,0.41601771,0.30760405
2.41635978,6.80354733,2.66918838,8.00764456,3.05529882,0.40752665,0.26330348
2.44850496,7.24189258,2.75827041,8.99632408,3.19503598,0.38082987,0.24618401"""
NETS = ['REAL','FS','CUT','RECON','REFIT']
SETS = ['full','attn','mlp','early','late']
ref=np.loadtxt(io.StringIO(FULL),delimiter=',')
def load(path):
    data={}
    with Path(path).open(encoding='utf-8-sig',newline='') as h:
        for row in csv.DictReader(h):
            if row['experiment']!='S' or row['network'] not in NETS: continue
            key=row['set'],int(row['window']),row['network']
            if key in data: raise ValueError(f'Doublon {key}')
            data[key]=row
    def read(g,i):
        return [float(data[g,i,k]['kl_to_original_nat']) for k in NETS]+[
            float(data[g,i,k]['kl_real_to_network_nat']) for k in ['CUT','REFIT']]
    out={g:np.array([read(g,i) for i in range(16)]) for g in SETS}
    np.testing.assert_allclose(out['full'],ref,atol=1.e-8,rtol=0.)
    return out

def measures(matrix):
    real,fs,cut,recon,refit,dc,db=np.moveaxis(matrix,-1,0)
    main=fs-real
    inter=(cut-real)-(fs-recon)
    np.testing.assert_allclose(inter,(recon-real)-(fs-cut),atol=1.e-10)
    bc,bb=cut-real-dc,refit-real-db
    np.testing.assert_allclose(refit-cut,db-dc+bb-bc,atol=1.e-10)
    return dict(real=real,fs=fs,cut=cut,recon=recon,refit=refit,fs_real_ratio=fs/real,
                avantage_total=main,struct_seule=fs-cut,struct_apres_recon=recon-real,
                recon_seule=fs-recon,recon_apres_struct=cut-real,interaction=inter,
                fraction_struct_1=(fs-cut)/main,fraction_struct_2=(recon-real)/main,
                fraction_struct_moyenne=(fs-cut+recon-real)/(2*main),
                distance_cut=dc,distance_refit=db,orientation_cut=bc,orientation_refit=bb,
                delta_distance=db-dc,delta_orientation=bb-bc,delta_perte=refit-cut)

def main(data):
    draws=np.random.default_rng(20261231).integers(0,16,size=(20000,16))
    def report(key,v,b,n):
        lo,hi=np.quantile(b,[.025,.975])
        print(f'{key:<30} {v:+.6f} [{lo:+.6f}, {hi:+.6f}] {n:2d}/16 > 0')
    for g,m in data.items():
        assert m.shape==(16,7) and np.isfinite(m).all()
        point=measures(m.mean(0))
        z=measures(m[draws].mean(1))
        rows=measures(m)
        print('\n',g)
        for k,v in point.items(): report(k,v,z[k],int((rows[k]>0).sum()))
        if g=='full':
            np.testing.assert_allclose([point[k] for k in ('real','fs','cut','recon','refit')],
                     [2.555686345,7.24889405125,2.775557539375,8.692293931875,3.318162784375],atol=1.e-8,rtol=0)
            assert np.all(rows['interaction']>0)
            assert np.all(rows['delta_distance']<0) and np.all(rows['delta_perte']>0)
    if len(data)==5:
        for a,b in [('attn','mlp'),('early','late')]:
            print('\nfull -',a,'-',b)
            for i,k in enumerate(NETS):
                r=data['full'][:,i]-data[a][:,i]-data[b][:,i]
                report(k,r.mean(),r[draws].mean(1),int((r>0).sum()))
if __name__=='__main__':
    main(load(sys.argv[1]) if len(sys.argv)>1 else {'full':ref})
