"""nine independent subject-specific train/test session experiments."""
from pathlib import Path
import json, argparse
import numpy as np
import pandas as pd
import mne
from mne.decoding import CSP
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import nb05_bci_utils as bu
import nb07_bci_control as bc
ROOT=Path(__file__).resolve().parent

def run(subjects=tuple(f'A{i:02d}' for i in range(1,10)), data_dir=ROOT, out=ROOT/'13_multi_subject_results'):
    mne.set_log_level('ERROR'); out=Path(out); out.mkdir(exist_ok=True,parents=True); rows=[]; trials=[]
    cfg=json.loads((ROOT/'08_controller_config.json').read_text()); sf=cfg['sfreq']
    def make(): return bc.Controller(thr=cfg['steer_threshold'],thr_active=cfg['active_threshold'],start_hits=cfg['start_hits'],stop_after=cfg['stop_after'])
    for subject in subjects:
        def load(s):
            from nd_eval import data_file  # project folder or bciciv_2a_gdf/ + true_labels/
            X,y,a,r=bu.load_eval_with_rest(str(data_file(subject,s,'gdf',data_dir)),str(data_file(subject,s,'mat',data_dir)),cue_codes=('769','770','771','772') if s=='T' else ('783',))
            k=~a & np.isfinite(X).all(axis=(1,2)) & np.isfinite(r).all(axis=(1,2))
            return X[k],y[k],r[k]
        Xt,yt,rt=load('T'); Xe,ye,re=load('E')
        model=make_pipeline(CSP(n_components=6,reg=None,log=True,norm_trace=False),LDA()).fit(bu.crop(Xt,sf,(.5,2.5)),yt)
        det=bc.train_detector(Xt,rt,sf)
        df,tr=bc.replay(model,Xe,re,ye,sf,make,detector=det)
        stop,lat=bc.stop_test(model,re,sf,make,detector=det)
        n=int(df.steer_commands.sum()); correct=float((df.steer_correct.fillna(0)*df.steer_commands).sum())
        row=dict(subject=subject,train_trials=len(Xt),test_trials=len(Xe),classification_accuracy=float(model.score(bu.crop(Xe,sf,(.5,2.5)),ye)),postcue_movement=float(df.moved.mean()),postcue_steering_accuracy=correct/n if n else np.nan,false_start_rate=float(df.false_start_in_rest.mean()),rest_stop_success=stop,median_first_postcue_movement_s=float(df.start_latency_s.median()),legacy_stop_latency_s=lat,directional_commands=n,correct_commands=round(correct))
        rows.append(row); trials.append(df.assign(subject=subject)); print(row,flush=True)
        pd.DataFrame(rows).to_csv(out/'participant_metrics.csv',index=False); pd.concat(trials).to_csv(out/'trial_metrics.csv',index=False)
    table=pd.DataFrame(rows); table.select_dtypes('number').agg(['mean','std']).to_csv(out/'mean_sd.csv'); return table

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--subjects',nargs='+',default=[f'A{i:02d}' for i in range(1,10)]); p.add_argument('--data-dir',type=Path,default=ROOT); p.add_argument('--out',type=Path,default=ROOT/'13_multi_subject_results'); a=p.parse_args(); run(a.subjects,a.data_dir,a.out)
