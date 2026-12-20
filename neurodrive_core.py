"""shared offline replay functions. the hardware path is opt-in only."""
from pathlib import Path
import json
import numpy as np
import mne
import nb05_bci_utils as bu
import nb07_bci_control as bc
ROOT=Path(__file__).resolve().parent
FINAL_STEER='17_best_left_right_model_A01.joblib'
CONSENSUS_DETECTOR='22_riemann_rest_detector_A01.joblib'

def load_replay(data_dir=ROOT, final=False, consensus_start=False):
    mne.set_log_level('ERROR')
    cfg=json.loads((ROOT/'08_controller_config.json').read_text())
    steer_file=FINAL_STEER if final else cfg['steer_model']
    for f in [steer_file]+([CONSENSUS_DETECTOR] if consensus_start else []):
        if not (ROOT/f).exists(): raise FileNotFoundError(f'{f} missing: run 17_classifier_comparison.py / 22_pfurtscheller_hybrid_start.py first')
    model,_,sf=bc.load_model(str(ROOT/steer_file))
    detector,_,sf2=bc.load_model(str(ROOT/cfg['rest_detector']))
    if sf!=sf2 or sf!=cfg['sfreq']: raise ValueError('Sampling rate mismatch')
    d=Path(data_dir); X,y,a,r=bu.load_eval_with_rest(str(d/'A01E.gdf'),str(d/'A01E.mat'))
    keep=~a & np.isfinite(X).all(axis=(1,2)) & np.isfinite(r).all(axis=(1,2))
    loaded=(cfg,model,detector,sf,X[keep],y[keep],r[keep])
    if not (final or consensus_start): return loaded
    import nd_eval as ne
    extra=dict(tracker=ne.BiasTracker(**ne.ADAPTIVE_ROBUST) if final else None, start_detector=None)
    if consensus_start:
        extra['start_detector'],_,sf3=bc.load_model(str(ROOT/CONSENSUS_DETECTOR))
        if sf3!=sf: raise ValueError('Sampling rate mismatch')
    return loaded+(extra,)

def replay_trial(loaded, trial):
    cfg,model,det,sf,X,y,r,*more=loaded
    extra=more[0] if more else {}
    tracker,start_det=extra.get('tracker'),extra.get('start_detector')
    if not 0<=trial<len(X): raise IndexError('Trial out of range')
    ctrl=bc.Controller(thr=cfg['steer_threshold'],thr_active=cfg['active_threshold'],start_hits=cfg['start_hits'],stop_after=cfg['stop_after'])
    signal=np.concatenate([r[trial],X[trial]],axis=1); w=round(cfg['window_length_s']*sf); i=0
    while True:
        start=round(i*cfg['decision_stride_s']*sf); end=start+w
        if end>signal.shape[1]: break
        eeg=signal[:,start:end][None,:,:]
        pr=float(bc.p_right(model,eeg)[0]); pa=float(bc.p_right(det,eeg)[0]); i+=1
        if not np.isfinite([pr,pa]).all(): raise ValueError('Nonfinite model probability')
        offset=tracker.offset() if tracker is not None else 0.0
        q=pr if offset==0.0 else float(1/(1+np.exp(-(np.log(np.clip(pr,1e-6,1-1e-6)/np.clip(1-pr,1e-6,1-1e-6))+offset))))
        pa_ctrl=pa
        if start_det is not None and ctrl.state==bc.STOPPED:
            ps=float(bc.p_right(start_det,eeg)[0])
            if not np.isfinite(ps): raise ValueError('Nonfinite model probability')
            pa_ctrl=min(pa,ps)
        state,steer=ctrl.update(q,pa_ctrl)
        if tracker is not None: tracker.update(pr,pa>=cfg['active_threshold'])
        command='X' if state==bc.STOPPED else {'left':'A','right':'D',None:'W'}[steer]
        yield dict(time=end/sf,trial=trial,actual_label=int(y[trial]),active_probability=pa,right_probability=pr,steer_offset=offset,state=state,command=command)

def warm_up(loaded, upto):
    """replay trials 0..upto-1 without output so the bias tracker is where."""
    for t in range(upto):
        for _ in replay_trial(loaded,t): pass
