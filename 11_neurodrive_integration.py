"""timed eeg replay and logging. mock unless --hardware explicitly."""
import argparse,csv,time
from datetime import datetime,timezone
from importlib import import_module
from neurodrive_core import ROOT,load_replay,replay_trial,warm_up
MotorDriver=import_module('10_motor_driver').MotorDriver

def main():
    p=argparse.ArgumentParser(); p.add_argument('--trial',type=int,default=0); p.add_argument('--port',default='COM3'); p.add_argument('--hardware',action='store_true'); p.add_argument('--data-dir',default=ROOT)
    p.add_argument('--final',action='store_true',help='final controller: FBCSP-LDA steering + robust bias tracker (scripts 17/18)')
    p.add_argument('--consensus-start',action='store_true',help='start only if CSP-LDA AND Riemann detectors agree (script 22)'); a=p.parse_args()
    if a.hardware:
        print('UNOCCUPIED BENCH TEST ONLY. Do not enable motor power until wiring, reduced PWM and independent cutoff are verified.')
        if input('Type BENCH to confirm: ')!='BENCH': return
    try: import msvcrt
    except ImportError: msvcrt=None
    data=load_replay(a.data_dir,final=a.final,consensus_start=a.consensus_start); rows=[]
    print('Controller:', ('final (FBCSP-LDA + robust bias)' if a.final else 'original (CSP-LDA)')+(' + consensus start' if a.consensus_start else ''))
    if a.final and a.trial>0:
        print(f'Warming up the bias tracker on trials 0-{a.trial-1} (no motor commands) ...'); warm_up(data,a.trial)
    motor=MotorDriver(a.port,mock=not a.hardware)
    print('Mode:', 'Serial bench test' if a.hardware else 'Simulation'); print('Ctrl+C to stop; X also works in Windows console.')
    def check_stop():
        if msvcrt and msvcrt.kbhit() and msvcrt.getwch().upper()=='X': raise KeyboardInterrupt
    try:
        t0=time.monotonic()
        for r in replay_trial(data,a.trial):
            while time.monotonic()<t0+r['time']:
                check_stop(); time.sleep(min(.02,max(0,t0+r['time']-time.monotonic())))
            check_stop()
            if time.monotonic()-t0-r['time']>.5: raise RuntimeError('Replay deadline missed; stopping')
            motor.send(r['command']); rows.append(r); print(r)
    except KeyboardInterrupt: print('EMERGENCY STOP ACTIVATED')
    finally:
        try: motor.close()
        finally:
            out=ROOT/'integration_logs'; out.mkdir(exist_ok=True)
            file=out/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.csv')
            with file.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['time','trial','actual_label','active_probability','right_probability','steer_offset','state','command']); writer.writeheader(); writer.writerows(rows)
            print('Results saved:',file)
if __name__=='__main__': main()
