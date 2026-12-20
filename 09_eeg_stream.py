"""replay one trial, or evaluate all a01e trials without physical output."""
import argparse,time
from neurodrive_core import load_replay,replay_trial,ROOT

def main():
    p=argparse.ArgumentParser(); p.add_argument('--trial',type=int,default=0); p.add_argument('--all',action='store_true'); p.add_argument('--data-dir',default=ROOT); a=p.parse_args()
    data=load_replay(a.data_dir)
    if a.all:
        n=started=correct=total=0
        for i in range(len(data[4])):
            rows=list(replay_trial(data,i)); n+=1; started+=any(r['state']=='MOVING' for r in rows)
            for r in rows:
                if r['command'] in ('A','D'):
                    total+=1; correct+=r['command']==('D' if r['actual_label'] else 'A')
        print(f'Total trials: {n}\nMovement initiated: {started}\nCorrect steering commands: {correct}\nIncorrect steering commands: {total-correct}\nMovement initiation rate: {started/n:.2%}\nSteering accuracy: {correct/total:.2%}' if total else 'No steering commands')
    else:
        t0=time.monotonic()
        for r in replay_trial(data,a.trial):
            time.sleep(max(0,t0+r['time']-time.monotonic())); print(r)
        print('Stream ended | Command: X')
if __name__=='__main__': main()
