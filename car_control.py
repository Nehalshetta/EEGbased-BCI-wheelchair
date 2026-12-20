"""windows console manual bench test (explicit hardware access)."""
import argparse,time
from importlib import import_module

def main():
    import msvcrt
    p=argparse.ArgumentParser(); p.add_argument('--port',default='COM3'); a=p.parse_args()
    if input('Unoccupied bench test with wheels lifted and cutoff ready? Type BENCH: ')!='BENCH': return
    motor=import_module('10_motor_driver').MotorDriver(a.port,mock=False)
    print('W/A/S/D movement, X stop, Q quit. Firmware timeout after 500 ms.')
    try:
        while True:
            if msvcrt.kbhit():
                k=msvcrt.getwch().upper()
                if k=='Q': break
                if k in 'WASDX': motor.send(k)
            time.sleep(.01)
    finally: motor.close()
if __name__=='__main__': main()
