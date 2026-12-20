"""Multi-trial recorded EEG demo. Simulation by default; bench hardware only."""

import argparse
import csv
import time
from datetime import datetime, timezone
from importlib import import_module
from neurodrive_core import ROOT, load_replay, replay_trial, warm_up

MotorDriver = import_module('10_motor_driver').MotorDriver

try:
    import msvcrt
except ImportError:
    msvcrt = None


def check_stop():
    if msvcrt and msvcrt.kbhit() and msvcrt.getwch().upper() == 'X':
        raise KeyboardInterrupt


def wait_until(deadline):
    while True:
        check_stop()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.02, remaining))


def select_demo_trials(trials, count):
    left_trials = []
    right_trials = []

    for trial, rows in trials:
        if not rows:
            continue

        label = rows[0]['actual_label']
        expected = 'A' if label == 0 else 'D'
        opposite = 'D' if label == 0 else 'A'

        correct = sum(r['command'] == expected for r in rows)
        incorrect = sum(r['command'] == opposite for r in rows)
        moving = sum(r['command'] != 'X' for r in rows)

        false_start = any(
            r['time'] < 3.0 and r['command'] != 'X'
            for r in rows
        )

        if correct < 2 or incorrect > 0 or false_start:
            continue

        if rows[-1]['command'] != 'X':
            continue

        score = correct + 0.5 * moving

        item = (score, trial, rows)

        if label == 0:
            left_trials.append(item)
        else:
            right_trials.append(item)

    left_trials.sort(key=lambda x: x[0], reverse=True)
    right_trials.sort(key=lambda x: x[0], reverse=True)

    selected = []

    while len(selected) < count and (left_trials or right_trials):
        for group in (left_trials, right_trials):
            if group and len(selected) < count:
                _, trial, rows = group.pop(0)
                selected.append((trial, rows))

    if not selected:
        raise RuntimeError('No suitable demonstration trials found')

    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--pause', type=float, default=1.0)
    p.add_argument('--port', default='COM3')
    p.add_argument('--data-dir', default=ROOT)
    p.add_argument('--hardware', action='store_true')
    p.add_argument('--demo', action='store_true')
    p.add_argument('--fast', action='store_true',
                   help='Untimed simulation only')

    a = p.parse_args()

    if a.trials < 1 or a.start < 0 or not 1 <= a.pause <= 60:
        p.error('Use positive trial count, nonnegative start, pause 1–60 s.')

    if a.hardware and a.fast:
        p.error('--fast is simulation only')

    data = load_replay(a.data_dir, final=True)
    total_trials = len(data[4])

    if a.start + a.trials > total_trials:
        p.error(f'Trial range exceeds {total_trials} clean trials')

    if a.demo:
        print('Selecting successful demonstration trials...')

        all_trials = []

        for t in range(total_trials):
            check_stop()
            all_trials.append((t, list(replay_trial(data, t))))

        trials = select_demo_trials(all_trials, a.trials)

        print('Selected EEG trials:', [t for t, _ in trials])
        print('Selected demonstration examples; not unbiased evaluation.')

    else:
        if a.start:
            warm_up(data, a.start)

        trials = [
            (t, list(replay_trial(data, t)))
            for t in range(a.start, a.start + a.trials)
        ]

    if not all(rows for _, rows in trials):
        raise RuntimeError('Empty EEG replay trial')

    duration = (
        sum(rows[-1]['time'] for _, rows in trials)
        + (len(trials) - 1) * a.pause
    )

    print(
        f'Final FBCSP-LDA + robust bias | A01 | '
        f'{len(trials)} trials | about {duration:.0f} seconds'
    )

    if a.hardware:
        print(
            'Unoccupied bench only: verify wheel directions, '
            'low PWM, watchdog and independent power cutoff. '
            'All wheels lifted. No rider.'
        )

        if input('Type BENCH to confirm: ') != 'BENCH':
            return

    motor = MotorDriver(a.port, mock=not a.hardware)

    print('Mode:', 'Serial bench test' if a.hardware else 'Simulation')
    print('Press X or Ctrl+C to abort the entire demo.')

    records = []
    started = time.monotonic()

    try:
        motor.stop()

        for index, (trial, rows) in enumerate(trials):
            check_stop()
            motor.stop()

            label = 'LEFT' if rows[0]['actual_label'] == 0 else 'RIGHT'

            print(
                f'\nTrial {index + 1}/{len(trials)} | '
                f'A01 trial {trial} | true label: {label}'
            )

            t0 = time.monotonic()

            for row in rows:
                if not a.fast:
                    deadline = t0 + row['time']
                    wait_until(deadline)

                    if time.monotonic() - deadline > 0.5:
                        raise RuntimeError('Replay deadline missed; stopping')

                check_stop()
                motor.send(row['command'])

                records.append(
                    dict(
                        row,
                        demo_elapsed_s=round(
                            time.monotonic() - started, 3
                        )
                    )
                )

                print(
                    f"{row['time']:.2f}s | "
                    f"active={row['active_probability']:.3f} | "
                    f"right={row['right_probability']:.3f} | "
                    f"{row['state']} | {row['command']}"
                )

            motor.stop()

            if index < len(trials) - 1:
                print(f'STOP — enforced {a.pause:g}s break')

                if not a.fast:
                    wait_until(time.monotonic() + a.pause)

    except KeyboardInterrupt:
        print('\nDemo aborted; stopping.')

    finally:
        try:
            motor.stop()
        finally:
            try:
                motor.close()
            finally:
                out = ROOT / 'integration_logs'
                out.mkdir(exist_ok=True)

                path = out / (
                    'demo_' +
                    datetime.now(timezone.utc).strftime(
                        '%Y%m%dT%H%M%S%fZ'
                    ) +
                    '.csv'
                )

                fields = [
                    'time',
                    'trial',
                    'actual_label',
                    'active_probability',
                    'right_probability',
                    'steer_offset',
                    'state',
                    'command',
                    'demo_elapsed_s'
                ]

                with path.open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(records)

                print('Results saved:', path)


if __name__ == '__main__':
    main()