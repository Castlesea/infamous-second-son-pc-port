# SPDX-License-Identifier: GPL-2.0-or-later
"""A/B of a release run, rounds alternated (Claude, 2026-11-26):

python scripts/ab_run.py <release> <out dir> --a "K=V ..." --b "K=V ..." [--rounds 3] [--play 60]
                         [--bin-a DIR] [--bin-b DIR] [--saves DIR] [--pad run]

Runs A, B, A, B... with release_run.py --play (the robot starts when the game comes into play, the
test cache is rolled back after each run) and prints, per metric, each round and the mean of A and
B with their spread, so a difference smaller than the rounds' own spread reads as noise.
The results are also written to <out dir>/ab.json."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METRICS = [
    ('fps', 'FPS', +1), ('p99_ms', 'p99 ms', -1), ('over_33ms', '>33 ms', -1), ('over_50ms', '>50 ms', -1),
    ('max_ms', 'worst ms', -1), ('cp_ms_per_1k_draws', 'CP per 1k draws', -1),
    ('heavy_cp_ms', 'heavy CP ms', -1), ('draws_per_frame', 'draws/frame', 0),
    ('native_share', 'native share', +1), ('cp_wait_us_per_submit', 'CP wait us', -1),
    ('pipelines_in_play', 'pipelines in play', -1),
]


def run(args, side, n, sets, bin_dir):
    work = args.out / f'{side}{n}'
    cmd = [sys.executable, str(ROOT / 'scripts/release_run.py'), str(args.release), str(work),
           '--play', str(args.play), '--seconds', str(args.play + 150), '--pad', args.pad, '--visible']
    if args.saves:
        cmd += ['--saves', str(args.saves)]
    if bin_dir:
        cmd += ['--bin', str(bin_dir)]
    for item in sets:
        cmd += ['--set', item]
    out = subprocess.run(cmd, capture_output=True, text=True)
    (args.out / f'{side}{n}.txt').write_text(out.stdout + out.stderr, encoding='utf-8')
    summary = work / 'summary.json'
    result = json.loads(summary.read_text(encoding='utf-8')) if summary.is_file() else {'error': 'no summary'}
    print(f'{side}{n}: ' + (result.get('error') or
          f"fps {result['fps']} >33 {result['over_33ms']} CP/1k {result['cp_ms_per_1k_draws']} "
          f"draws/frame {result['draws_per_frame']:.0f}"), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('release', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--a', default='', help='settings of A, "K=V K=V"')
    ap.add_argument('--b', default='', help='settings of B')
    ap.add_argument('--bin-a', type=Path)
    ap.add_argument('--bin-b', type=Path)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--play', type=int, default=60)
    ap.add_argument('--pad', default='run')
    ap.add_argument('--saves', type=Path, default=ROOT / 'out/user/city-savedata-backup-20261017')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {'A': [], 'B': []}
    for n in range(1, args.rounds + 1):
        for side in ('A', 'B') if n % 2 else ('B', 'A'):
            sets = (args.a if side == 'A' else args.b).split()
            results[side].append(run(args, side, n, sets, args.bin_a if side == 'A' else args.bin_b))
    print(f"\n{'metric':20s} {'A rounds':28s} {'B rounds':28s} {'A mean':>9s} {'B mean':>9s} {'B-A':>8s} {'noise':>7s}")
    table = {}
    for key, label, better in METRICS:
        a = [r[key] for r in results['A'] if r.get(key) is not None]
        b = [r[key] for r in results['B'] if r.get(key) is not None]
        if not a or not b:
            continue
        ma, mb = statistics.mean(a), statistics.mean(b)
        # Noise: the larger spread (max - min) of the two sides, against the mean.
        noise = max(max(a) - min(a), max(b) - min(b)) / max(1e-9, abs((ma + mb) / 2)) * 100
        delta = (mb - ma) / max(1e-9, abs(ma)) * 100
        # A verdict only when it can't be the rounds' own spread: a null A/B (A = B, 2 rounds,
        # 2026-11-26) still showed "B better" by 4.5% FPS with the plain delta > spread rule.
        # Needs 3+ rounds a side, no overlap between the sides, and 1.5x the spread.
        verdict = ''
        disjoint = max(a) < min(b) or max(b) < min(a)
        if better and len(a) >= 3 and len(b) >= 3 and disjoint and abs(delta) > 1.5 * noise:
            verdict = 'B better' if delta * better > 0 else 'B worse'
        elif better:
            verdict = '(noise)'
        table[key] = {'a': a, 'b': b, 'delta_pct': round(delta, 1), 'noise_pct': round(noise, 1), 'verdict': verdict}
        fmt = lambda v: ' '.join(f'{x:g}' for x in v)
        print(f'{label:20s} {fmt(a):28s} {fmt(b):28s} {ma:9.3g} {mb:9.3g} {delta:+7.1f}% {noise:6.1f}% {verdict}')
    (args.out / 'ab.json').write_text(json.dumps({'results': results, 'table': table}, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
