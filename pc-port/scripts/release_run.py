# SPDX-License-Identifier: GPL-2.0-or-later
"""Runs a release folder's game the way its launcher does (kGameEnvironment of launcher.cpp plus
the session's settings), on COPIES of its saves and shader cache, with the window hidden unless
--visible (Claude, 2026-10-20). Nothing of the release folder is written.

python scripts/release_run.py <release dir> <work dir> [--bin DIR] [--seconds 300] [--pad run|none]
                               [--set K=V ...] [--visible]

Results: the run's logs in <work dir>/logs, the exit code, the frames summary (auto_porte's).

--play S (2026-11-26, the faster test runs): the robot starts 3 s after the game came into play
(ISS_PAD_SCRIPT_AFTER_GAMEPLAY, the DLL's gameplay clock) and the game ends S s after that
(ISS_STOP_AFTER_GAMEPLAY_S); the summary then covers only the robot's window, with counters
(command processor per 1000 draws, native share, compiles), written to <work>/summary.json.
The cache is not copied per run (45k files, ~30 s): a test cache (out/experimental/test-caches,
copied once from the source) is used in place, and after the run every file the run created is
deleted and every file it changed is copied back from the source (the game also rewrites some
.spv/.meta/.key files in place, 2026-11-26: hard links changed the source cache). The source is
only read.

Faster test runs (2026-12-05), --play only:
- Warm test cache: the release's first-start precompile (eu.jobs, ~11 s and ~1800 pipelines) was
  redone by every run, since the rollback deleted what it built. Once per test cache and jobs file a
  warm-up start runs the precompile alone and stops; the files it created or changed are kept in
  <test cache>-warm and become part of the cache's baseline (the rollback restores them). A player
  precompiles once too, so the warm cache is the usual state. --cold-precompile skips the warm-up
  (the overlay, when there is one, stays the baseline; --copy-cache gives a cold cache).
- The opening movie stays by default: its ~10 s are when the pipeline preload's background
  compiles (~6700 pipelines each start) finish. Without it (2026-12-05, tempo4) the game came into
  play 8 s sooner but those compiles ran on into the robot's window (5311 pipelines in play against
  ~35, p99 30 ms against 25, a 241 ms frame): the measurement changed. --skip-splash
  (ISS_TEST_SKIP_SPLASH=1, src/files.c, probes built since 2026-12-05: the movie is not found) is
  for runs that only check a crash or an image. Pressing CROSS does not skip the movie.
- The rollback lists folders with os.scandir (its stat is free on Windows) instead of a stat per
  file.
- <work>/logs/timeline.tsv and the "phases" line: when each part of the start happened."""
import argparse
import csv
import json
import re
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def game_environment():
    text = (ROOT / 'launcher/launcher.cpp').read_text(encoding='utf-8')
    block = text[text.index('kGameEnvironment[][2] = {'):]
    block = block[:block.index('};')]
    # C++ comments, and adjacent string literals as one (a value split over two lines).
    block = re.sub(r'//[^\n]*', '', block)
    block = re.sub(r'"\s*"', '', block)
    return dict(re.findall(r'\{"([A-Z0-9_]+)",\s*"([^"]*)"\}', block))


TEST_CACHES = ROOT / 'out/experimental/test-caches'


def test_cache_for(src):
    """The test cache of a source cache: copied once (a marker file names the source)."""
    import hashlib
    key = hashlib.sha256(str(src).lower().encode()).hexdigest()[:12]
    dst = TEST_CACHES / key
    marker = TEST_CACHES / (key + '.source.txt')
    if not (dst.is_dir() and marker.is_file()):
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f'making the test cache of {src} (once)')
        shutil.copytree(src, dst)
        (dst / '.unverified').unlink(missing_ok=True)
        marker.write_text(str(src), encoding='utf-8')
    return dst


def scan_files(root):
    """{relative path: newest of mtime/ctime in ns} of every file under root (os.scandir: on Windows
    the directory listing carries the times, no stat per file)."""
    out = {}
    if not Path(root).is_dir():
        return out
    stack = [(str(root), '')]
    while stack:
        folder, rel = stack.pop()
        with os.scandir(folder) as it:
            for e in it:
                r = rel + e.name
                if e.is_dir(follow_symlinks=False):
                    stack.append((e.path, r + '/'))
                else:
                    st = e.stat(follow_symlinks=False)
                    out[r] = max(st.st_mtime_ns, st.st_ctime_ns)
    return out


def rollback_test_cache(cache, src, start_ns, overlay=None):
    """Undoes a run in its test cache: files created since start_ns removed, files changed since then
    (or missing) copied back from the baseline: the warm overlay's copy when it has one, else src's.
    Returns (created, restored)."""
    created = restored = 0
    have = scan_files(cache)
    base_src = scan_files(src)
    base_overlay = scan_files(overlay) if overlay else {}

    def original(rel):
        if rel in base_overlay:
            return Path(overlay) / rel
        if rel in base_src:
            return Path(src) / rel
        return None

    for rel, t in have.items():
        if t < start_ns:
            continue
        f = Path(cache) / rel
        o = original(rel)
        if o:
            shutil.copy2(o, f)
            restored += 1
        else:
            f.unlink()
            created += 1
    # Files the run deleted.
    for rel in set(base_src) | set(base_overlay):
        if rel not in have:
            f = Path(cache) / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original(rel), f)
            restored += 1
    return created, restored


def warm_key(jobs):
    st = jobs.stat()
    return f'{jobs}|{st.st_size}|{st.st_mtime_ns}'


def drop_overlay(cache, src, overlay):
    """Takes a warm overlay out of the test cache (its files back to src's, or removed)."""
    src_files = scan_files(src)
    for rel in scan_files(overlay):
        f = Path(cache) / rel
        if rel in src_files:
            shutil.copy2(Path(src) / rel, f)
        elif f.exists():
            f.unlink()
    shutil.rmtree(overlay)


def warm_up(env, cache, src, overlay, marker, jobs, image, bin_dir, logs):
    """One start that runs the first-start precompile and stops; what it wrote becomes the overlay."""
    if overlay.exists():
        print('the jobs file changed: dropping the old warm overlay')
        drop_overlay(cache, src, overlay)
    marker.unlink(missing_ok=True)
    logs.mkdir(parents=True)
    env = dict(env, ISS_STOP_FILE=str(logs / 'stop.request'), ISS_PAD_SCRIPT='none',
               SHADPS4_FRAME_CSV=str(logs / 'frames.csv'))
    env.pop('ISS_STOP_AFTER_GAMEPLAY_S', None)
    t0 = time.time()
    start_ns = time.time_ns()
    with open(logs / 'stdout.log', 'wb') as out, open(logs / 'stderr.log', 'wb') as err:
        p = subprocess.Popen([str(bin_dir / 'iss-probe.exe'), str(image), '--entry'], cwd=str(image.parent),
                             env=env, stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
        done = re.compile(rb'PRECOMPILE_JOBS \d+ graphics records')
        while p.poll() is None and time.time() - t0 < 300:
            if done.search((logs / 'stderr.log').read_bytes()):
                time.sleep(2)  # the pipeline checkpoint that follows
                break
            time.sleep(0.5)
        (logs / 'stop.request').write_text('warm-up done')
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    if not done.search((logs / 'stderr.log').read_bytes()):
        print(f'warm-up: the precompile never finished (logs {logs}); the cache stays cold')
        rollback_test_cache(cache, src, start_ns)
        return False
    files = 0
    for rel, t in scan_files(cache).items():
        if t >= start_ns:
            dst = overlay / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(cache) / rel, dst)
            files += 1
    marker.write_text(warm_key(jobs), encoding='utf-8')
    print(f'warm-up in {time.time() - t0:.0f} s: {files} precompiled files kept in {overlay}')
    return True


def sample_log_sizes(work, p, start):
    """<work>/logs/timeline.tsv: every 0.25 s the run's seconds and the sizes of stdout.log and
    stderr.log, so a log line's byte offset gives the second it was written (phase_times)."""
    import threading
    logs = work / 'logs'

    def loop():
        with open(logs / 'timeline.tsv', 'w', encoding='utf-8') as out:
            while p.poll() is None:
                try:
                    a = (logs / 'stdout.log').stat().st_size
                    b = (logs / 'stderr.log').stat().st_size
                except OSError:
                    a = b = 0
                out.write(f'{time.time() - start:.2f}\t{a}\t{b}\n')
                out.flush()
                time.sleep(0.25)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


PHASES = [  # (log, label, pattern): the first line matching gives the phase's start.
    ('stderr', 'precompile', rb'PRECOMPILE_JOBS progress|PRECOMPILE_JOBS \d+ graphics'),
    ('stderr', 'precompile_done', rb'PRECOMPILE_JOBS \d+ graphics records'),
    ('stdout', 'first_frame', rb'GPU_PRESENT frame=1 '),
    ('stdout', 'splash_movie', rb'movies/cutscene/splash'),
    ('stdout', 'world_load', rb'world_[a-z]+\.xpps'),
    ('stderr', 'in_play', rb'GAMEPLAY_CLOCK started'),
    ('stderr', 'stop', rb'GAMEPLAY_CLOCK stop'),
]


def phase_times(work):
    """The second of each phase's first log line, from timeline.tsv."""
    logs = work / 'logs'
    rows = []
    if (logs / 'timeline.tsv').is_file():
        for line in (logs / 'timeline.tsv').read_text(encoding='utf-8').splitlines():
            t, a, b = line.split('\t')
            rows.append((float(t), int(a), int(b)))
    out = {}
    for log, label, pattern in PHASES:
        f = logs / f'{log}.log'
        m = re.search(pattern, f.read_bytes()) if f.is_file() else None
        if not m:
            continue
        col = 1 if log == 'stdout' else 2
        out[label] = next((r[0] for r in rows if r[col] > m.start()), None)
    return out


def play_summary(frames, stderr_log):
    """The robot's window of a --play run: from 3 s after the game came into play to the end."""
    rows = list(csv.DictReader(open(frames, newline='')))
    f = lambda r, k: float(r.get(k) or 0)
    start = None
    streak = 0
    for i, r in enumerate(rows):
        streak = streak + 1 if f(r, 'draws') >= 1500 else 0
        if streak >= 30:
            start = i
            break
    if start is None:
        return {'error': 'the game never came into play'}
    # 3 s of the robot's delay, then its window.
    t = 0.0
    i = start
    while i < len(rows) and t < 3000.0:
        t += f(rows[i], 'present_ms')
        i += 1
    win = rows[i:]
    ms = sorted(f(r, 'present_ms') for r in win)
    total_s = sum(ms) / 1000.0
    pct = lambda p: ms[min(len(ms) - 1, int(p * len(ms)))] if ms else 0
    steady = [r for r in win if f(r, 'pipelines_created') == 0]
    draws = sum(f(r, 'draws') for r in steady) or 1
    cp = sum(f(r, 'command_processor_ms') for r in steady)
    heavy = [r for r in steady if f(r, 'draws') >= 9000]
    log = open(stderr_log, errors='replace').read() if Path(stderr_log).is_file() else ''
    native = re.findall(r'cp executed=\d+ draws=(\d+)', log)
    engine = re.findall(r'NATIVE_PASSES draws=(\d+)', log)
    wait = re.findall(r'cp_wait_us/submit=(\d+)', log)
    return {
        'seconds': round(total_s, 1), 'frames': len(win),
        'fps': round(len(win) / total_s, 1) if total_s else 0,
        'p50_ms': round(pct(0.5), 2), 'p99_ms': round(pct(0.99), 2), 'max_ms': round(ms[-1], 1) if ms else 0,
        'over_25ms': sum(x > 25 for x in ms), 'over_33ms': sum(x > 33 for x in ms),
        'over_50ms': sum(x > 50 for x in ms), 'over_100ms': sum(x > 100 for x in ms),
        'cp_ms_per_1k_draws': round(cp / draws * 1000, 3),
        'heavy_frames': len(heavy),
        'heavy_cp_ms': round(sum(f(r, 'command_processor_ms') for r in heavy) / len(heavy), 2) if heavy else 0,
        'draws_per_frame': round(sum(f(r, 'draws') for r in win) / max(1, len(win)), 0),
        'pipelines_in_play': int(sum(f(r, 'pipelines_created') for r in win)),
        'shaders_in_play': int(sum(f(r, 'shader_compiles') for r in win)),
        'native_share': round(int(native[-1]) / int(engine[-1]), 4) if native and engine and int(engine[-1]) else None,
        'cp_wait_us_per_submit': int(wait[-1]) if wait else None,
    }


def format_summary(r):
    if 'error' in r:
        return r['error']
    return (f"robot {r['seconds']} s: fps {r['fps']}  p50 {r['p50_ms']}  p99 {r['p99_ms']}  max {r['max_ms']}  "
            f">33 {r['over_33ms']}  >50 {r['over_50ms']}  >100 {r['over_100ms']}\n"
            f"CP per 1k draws {r['cp_ms_per_1k_draws']} ms  heavy CP {r['heavy_cp_ms']} ms ({r['heavy_frames']} frames)  "
            f"draws/frame {r['draws_per_frame']:.0f}  native {r['native_share']}  "
            f"CP wait/submit {r['cp_wait_us_per_submit']} us  compiles {r['pipelines_in_play']} pipelines, "
            f"{r['shaders_in_play']} shaders")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('release', type=Path)
    ap.add_argument('work', type=Path)
    ap.add_argument('--bin', type=Path, help='iss-probe.exe and iss-gpu.dll to use (default: the release bin)')
    ap.add_argument('--seconds', type=int, default=300)
    ap.add_argument('--pad', default='run')
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--image', type=Path, help='the prepared game image to use instead of the release one')
    ap.add_argument('--cache', type=Path, help='the shader cache (current) to copy instead of the release one')
    ap.add_argument('--visible', action='store_true', help='show the game window (default: hidden)')
    ap.add_argument('--saves', type=Path, help='the saves folder to copy instead of the release one')
    ap.add_argument('--play', type=int, help='seconds of robot after the game came into play (see above)')
    ap.add_argument('--copy-cache', action='store_true', help='copy the cache into the run dir (the old way)')
    ap.add_argument('--cold-precompile', action='store_true', help='no warm-up of the test cache (see above)')
    ap.add_argument('--skip-splash', action='store_true',
                    help='no opening movie (crash/image checks only: it changes the measurement, see above)')
    args = ap.parse_args()
    rel = args.release.resolve()
    work = args.work.resolve()
    if work.exists():
        sys.exit(f'work dir exists: {work}')
    ini = dict(line.split('=', 1) for line in (rel / 'user/launcher.ini').read_text(encoding='utf-8').splitlines() if '=' in line)
    bin_dir = (args.bin or rel / 'bin').resolve()
    # Copies: the release folder is never written.
    shutil.copytree(args.saves or rel / 'user/saves', work / 'saves')
    cache_src = (args.cache or rel / 'user/shader-cache/current').resolve()
    t0 = time.time()
    if args.copy_cache:
        cache_dir = work / 'cache'
        shutil.copytree(cache_src, cache_dir)
        print(f'cache copied in {time.time() - t0:.1f} s')
    else:
        cache_dir = test_cache_for(cache_src)
        print(f'test cache {cache_dir} ready in {time.time() - t0:.1f} s')
    run_start_ns = time.time_ns()
    (work / 'cache/.unverified').unlink(missing_ok=True)
    (work / 'logs').mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('ISS_', 'SHADPS4_', 'BB_'))}
    env.update(game_environment())
    limit = int(ini.get('fps_limit', '0') or 0)
    env.update(
        ISS_GAME_DIR=ini['game_dir'], ISS_SAVE_ROOT=str(work / 'saves'),
        ISS_PIPELINE_CACHE_ROOT=str(cache_dir), ISS_STOP_FILE=str(work / 'logs/stop.request'),
        ISS_FULLSCREEN='0', BB_PRESENT_MODE=ini.get('vsync', 'Immediate'), BB_FPS_LIMIT=str(limit),
        BB_FSR1=ini.get('fsr', '0'), ISS_ASYNC_SKIP_DRAWS=ini.get('shader_mode', '0'),
        ISS_GPU_BLACKBOX=ini.get('blackbox', '0'), ISS_HYBRID_BENCH_HIDDEN='0' if args.visible else '1',
        ISS_PAD_SCRIPT=args.pad, ISS_PAD_SCRIPT_DELAY='50', ISS_PAD_REAL='0',
        **({'ISS_PAD_SCRIPT_AFTER_GAMEPLAY': '3', 'ISS_STOP_AFTER_GAMEPLAY_S': str(args.play + 3)}
           if args.play else {}),
        SHADPS4_FRAME_CSV=str(work / 'logs/frames.csv'))
    if limit:
        env['BB_VBLANK_HZ'] = str(limit * ((240 + limit - 1) // limit))
    library = rel / 'shaders/recipes'
    if (library / 'manifest.json').is_file():
        env['ISS_PIPELINE_LIBRARY'] = str(library)
    # As the launcher (LaunchGame): the first-start precompile when the release has a job file.
    jobs = rel / 'user/precompile/eu.jobs'
    if jobs.is_file():
        env['ISS_PRECOMPILE_JOBS_FILE'] = str(jobs)
    if ini.get('dlc_dir'):
        env['ISS_DLC_DIR'] = ini['dlc_dir']
    for item in args.set:
        k, _, v = item.partition('=')
        env[k] = v
    image = (args.image or rel / 'user/prepared/boot-linked.bin').resolve()
    overlay = None
    if not args.copy_cache:
        overlay = cache_dir.parent / (cache_dir.name + '-warm')
        marker = cache_dir.parent / (cache_dir.name + '.warm.txt')
        if args.play and jobs.is_file() and not args.cold_precompile:
            fresh = marker.is_file() and marker.read_text(encoding='utf-8') == warm_key(jobs)
            if not fresh:
                warm_up(env, cache_dir, cache_src, overlay, marker, jobs, image, bin_dir, work / 'warm-up')
        if not overlay.is_dir():
            overlay = None
        run_start_ns = time.time_ns()
    if args.skip_splash:
        env['ISS_TEST_SKIP_SPLASH'] = '1'
    out = open(work / 'logs/stdout.log', 'wb')
    err = open(work / 'logs/stderr.log', 'wb')
    start = time.time()
    p = subprocess.Popen([str(bin_dir / 'iss-probe.exe'), str(image), '--entry'], cwd=str(image.parent),
                         env=env, stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
    sample_log_sizes(work, p, start)
    try:
        p.wait(timeout=args.seconds)
    except subprocess.TimeoutExpired:
        (work / 'logs/stop.request').write_text('stop')
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    print(f'exit=0x{p.returncode & 0xFFFFFFFF:08x} after {time.time() - start:.0f} s, logs {work / "logs"}')
    times = phase_times(work)
    print('phases (s after start): ' + '  '.join(f'{k} {v:.1f}' for k, v in times.items() if v is not None))
    frames = work / 'logs/frames.csv'
    if not frames.is_file():
        # The game writes frames.csv into the run dir of ISS_FRAME_TS / its own log dir.
        for candidate in work.rglob('frames.csv'):
            frames = candidate
            break
    if not args.copy_cache:
        t1 = time.time()
        created, restored = rollback_test_cache(cache_dir, cache_src, run_start_ns, overlay)
        print(f'test cache rolled back in {time.time() - t1:.1f} s: {created} created files removed, '
              f'{restored} changed files restored')
    if frames.is_file():
        sys.path.insert(0, str(Path(__file__).parent))
        if args.play:
            result = play_summary(frames, work / 'logs/stderr.log')
            (work / 'summary.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
            print(format_summary(result))
        else:
            import auto_porte
            print(auto_porte.summary(frames.parent))


if __name__ == '__main__':
    main()
