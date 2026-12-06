"""Harvest the graphics pipelines compiled in play into the shipped recipes (Claude, 2026-12-05).

Every robot run copies the same cache (kn3) and compiles the same ~10-30 pipelines of the powers
again: they are new content, not lost ones (docs/engasgos-restantes-20261205.md, section 2). This
tool takes only those new pipelines, so the slow parts (the verify run, the recipe build) work on a
few hundred stages instead of the 60,000 assets of a whole merged library.

Three steps, each a subcommand:

  delta   python scripts/harvest_play_pipelines.py delta
              --base out/experimental/20261114-etapa2/library-v4
              --lineage-library out/release/<release>/shaders/recipes
              --since out/experimental/20261205-estavel/kn3/cache/CUSA00004
              --lineage out/experimental/20261205-estavel/<run1>/cache/CUSA00004 [--lineage ...]
              --output out/experimental/<dir>/delta [--dry-run]
          The graphics keys a run created (absent from --since, or with other bytes), with the
          stages they use: the run's own stages (renumbered by content, as
          package_shader_merged_library.py does, so two runs forked from kn3 that gave the same
          free index to different permutations stay apart) and the release library's stages (only
          for a run whose library-used.txt names --lineage-library, and only when --base holds the
          stage identically). Keys the base already has are left out. The output is a small library
          (SPIR-V included) holding the new keys and every stage they use: the verify run's input.
          --dry-run prints the counts only: run it after a few robot runs to see what a harvest
          would bring (unique new pipelines over all the runs).

  (verify run, the game: see docs/engasgos-fase3-20261205.md for the exact command; it writes
   verified.bin and attribs.bin, then python scripts/make_recipes.py <delta> <delta-recipes>
   verified.bin attribs.bin)

  union   python scripts/harvest_play_pipelines.py union
              --recipes out/release/<release>/shaders/recipes --add <delta-recipes>
              --output out/experimental/<dir>/recipes-new
          The release recipes plus the delta recipes in one recipe pack (manifest.json,
          recipes.bin, profile.bin, attribs.bin): keys deduplicated by their bytes, stage metas by
          name (the same name with other bytes stops the union: never ship a stage that may differ
          from the one a key was verified with), the attribute side tables merged (the release's
          entry kept on a clash, counted).

Shipping: new recipes over a cache made with the older recipes crashed the game (exit 21,
2026-11-25): a player's cache can hold a played stage at the index a new library stage now takes.
Handled since 2026-11-26 by the launcher (launcher/launcher.cpp PrepareCache): when the cache's
library-used.txt does not name the shipped manifest's sha256, the cache is set aside
(shader-cache/previous-library) and a fresh one starts. Still test new recipes with a fresh cache.

2026-12-06 (docs/handoffs/agente-shaders-20261206.md): the kn3 cache and every robot run of
20261206-* ran on the October recipes only (library-used.txt = c8fbb83d...), so --lineage-library
<release>/shaders/recipes resolves their library stages. Use --base library-v5 (verified recipes-v5
exist) so the delta's new permutation indexes come after v5's and the union onto recipes-v5 has no
name clash; --since is optional (without it every key of a lineage the base lacks is taken, e.g.
kn3's own played pipelines).

Sources are read only; outputs only under out/experimental (as package_shader_merged_library.py).
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_shader_merged_library as m  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def experimental_output(path):
    out = path.resolve()
    assert out.is_relative_to((ROOT / 'out/experimental').resolve()), 'output must be under out/experimental'
    return out


def read_key_names(path, generation):
    """name -> bytes of the graphics keys of a cache directory (same generation rule as read_dir)."""
    entries = [f for f in path.iterdir() if f.is_file() and f.name.startswith('g_')]
    if generation == 0:
        generation = 2 if any(f.suffix == '.key2' for f in entries) else 1
    suffix = '.key2' if generation == 2 else '.key'
    return {f.stem + '.key': f.read_bytes() for f in entries if f.suffix == suffix}


def stages_of_key(data):
    if len(data) < 56:
        return ()
    return tuple(h for h in struct.unpack_from('<6Q', data, 8) if h)


def read_lineage_delta(path, since_keys, generation):
    """A run cache restricted to its new graphics keys and the stages (.meta, .spv) they use, with
    the names package_shader_merged_library.read_dir gives (generation 2 files lose the '2').
    Only those files are read (a run cache holds ~50,000 files)."""
    entries = [f for f in path.iterdir() if f.is_file() and not f.is_symlink()]
    if generation == 0:
        generation = 2 if any(f.suffix in ('.key2', '.meta2', '.spv2') for f in entries) else 1
    suffixes = ('.key2', '.meta2', '.spv2') if generation == 2 else ('.key', '.meta', '.spv')

    def plain(f):
        return f.stem + f.suffix[:-1] if generation == 2 else f.name

    keys = {}
    for f in entries:
        if f.suffix == suffixes[0] and f.name.startswith('g_'):
            data = f.read_bytes()
            if since_keys.get(plain(f)) != data:
                keys[plain(f)] = data
    wanted = set()
    for data in keys.values():
        wanted.update(stages_of_key(data))
    out = dict(keys)
    for f in entries:
        if f.suffix != suffixes[2]:
            continue
        name = plain(f)
        try:
            program = int(name[2:18], 16)
            index = int(name.split('_')[1].split('.')[0])
        except (ValueError, IndexError):
            continue
        identity = m.hash_combine(program, index)
        if identity not in wanted:
            continue
        meta = path / (f'0x{identity:016x}' + suffixes[1])
        if meta.is_file():
            out[name] = f.read_bytes()
            out[f'0x{identity:016x}.meta'] = meta.read_bytes()
    return out, len(keys)


def library_index_map(library_files):
    """identity -> permutation index of every stage (.meta) of the --lineage-library pack."""
    out = {}
    for name, meta in library_files.items():
        if name.endswith('.meta') and len(meta) >= 24:
            identity, index = struct.unpack_from('<QQ', meta, 8)
            out[identity] = index
    return out


def drop_unmarked_library_stages(path, files, library_ids, base_files=None):
    """The rule of the game's preload (vk_pipeline_serialization.cpp, ISS_PRELOAD_KEEP_PLAYED,
    2026-12-05) applied to a lineage: a cache stage of a program the library also has (a library
    program) is kept only when its played_<meta ext>_<hash>.bin marker exists. Before that fix the
    game dropped such stages at every preload and gave the next played permutation the same index,
    so an older cache holds index-collided stages: the .meta of one specialization over the SPIR-V
    of another. The game never loads them; harvested, they made 56 pipelines fail with
    ErrorInitializationFailed (fragment program 0xb94242a8, kn3 perms 233-246) and closed the
    verify run in the driver (2026-12-06, docs/handoffs/agente-shaders-20261206.md). Keys that use a
    dropped stage are dropped too.
    A stage at a library index is left to the library (its files removed, its keys kept). When the
    cache's SPIR-V there differs from the base's (a stale collided copy: the game loads the
    library's, but keys of the old sessions were made with the other specialization), the keys
    that use it are dropped as well: 42 of 42 failures of the second verify run (fragment program
    0xc9640a36 perms 2-4, 0xb94242a8 233, 0xd17ca861 5 paired with vertex stages made for the
    stale copy, 2026-12-06 section 7). Returns (files, stats)."""
    marked = set()
    for f in path.iterdir():
        n = f.name
        if n.startswith('played_') and n.endswith('.bin'):
            try:
                marked.add(int(n.rsplit('_', 1)[1][:-4], 16))
            except ValueError:
                pass
    indexes = sorted(set(library_ids.values()))
    programs = set()
    for name in files:
        if name.endswith('.spv') and name.startswith('0x'):
            programs.add(int(name[2:18], 16))
    library_programs = {p for p in programs if any(m.hash_combine(p, i) in library_ids for i in indexes)}
    dropped = set()    # unmarked played stages: their keys go too
    library_slot = set()  # the cache's copy of a library stage: the key resolves to the library's
    stale = set()  # library slots whose cache SPIR-V is not the base's: their keys go
    out = {}
    for name, data in files.items():
        if name.endswith('.spv') and name.startswith('0x'):
            program = int(name[2:18], 16)
            index = int(name.split('_')[1].split('.')[0])
            identity = m.hash_combine(program, index)
            if program not in library_programs:
                continue
            if identity in library_ids:
                library_slot.add(identity)
                if base_files is not None and base_files.get(name) != data:
                    stale.add(identity)
            elif identity not in marked:
                dropped.add(identity)
    for name, data in files.items():
        if name.endswith('.spv') and name.startswith('0x'):
            identity = m.hash_combine(int(name[2:18], 16), int(name.split('_')[1].split('.')[0]))
            if identity in dropped or identity in library_slot:
                continue
        elif name.endswith('.meta') and name.startswith('0x'):
            if int(name[2:18], 16) in dropped or int(name[2:18], 16) in library_slot:
                continue
        elif name.endswith('.key') and name.startswith('g_'):
            if any(h in dropped or h in stale for h in stages_of_key(data)):
                continue
        elif name.endswith('.key') and name.startswith('c_') and len(data) >= 16:
            if struct.unpack_from('<Q', data, 8)[0] in dropped or                     struct.unpack_from('<Q', data, 8)[0] in stale:
                continue
        out[name] = data
    stats = dict(library_programs=len(library_programs), played_markers=len(marked),
                 unmarked_library_stages_dropped=len(dropped),
                 library_slot_copies_left_to_library=len(library_slot),
                 stale_library_slots=len(stale),
                 keys_dropped=sum(1 for n in files if n.endswith('.key')) -
                 sum(1 for n in out if n.endswith('.key')))
    return out, stats


def write_pack(out, files, profile, selection):
    out.mkdir(parents=True, exist_ok=False)
    assets, blob = [], bytearray()
    for name, data in sorted(files.items()):
        assets.append(dict(filename=name, offset=len(blob), size=len(data), sha256=m.sha(data)))
        blob.extend(data)
    (out / 'recipes.bin').write_bytes(blob)
    (out / 'profile.bin').write_bytes(profile)
    manifest = dict(schema=1, profile=dict(filename='profile.bin', size=len(profile), sha256=m.sha(profile)),
                    pack=dict(filename='recipes.bin', size=len(blob), sha256=m.sha(blob)), assets=assets)
    (out / 'manifest.json').write_text(json.dumps(manifest, separators=(',', ':')), encoding='utf-8')
    (out / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    print('assets', len(assets), 'bytes', len(blob), 'sha256', m.sha(blob))


def cmd_delta(a):
    base_files, profile = m.read_pack(a.base)
    merged = m.Merged(min(len(d) for n, d in base_files.items() if n.startswith('g_')))
    merged.add_lineage('base', base_files, True)
    base_keys = set(merged.keys)
    library_sha = None
    if a.lineage_library:
        library_files, _ = m.read_pack(a.lineage_library)
        library_ids = library_index_map(library_files)
        library_sha = m.sha((a.lineage_library / 'manifest.json').read_bytes())
        merged.set_library(library_files)
    since_keys = read_key_names(a.since, a.generation) if a.since else {}
    per_run = {}
    for lineage in a.lineage:
        lineage = lineage.resolve()
        prof = lineage / 'profile.bin'
        if not prof.is_file() or prof.read_bytes() != profile:
            per_run[str(lineage)] = 'skipped: profile.bin differs from the base'
            continue
        library_ok = False
        stamp = lineage / 'library-used.txt'
        if library_sha and stamp.is_file():
            shas = {line.split()[0] for line in stamp.read_text(encoding='utf-8', errors='replace').splitlines()
                    if line.strip()}
            library_ok = shas == {library_sha}
        files, n_keys = read_lineage_delta(lineage, since_keys, a.generation)
        unmarked = None
        if a.lineage_library and not a.keep_unmarked:
            files, unmarked = drop_unmarked_library_stages(lineage, files, library_ids, base_files)
        before = set(merged.keys)
        merged.add_lineage(str(lineage), files, False, library_ok)
        added = [k for k in merged.keys if k not in before and k not in base_keys]
        per_run[str(lineage)] = dict(new_key_files=n_keys, library_stamp_ok=library_ok,
                                     new_unique_pipelines=len(added), unmarked_filter=unmarked)
    delta_keys = [k for k, kind in merged.keys.items() if kind == 'g' and k not in base_keys]
    used = set()
    for k in delta_keys:
        used.update(stages_of_key(k))
    out_files = {}
    for k in delta_keys:
        out_files[f'g_0x{int(m.sha(k)[:16], 16):016x}.key'] = k
    stages_found = 0
    for program, perms in merged.perms.items():
        for index, perm in enumerate(perms):
            if perm is None:
                continue
            identity = m.hash_combine(program, index)
            if identity not in used:
                continue
            version, body, spv = perm
            out_files[f'0x{identity:016x}.meta'] = (
                struct.pack('<IIQQ', version, m.BINARY_VERSION, identity, index) + body)
            out_files[f'0x{program:016x}_{index}.spv'] = spv
            stages_found += 1
    summary = dict(new_pipelines=len(delta_keys), stages=stages_found, stages_used=len(used),
                   stages_missing=len(used) - stages_found, runs=per_run)
    print(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in merged.stats.items() if k != 'base'}, indent=2))
    if a.dry_run:
        return 0
    assert a.output, '--output required'
    assert stages_found == len(used), 'a delta key uses a stage the delta does not hold'
    selection = dict(schema='iss.harvest-delta.v1', base=str(a.base.resolve()),
                     base_manifest_sha256=m.sha((a.base / 'manifest.json').read_bytes()),
                     lineage_library=str(a.lineage_library.resolve()) if a.lineage_library else None,
                     since=str(a.since.resolve()) if a.since else None, summary=summary,
                     per_source=merged.stats)
    write_pack(experimental_output(a.output), out_files, profile, selection)
    return 0


def read_attribs(path):
    entries = {}
    if not path.is_file():
        return entries
    data = path.read_bytes()
    if len(data) < 12 or data[:8] != b'ISSATR01':
        raise SystemExit(f'{path}: not an ISSATR01 attribute table')
    (count,) = struct.unpack_from('<I', data, 8)
    at = 12
    for _ in range(count):
        if at + 9 > len(data):
            break
        (h,) = struct.unpack_from('<Q', data, at)
        n = data[at + 8]
        entries[h] = data[at + 9:at + 9 + n]
        at += 9 + n
    return entries


def write_attribs(path, entries):
    out = bytearray(b'ISSATR01') + struct.pack('<I', len(entries))
    for h in sorted(entries):
        v = entries[h]
        out += struct.pack('<QB', h, len(v)) + v
    path.write_bytes(bytes(out))


def cmd_union(a):
    base_files, profile = m.read_pack(a.recipes)
    add_files, add_profile = m.read_pack(a.add)
    if add_profile != profile:
        raise SystemExit('the two packs have different profile.bin: they were made for other shader profiles')
    out = dict(base_files)
    keys = {b for n, b in base_files.items() if n.endswith('.key')}
    stats = dict(keys_added=0, keys_shared=0, metas_added=0, metas_shared=0, other_added=0)
    clashes = []
    for name, data in sorted(add_files.items()):
        if name.endswith('.key'):
            if data in keys:
                stats['keys_shared'] += 1
                continue
            keys.add(data)
            new_name = name
            while new_name in out:  # another key with the same name: name it by its own bytes
                new_name = f'g_0x{int(hashlib.sha256(data + new_name.encode()).hexdigest()[:16], 16):016x}.key'
            out[new_name] = data
            stats['keys_added'] += 1
        elif name.endswith('.meta'):
            if name in out:
                if out[name] != data:
                    clashes.append(name)
                else:
                    stats['metas_shared'] += 1
                continue
            out[name] = data
            stats['metas_added'] += 1
        elif name not in out:
            out[name] = data
            stats['other_added'] += 1
    if clashes:
        raise SystemExit(f'{len(clashes)} stage metas have the same name and other bytes '
                         f'(first: {clashes[0]}): not merged')
    attribs = read_attribs(a.recipes / 'attribs.bin')
    added_attribs = read_attribs(a.add / 'attribs.bin')
    attrib_clashes = 0
    for h, v in added_attribs.items():
        if h in attribs and attribs[h] != v:
            attrib_clashes += 1
            continue
        attribs[h] = v
    stats['attribs'] = len(attribs)
    stats['attrib_clashes_kept_release'] = attrib_clashes
    print(json.dumps(stats, indent=2))
    if a.dry_run:
        return 0
    dst = experimental_output(a.output)
    selection = dict(schema='iss.harvest-union.v1', recipes=str(a.recipes.resolve()),
                     recipes_manifest_sha256=m.sha((a.recipes / 'manifest.json').read_bytes()),
                     add=str(a.add.resolve()), add_manifest_sha256=m.sha((a.add / 'manifest.json').read_bytes()),
                     stats=stats)
    write_pack(dst, out, profile, selection)
    if attribs:
        write_attribs(dst / 'attribs.bin', attribs)
    print(f'recipes: {sum(n.endswith(".key") for n in out)} graphics pipelines, '
          f'{sum(n.endswith(".meta") for n in out)} stages')
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('delta', help='the new pipelines of some runs, as a small library')
    d.add_argument('--base', type=Path, default=ROOT / 'out/experimental/20261114-etapa2/library-v4',
                   help='a library WITH SPIR-V holding the release recipes identically (library-v4)')
    d.add_argument('--lineage-library', type=Path, help="the release's recipes the runs used")
    d.add_argument('--since', type=Path, help='the cache the runs were copied from (CUSA00004 folder)')
    d.add_argument('--lineage', type=Path, action='append', default=[], help='a run cache (CUSA00004 folder)')
    d.add_argument('--generation', type=int, default=0, choices=(0, 1, 2))
    d.add_argument('--output', type=Path)
    d.add_argument('--dry-run', action='store_true')
    d.add_argument('--keep-unmarked', action='store_true',
                   help='keep unmarked cache stages of library programs (the old behaviour: they can be '
                        'index-collided and crash the driver; see drop_unmarked_library_stages)')
    u = sub.add_parser('union', help='release recipes + delta recipes in one recipe pack')
    u.add_argument('--recipes', type=Path, required=True)
    u.add_argument('--add', type=Path, required=True)
    u.add_argument('--output', type=Path)
    u.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    return cmd_delta(a) if a.cmd == 'delta' else cmd_union(a)


if __name__ == '__main__':
    sys.exit(main())
