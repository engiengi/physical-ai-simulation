"""Verified episode recovery and quota scheduling; no teacher-control changes."""
from pathlib import Path

from g1_course_common import ROOT, read, digest

VARIANTS = ('normal', 'open_cut_top')
SIZES = ('198', '200', '202')


def verified_prior_episodes(collections, teacher_hashes=None, root=ROOT):
    """A failed batch may contain complete episodes; preserve its failed status.

    Only individually complete, hash-verified, physically successful and
    quality-passed episodes are carried forward. Partial active runs are absent
    from status.results and cannot enter this list.
    """
    root = Path(root).resolve()
    rows, seen, sources = [], set(), []
    for collection in collections:
        collection = Path(collection).resolve()
        collection.relative_to(root / 'outputs')
        state, protocol = read(collection/'status.json'), read(collection/'protocol.json')
        if state['status'] not in ('completed', 'failed', 'interrupted'):
            raise ValueError('Cannot recover a running collection')
        if protocol.get('phase') != 'collect' or protocol.get('mimic_api_used') is not False:
            raise ValueError('Fresh collection provenance required')
        for name, expected in (teacher_hashes or {}).items():
            # The launch/recovery wrapper may be repaired. The teacher, quality
            # gates and geometric contract must remain the reviewed versions.
            if name.startswith(('factory/', 'experiments/')) or name == 'scripts/g1_course_quality.py':
                if protocol['source_sha256'].get(name) != expected:
                    raise ValueError('Different teacher/quality contract: '+name)
        for item in state['results']:
            if not item['quality_screen_passed']:
                continue
            folder = (root/item['source_run']).resolve()
            folder.relative_to(collection/'runs')
            report = read(folder/'quality_report.json')
            if report != item:
                raise ValueError('Episode quality report and batch index disagree')
            if (not item['physical_success'] or item['quality_flags']
                    or not read(folder/'trial_000/result.json')['success']):
                raise ValueError('Incomplete/failed episode cannot be recovered')
            sha = digest(folder/'trial_000/trajectory.npz')
            if sha != item['trajectory_sha256']:
                raise ValueError('Recovered trajectory changed')
            if sha in seen:
                raise ValueError('Duplicated physical trajectory')
            seen.add(sha)
            rows.append(item)
        sources.append(dict(path=str(collection.relative_to(root)), original_status=state['status'],
                            status_sha256=digest(collection/'status.json'),
                            protocol_sha256=digest(collection/'protocol.json')))
    counts = {v: sum(r['case']['variant'] == v for r in rows) for v in VARIANTS}
    sizes = {v: dict.fromkeys(SIZES, 0) for v in VARIANTS}
    for row in rows:
        variant = row['case']['variant']
        key = str(round(row['case']['carton_size_m'][0]*1000))
        if key not in SIZES:
            raise ValueError('Unexpected recovered carton size')
        sizes[variant][key] += 1
    return dict(rows=rows, by_variant=counts, by_variant_size=sizes, sources=sources)


def choose_next_case(pending, counts, sizes):
    """Prefer missing size coverage, then the type with fewer accepted demos."""
    candidates = []
    for index, case in enumerate(pending):
        variant = case['variant']
        size = str(round(case['carton_size_m'][0]*1000))
        missing_size = max(0, 8-sizes[variant][size])
        missing_type = max(0, 40-counts[variant])
        if missing_size or missing_type:
            candidates.append(((bool(missing_size), missing_size, missing_type, -index), index))
    return max(candidates)[1] if candidates else None


def startup_graphics_crash(log_text, has_physical_records):
    """Retry only an identified graphics startup crash, never a failed rollout."""
    return (not has_physical_records and 'Segmentation fault' in log_text
            and ('libnvidia-eglcore.so' in log_text or 'libcarb.graphics-vulkan.plugin.so' in log_text))
