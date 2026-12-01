"""Task 6: code/evaluate.py (M5 evaluation script) on synthetic sets, always with --quick and a tmp --out.
The tests never write into P1/results."""
import copy
import getpass
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import evaluate
from stitch import load, save
from synth import make_chain

P1 = Path(__file__).resolve().parent.parent
CODE = P1 / 'code'
RESULTS = P1 / 'results'
SECTIONS = ('blend_ablation', 'gain_ablation', 'runtime', 'failure_cases', 'cv2_reference')
MODES = ('overwrite', 'feather', 'pyramid')
STAGES = ('harris', 'descriptors', 'matching', 'ransac', 'warp', 'blend')
FIGURES = ('eval_blend.png', 'eval_gain.png', 'eval_runtime.png', 'eval_failures.png', 'eval_cv2.png')


def run_cli(*args):
    return subprocess.run([sys.executable, str(CODE / 'evaluate.py'), *map(str, args)],
                          capture_output=True, text=True)


def snapshot(d):
    return sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in d.iterdir()) if d.is_dir() else None


def strict_load(path):
    def bad(token):
        raise ValueError('non-strict JSON constant: %s' % token)
    return json.loads(Path(path).read_text(), parse_constant=bad)


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    before = snapshot(RESULTS)
    out = []
    for k in range(2):
        d = tmp_path_factory.mktemp('eval%d' % k)
        r = run_cli('--quick', '--out', d)
        out.append((d, r))
    return {'dirs': out, 'results_before': before}


@pytest.fixture(scope='module')
def data(runs):
    d, r = runs['dirs'][0]
    assert r.returncode == 0, r.stderr
    return strict_load(d / 'eval_metrics.json')


# --- CLI, files, JSON --------------------------------------------------------------------------

def test_quick_run_succeeds_and_prints_no_failure(runs):
    for _, r in runs['dirs']:
        assert r.returncode == 0, r.stderr
        assert 'FAILED' not in r.stdout + r.stderr


def test_json_is_strict_and_has_the_five_sections(data):
    for s in SECTIONS:
        assert s in data and data[s], s
    assert data['config']['quick'] is True and data['config']['seeds'] == 1


def test_only_the_json_and_at_most_five_eval_figures_are_written(runs):
    d, _ = runs['dirs'][0]
    names = sorted(p.name for p in d.iterdir())
    assert 'eval_metrics.json' in names
    pngs = [n for n in names if n != 'eval_metrics.json']
    assert 1 <= len(pngs) <= 5
    assert all(n.startswith('eval_') and n.endswith('.png') for n in pngs)
    for n in FIGURES:
        assert (d / n).is_file() and (d / n).stat().st_size > 2000, n


def test_tests_do_not_write_into_p1_results(runs, data):
    assert snapshot(RESULTS) == runs['results_before']


def test_numbers_are_deterministic_apart_from_runtime(runs):
    a, b = (strict_load(d / 'eval_metrics.json') for d, _ in runs['dirs'])
    for x in (a, b):
        for s in x['runtime']['sets'].values():
            s.pop('stages_s')
            s.pop('blend_by_mode_s')
    assert a == b


def test_machine_has_only_processor_and_python_version(data):
    assert set(data['machine']) == {'processor', 'python'}
    assert data['machine']['python'] == platform.python_version()
    text = json.dumps(data)
    for private in {platform.node(), getpass.getuser(), str(Path.home())} - {''}:
        assert private not in text


# --- sections ----------------------------------------------------------------------------------

def test_blend_ablation_reports_seam_step_and_misalignment_per_mode(data):
    sets = data['blend_ablation']['sets']
    assert set(sets) == set(data['config']['sets'])
    for name, s in sets.items():
        assert s['kind'] == 'synthetic'
        assert len(s['seeds']) == data['config']['seeds']
        for m in MODES:
            for key in ('seam_step_gain_off', 'seam_step_gain_on'):
                v = s['summary'][m][key]
                assert 0 <= v['median'] <= v['max'] < 1
        assert s['summary']['overlap_misalignment_px']['max'] >= 0


def test_blends_hide_the_gain_step_better_than_overwrite(data):
    for s in data['blend_ablation']['sets'].values():
        off = {m: s['summary'][m]['seam_step_gain_off']['median'] for m in MODES}
        assert off['feather'] < off['overwrite']
        assert off['pyramid'] < off['overwrite']


def test_gain_compensation_reduces_the_seam_step(data):
    for name, s in data['gain_ablation']['sets'].items():
        assert s['kind'] == 'synthetic'
        assert {float(g) for g in s['summary']} == {1.15, 1.2, 1.3}
        for g, v in s['summary'].items():
            assert v['seam_step_gain_on']['median'] < v['seam_step_gain_off']['median'], (name, g)


def test_runtime_has_every_stage_image_sizes_and_median_of_three(data):
    for name, s in data['runtime']['sets'].items():
        assert s['runs'] == 3
        assert len(s['image_shape']) == 2 and len(s['canvas']) == 2 and s['n_images'] == 3
        assert set(s['stages_s']) == set(STAGES)
        assert all(isinstance(t, float) and t > 0 for t in s['stages_s'].values())
        assert set(s['blend_by_mode_s']) == set(MODES)


def test_failure_cases_record_the_pipeline_reason(data):
    cases = data['failure_cases']
    assert set(cases) == {'flat', 'blurred', 'rotation_15deg', 'too_small'}
    for name in ('flat', 'too_small'):
        assert cases[name]['status'] == 'failed'
        assert 'too few corners' in cases[name]['reason']
        assert cases[name]['reason'].startswith('pair (0, 1) failed: ')
    for name, c in cases.items():
        assert c['status'] in ('failed', 'ok')
        if c['status'] == 'failed':
            assert isinstance(c['reason'], str) and c['reason']
        else:
            assert c['reason'] is None and c['inliers'] >= 12


def test_cv2_reference_records_a_status_per_set_and_mode(data):
    ref = data['cv2_reference']
    assert isinstance(ref['cv2_version'], str)
    assert set(ref['sets']) == set(data['config']['sets'])
    for s in ref['sets'].values():
        assert len(s['ours_size']) == 2
        for mode in ('panorama', 'scans'):
            r = s['modes'][mode]
            assert isinstance(r['status_code'], int) and isinstance(r['status'], str)
            if r['status_code'] == 0:
                assert len(r['size']) == 2 and min(r['size']) > 0
            else:
                assert r['size'] is None


# --- CLI behaviour -----------------------------------------------------------------------------

def test_default_out_is_p1_results():
    assert Path(evaluate.parse_args([]).out) == RESULTS
    assert evaluate.parse_args([]).seeds >= 1


def test_unknown_set_fails_cleanly_and_writes_nothing(tmp_path):
    out = tmp_path / 'o'
    r = run_cli('--quick', '--sets', 'no_such_set', '--out', out)
    assert r.returncode == 1 and r.stdout == ''
    assert r.stderr.startswith('FAILED: ') and 'no_such_set' in r.stderr and len(r.stderr.strip().splitlines()) == 1
    assert not out.exists() or not any(out.iterdir())


@pytest.mark.parametrize('seeds', ['0', '-2'])
def test_nonpositive_seeds_fail_cleanly(tmp_path, seeds):
    r = run_cli('--quick', '--seeds', seeds, '--out', tmp_path / 'o')
    assert r.returncode == 1 and r.stderr.startswith('FAILED: ') and not (tmp_path / 'o').exists()


def test_clean_turns_nan_inf_and_numpy_into_strict_json():
    x = {'a': float('nan'), 'b': np.float64('inf'), 'c': np.int64(3), 'd': [np.array([1.5, np.nan])],
         'e': (1, np.bool_(True)), 'f': 'text'}
    c = evaluate.clean(x)
    assert c == {'a': None, 'b': None, 'c': 3, 'd': [[1.5, None]], 'e': [1, True], 'f': 'text'}
    json.dumps(c, allow_nan=False)


# --- real set directory ------------------------------------------------------------------------

@pytest.fixture(scope='module')
def real_set(tmp_path_factory):
    root = tmp_path_factory.mktemp('data')
    base = load(P1 / 'data' / 'base' / 'sea.jpg', width=0)
    imgs, _ = make_chain(base, 3, size=(240, 320), overlap=0.4, gain=1.1, seed=3)
    (root / 'myset').mkdir()
    for i, im in enumerate(imgs):
        save(root / 'myset' / ('%02d.png' % i), im)
    (root / 'onlyone').mkdir()
    save(root / 'onlyone' / 'a.png', imgs[0])
    (root / 'empty').mkdir()
    out = tmp_path_factory.mktemp('real_out')
    r = run_cli('--quick', '--sets', 'myset', '--data', root, '--out', out)
    return root, out, r


def test_real_set_runs_with_ground_truth_free_metrics_only(real_set):
    root, out, r = real_set
    assert r.returncode == 0, r.stderr
    d = strict_load(out / 'eval_metrics.json')
    assert d['config']['sets'] == ['myset']
    b = d['blend_ablation']['sets']['myset']
    assert b['kind'] == 'real' and b['status'] == 'ok'
    assert b['seam_step'] is None and 'ground truth' in b['note']
    assert len(b['pairs']) == 2 and all(p['inliers'] >= 12 for p in b['pairs'])
    g = d['gain_ablation']['sets']['myset']
    assert g['kind'] == 'real' and len(g['gains_on']) == 3 and g['summary'] is None
    rt = d['runtime']['sets']['myset']
    assert set(rt['stages_s']) == set(STAGES) and rt['n_images'] == 3
    assert d['cv2_reference']['sets']['myset']['modes']['panorama']['status'] in evaluate.CV2_STATUS.values()
    assert 'corner_err' not in json.dumps(d['blend_ablation']['sets']['myset'])


@pytest.mark.parametrize('name, msg', [('onlyone', 'at least 2'), ('empty', 'at least 2'), ('missing', 'no such set')])
def test_bad_real_set_directories_fail_cleanly(real_set, tmp_path, name, msg):
    root, _, _ = real_set
    r = run_cli('--quick', '--sets', name, '--data', root, '--out', tmp_path / 'o')
    assert r.returncode == 1 and r.stdout == ''
    assert r.stderr.startswith('FAILED: ') and msg in r.stderr and name in r.stderr
    assert not (tmp_path / 'o').exists()


def test_set_names_cannot_escape_the_data_directory(real_set, tmp_path):
    root, _, _ = real_set
    r = run_cli('--quick', '--sets', '../myset', '--data', root / 'empty', '--out', tmp_path / 'o')
    assert r.returncode == 1 and r.stderr.startswith('FAILED: ')


def test_cv2_reference_is_repeatable_within_one_process():
    base = load(P1 / 'data' / 'base' / 'sea.jpg', width=0)
    imgs, _ = make_chain(base, 3, size=(240, 320), overlap=0.4, seed=0)
    for mode in (evaluate.cv2.Stitcher_PANORAMA, evaluate.cv2.Stitcher_SCANS):
        runs = [evaluate.cv2_stitch(imgs, mode) for _ in range(4)]
        assert len({(c, s, None if p is None else p.shape) for c, s, p in runs}) == 1
