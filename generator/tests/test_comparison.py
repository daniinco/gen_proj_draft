"""Tiny offline checks; all ratings below are synthetic test fixtures."""
import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import time

import pytest
from pypdf import PdfReader

from budget import parse_deadline, supervise, without_deadline
from common import load_config, read_json, sha256
from comparison import (initialize_comparison, load_comparison_selection, load_grid,
                        run_comparison, refit_comparison, select_comparison, final_comparison, report_comparison)
from data import prepare
from study import load_study
from test_diffusion import tiny_model, tiny_config
from test_study import settings, dummy_ratings
from test_workflow import crops_fixture, templates_fixture


def test_default_grid_and_strict_variant_config(tmp_path):
    root = Path(__file__).resolve().parents[1]
    grid = load_grid(root / 'comparison.yaml')
    assert len(grid['variants']) * len(grid['ranks']) * len(grid['learning_rates']) == 12
    config = load_config(root / 'config.yaml')
    assert config['train']['variant'] == 'lora'
    bad = tmp_path / 'bad.yaml'
    import yaml
    config['train']['variant'] = 'rslora'
    bad.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='variant'):
        load_config(bad)


def test_watchdog_cancels_worker_and_rejects_naive_time(tmp_path):
    with pytest.raises(ValueError, match='timezone'):
        parse_deadline('2026-12-13T10:30:00')
    assert without_deadline(['train', '--deadline=x', '--device', 'cpu']) == ['train', '--device', 'cpu']
    assert without_deadline(['train', '--deadline', 'x']) == ['train']
    deadline = (datetime.now(timezone.utc) + timedelta(seconds=.5)).isoformat()
    marker = tmp_path / 'should-not-exist'
    code = 'import signal,time,pathlib; signal.signal(signal.SIGINT,signal.SIG_IGN); time.sleep(20); pathlib.Path(' + repr(str(marker)) + ').touch()'
    start = time.monotonic()
    assert supervise([sys.executable, '-c', code], deadline, grace_seconds=.1) == 124
    assert time.monotonic() - start < 3
    assert not marker.exists()
    with pytest.raises(ValueError, match='passed'):
        supervise([sys.executable, '-c', code], '2000-01-01T00:00:00+00:00')


@pytest.mark.parametrize('observers', [1, 2])
def test_full_comparison_selects_on_dev_and_reports_all_methods(tmp_path, tiny_model, observers):
    config = tiny_config(tiny_model)
    config['train'].update(conv_rank=1, conv_alpha=1)
    crops, splits = crops_fixture(tmp_path)
    prepared = tmp_path / 'prepared'
    prepare(crops, splits, prepared, config['caption'])
    templates = templates_fixture(tmp_path / 'templates')
    grid = dict(variants=['lora', 'dora', 'locon'], ranks=[2, 4], learning_rates=[.001, .002],
                screen_steps=1, conv_rank=1, conv_alpha=1)
    root = tmp_path / 'comparison'
    plan = initialize_comparison(prepared, templates, root, config, settings(), grid)
    assert len(plan['candidates']) == 12
    assert plan['max_optimizer_steps'] == 30
    assert initialize_comparison(prepared, templates, root, config, settings(), grid) == plan
    changed = copy.deepcopy(grid); changed['ranks'] = [2]
    with pytest.raises(ValueError, match='Frozen'):
        initialize_comparison(prepared, templates, root, config, settings(), changed)
    with pytest.raises(FileNotFoundError):
        final_comparison(root, 'cpu')
    result = run_comparison(root, 'cpu')
    assert result['status'] == 'awaiting_independent_ratings'
    screening = read_json(root / 'screening.json')
    hashes = [sha256(p) for p in sorted((root / 'screening').glob('*/adapter/pytorch_lora_weights.safetensors'))]
    run_comparison(root, 'cpu')
    assert hashes == [sha256(p) for p in sorted((root / 'screening').glob('*/adapter/pytorch_lora_weights.safetensors'))]
    assert len(screening['rows']) == 12
    refit = refit_comparison(root, 'cpu')
    assert refit['status'] == 'all_adapters_trained_awaiting_selection'
    assert not (root / 'selection.json').exists()
    assert not list((root / 'studies').glob('*/final/h1'))
    assert refit_comparison(root, 'cpu') == refit
    first_folds = None
    for variant in grid['variants']:
        winner = screening['winners'][variant]
        assert winner['validation_mse'] == min(r['validation_mse'] for r in screening['rows'] if r['variant'] == variant)
        study = load_study(root / 'studies' / variant)
        assert study['input']['config']['train']['variant'] == variant
        assert study['input']['config']['train']['rank'] == winner['rank']
        assert study['input']['config']['train']['alpha'] == winner['rank']
        folds = study['datasets']
        assert first_folds is None or folds == first_folds
        first_folds = folds
        if observers == 2:
            for trial in study['trials']:
                dummy_ratings(root / 'studies' / variant / 'trials' / trial['id'], d_usable=variant == 'dora')
    expected_winner = 'dora'
    if observers == 1:
        import zipfile
        from review import build, import_ratings
        from await_review import capture_submission, run_worker
        from types import SimpleNamespace
        from h1 import CRITERIA, RATING_FIELDS
        from common import write_csv
        review = tmp_path / 'volunteer'
        built = build(root, review)
        assert 0 < built['unique_images'] < built['total_occurrences']
        assert build(root, review) == built
        with zipfile.ZipFile(built['archive']) as archive:
            assert 'index.html' in archive.namelist()
            assert all('private' not in name for name in archive.namelist())
        key = read_json(review / 'private/key.json')
        ratings = tmp_path / 'human.csv'
        samples = sorted({r['review_id'] for r in key})
        rows = [dict(sample_id=s, **{c: 1 for c in CRITERIA}, notes='fixture') for s in samples]
        write_csv(ratings, rows[:-1], RATING_FIELDS)
        with pytest.raises(ValueError, match='exactly'):
            import_ratings(root, review, ratings)
        write_csv(ratings, rows, RATING_FIELDS)
        inbox = tmp_path / 'inbox'
        inbox.mkdir()
        write_csv(inbox / 'ratings.csv', rows[:-1], RATING_FIELDS)
        with pytest.raises(ValueError, match='exactly'):
            capture_submission(root, review, inbox)
        write_csv(inbox / 'ratings.csv', rows, RATING_FIELDS)
        assert run_worker(SimpleNamespace(comparison=root, review=review, inbox=inbox,
            device='cpu', deadline=(datetime.now(timezone.utc)+timedelta(minutes=2)).isoformat(),
            poll_seconds=.01)) == 0
        assert (inbox / 'ACCEPTED.txt').exists() and (inbox / 'FINISHED.txt').exists()
        assert read_json(inbox / 'processing_status.json')['status'] == 'complete'
        expected_winner = 'lora'  # All good: apply the declared tie break.
    selection = select_comparison(root)
    assert selection['winner'] == expected_winner
    assert select_comparison(root) == selection
    with pytest.raises(ValueError, match='locked'):
        run_comparison(root, 'cpu')
    handoff = final_comparison(root, 'cpu')
    assert handoff['variant'] == expected_winner
    for row in refit['variants']:
        assert sha256(root / f"studies/{row['variant']}/final/training/adapter/pytorch_lora_weights.safetensors") == row['adapter_sha256']
    assert (root / handoff['D']).is_dir()
    assert final_comparison(root, 'cpu') == handoff
    for variant in grid['variants']:
        for seed in settings()['final_generation_seeds']:
            # A different method looks better on H1: this must not change the H2 choice.
            dummy_ratings(root / f'studies/{variant}/final/h1/seed_{seed}', d_usable=variant == 'locon')
    output = tmp_path / 'report'
    report_comparison(root, output, pdf=True)
    assert read_json(root / 'selection.json')['winner'] == expected_winner
    result = read_json(output / 'adapter_comparison.json')
    assert len(result['variants']) == 3
    assert len(result['paired_differences']) == 2
    assert read_json(output / 'summary.json')['status'] == 'complete'
    assert len(PdfReader(output / 'report.pdf').pages) >= 5
    text = '\n'.join(p.extract_text() for p in PdfReader(output / 'report.pdf').pages)
    assert 'LoCon' in text and 'dora' in text
    if observers == 1:
        assert 'один человек' in text
        from h1 import report
        h1 = root / 'studies/lora/final/h1' / f"seed_{settings()['final_generation_seeds'][0]}"
        with pytest.raises(ValueError, match='only for development'):
            report(h1 / 'pack', h1 / 'report/rater_1.csv', None, tmp_path / 'invalid-h1')
        with pytest.raises(ValueError, match='one rater'):
            report(h1 / 'pack', h1 / 'report/rater_1.csv', h1 / 'report/rater_2.csv',
                   tmp_path / 'invalid-assistant', assessor='assistant')
        import shutil
        for variant in grid['variants']:
            for seed in settings()['final_generation_seeds']:
                h1 = root / f'studies/{variant}/final/h1/seed_{seed}'
                ratings = tmp_path / f'assistant_fixture_{variant}_{seed}.csv'
                shutil.copy2(h1 / 'report/rater_1.csv', ratings)
                shutil.rmtree(h1 / 'report')
                result = report(h1 / 'pack', ratings, None, h1 / 'report', assessor='assistant')
                assert result['evaluation'] == 'single_assistant_h1' and result['agreement'] is None
                assert not (h1 / 'report/rater_2.csv').exists()
        assistant_output = tmp_path / 'assistant-report'
        report_comparison(root, assistant_output, pdf=True)
        text = '\n'.join(p.extract_text() for p in PdfReader(assistant_output / 'report.pdf').pages)
        assert 'AI-ассистент' in text and 'не независимая человеческая оценка' in text
        assert read_json(root / 'selection.json')['winner'] == expected_winner
    evidence = next(iter(screening['evidence']))
    with (root / evidence).open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='Screening evidence'):
        load_comparison_selection(root)


def test_resume_before_first_checkpoint_restarts_from_fixed_seed(tmp_path, tiny_model):
    import shutil
    import torch
    from safetensors.torch import load_file
    from training import train
    config = tiny_config(tiny_model)
    crops, splits = crops_fixture(tmp_path)
    prepare(crops, splits, tmp_path / 'data', config['caption'])
    train(tmp_path / 'data', tmp_path / 'complete', config, 'cpu')
    interrupted = tmp_path / 'interrupted'
    interrupted.mkdir()
    shutil.copyfile(tmp_path / 'complete/protocol.json', interrupted / 'protocol.json')
    train(tmp_path / 'data', interrupted, config, 'cpu', resume=True)
    first = load_file(tmp_path / 'complete/adapter/pytorch_lora_weights.safetensors')
    second = load_file(interrupted / 'adapter/pytorch_lora_weights.safetensors')
    assert first.keys() == second.keys()
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_waiter_deadline_does_not_start_generation(tmp_path):
    from await_review import run_worker
    from types import SimpleNamespace
    inbox = tmp_path / 'inbox'
    args = SimpleNamespace(comparison=tmp_path / 'comparison', review=tmp_path / 'review',
                           inbox=inbox, device='cpu', deadline='2000-01-01T00:00:00+00:00', poll_seconds=.01)
    assert run_worker(args) == 124
    assert read_json(inbox / 'processing_status.json')['status'] == 'deadline_reached'
