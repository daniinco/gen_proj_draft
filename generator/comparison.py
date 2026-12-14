"""Screen adapter recipes, reuse grouped studies, and compare held-out H1 results."""
from __future__ import annotations

import copy
import itertools
import math
from pathlib import Path

import yaml

from common import fingerprint, lock, read_csv, read_json, sha256, write_csv, write_json
from study import (execution_config, initialize, load_selection, load_study,
                   refit_config, run_development, run_final, select, verified_training)
from training import train

VARIANTS = ('lora', 'dora', 'locon')


def load_grid(path):
    return validate_grid(yaml.safe_load(Path(path).read_text()))


def validate_grid(grid):
    fields = {'variants', 'ranks', 'learning_rates', 'screen_steps', 'conv_rank', 'conv_alpha'}
    if not isinstance(grid, dict) or set(grid) != fields:
        raise ValueError('Invalid comparison grid fields')
    for key in ('variants', 'ranks', 'learning_rates'):
        values = grid[key]
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f'Invalid grid {key}')
    if set(grid['variants']) - set(VARIANTS) or 'lora' not in grid['variants']:
        raise ValueError('Use lora as baseline and only supported variants')
    for value in [*grid['ranks'], grid['screen_steps'], grid['conv_rank'], grid['conv_alpha']]:
        if type(value) is not int or value < 1:
            raise ValueError('Ranks and screening steps must be positive integers')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in grid['learning_rates']):
        raise ValueError('Learning rates must be finite and positive')
    return grid


def freeze(path, value):
    value = {**value, 'sha256': fingerprint(value)}
    if path.exists() and read_json(path) != value:
        raise ValueError(f'Frozen comparison changed: {path.name}')
    write_json(path, value)
    return value


def verified_json(path):
    value = read_json(path)
    if value['sha256'] != fingerprint({k: v for k, v in value.items() if k != 'sha256'}):
        raise ValueError(f'Comparison manifest changed: {path.name}')
    return value


def initialize_comparison(data, templates, output, config, settings, grid, template_root=None):
    output = Path(output).resolve()
    grid = validate_grid(grid)
    if grid['screen_steps'] > config['train']['max_steps']:
        raise ValueError('Screening budget exceeds the main training budget')
    with lock(output):
        shared = initialize(data, templates, output / 'shared', config, settings, template_root)
        candidates = []
        for variant, rank, rate in itertools.product(grid['variants'], grid['ranks'], grid['learning_rates']):
            candidates.append(dict(id=f'{variant}_r{rank}_lr{format(rate, ".8g")}',
                                   variant=variant, rank=rank, learning_rate=rate))
        budget = (len(candidates) * grid['screen_steps'] + len(grid['variants']) *
                  (settings['folds'] * len(settings['training_seeds']) + 1) * config['train']['max_steps'])
        return freeze(output / 'comparison.json', dict(
            schema=1, shared_study_sha256=shared['sha256'], grid=grid, candidates=candidates,
            max_optimizer_steps=budget,
            screen_rule='minimum fixed-noise MSE at final screening step on shared fold 0; ties: rank, learning rate, id',
            method_rule='maximum mean dev D usability, then realism; ties: lora, dora, locon',
            limitation='Screening reuses fold 0. Subsequent CV is development, not an unbiased nested-CV performance estimate.'))


def load_comparison(root):
    root = Path(root)
    plan = verified_json(root / 'comparison.json')
    shared = load_study(root / 'shared')
    if shared['sha256'] != plan['shared_study_sha256']:
        raise ValueError('Shared comparison inputs changed')
    return plan, shared


def candidate_config(base, candidate, grid, screening=False):
    config = copy.deepcopy(base)
    config['train'].update(variant=candidate['variant'], rank=candidate['rank'], alpha=candidate['rank'],
                           learning_rate=candidate['learning_rate'], conv_rank=grid['conv_rank'],
                           conv_alpha=grid['conv_alpha'])
    if screening:
        # Exactly one trained checkpoint: no unequal early-stopping advantage in the screen.
        config['train'].update(max_steps=grid['screen_steps'], checkpoint_every=grid['screen_steps'])
    return config


def load_screening(root, plan):
    screen = verified_json(root / 'screening.json')
    if screen['comparison_sha256'] != plan['sha256']:
        raise ValueError('Screening belongs to another comparison')
    for relative, expected in screen['evidence'].items():
        if sha256(root / relative) != expected:
            raise ValueError('Screening evidence changed')
    return screen


def screen_candidates(root, plan, shared, device):
    if (root / 'screening.json').exists():
        return load_screening(root, plan)
    config = execution_config(root / 'shared', shared)
    config['train']['seed'] = shared['input']['settings']['training_seeds'][0]
    rows, evidence = [], {'shared/execution.json': sha256(root / 'shared/execution.json')}
    for candidate in plan['candidates']:
        settings = candidate_config(config, candidate, plan['grid'], screening=True)
        directory = root / 'screening' / candidate['id']
        result = train(root / 'shared/data/fold_00/train', directory, settings, device,
                       resume=(directory / 'protocol.json').exists(),
                       validation_data=root / 'shared/data/fold_00/validation')
        metadata = verified_training(root / 'shared', directory, shared, settings['train'],
                                     shared['datasets']['data/fold_00/train'], shared['datasets']['data/fold_00/validation'])
        loss = metadata['selection']['validation_loss']
        if not math.isfinite(loss) or metadata['step'] != plan['grid']['screen_steps']:
            raise ValueError('Screening needs a finite score at the common final step')
        rows.append({**candidate, 'validation_mse': loss, 'steps': metadata['step'],
                     'seconds': result['training_seconds'], 'trainable_parameters': result['trainable_parameters'],
                     'peak_cuda_memory_bytes': result['peak_cuda_memory_bytes']})
        for name in ('adapter/metadata.json', 'adapter/pytorch_lora_weights.safetensors', 'protocol.json', 'trained.json', 'validation.csv'):
            path = directory / name
            evidence[str(path.relative_to(root))] = sha256(path)
    winners = {}
    for variant in plan['grid']['variants']:
        winners[variant] = min((r for r in rows if r['variant'] == variant),
                               key=lambda r: (r['validation_mse'], r['rank'], r['learning_rate'], r['id']))
    write_csv(root / 'screening.csv', rows, list(rows[0]))
    return freeze(root / 'screening.json', dict(comparison_sha256=plan['sha256'], winners=winners,
                                               rows=rows, base_config=config, evidence=evidence))


def method_study(root, plan, shared, screen, variant):
    config = candidate_config(screen['base_config'], screen['winners'][variant], plan['grid'])
    # The screening seed need not be the seed in the original full configuration.
    config['train']['seed'] = shared['input']['config']['train']['seed']
    directory = root / 'studies' / variant
    study = initialize(root / 'shared/data/full', root / 'shared/templates/final/templates.csv',
                       directory, config, shared['input']['settings'])
    return directory, study


def run_comparison(root, device='cuda:0'):
    root = Path(root).resolve()
    with lock(root):
        plan, shared = load_comparison(root)
        if (root / 'selection.json').exists():
            raise ValueError('Comparison selection is locked; use comparison-final')
        screen = screen_candidates(root, plan, shared, device)
        for variant in plan['grid']['variants']:
            directory, study = method_study(root, plan, shared, screen, variant)
            if (directory / 'selection.json').exists():
                load_selection(directory, study)
            else:
                run_development(directory, device)
    return dict(status='awaiting_independent_ratings', variants=plan['grid']['variants'],
                instruction='Rate studies/<variant>/trials/<id>/pack/blind and run h1-report into each trial/report.')


def select_comparison(root):
    root = Path(root).resolve()
    with lock(root):
        plan, shared = load_comparison(root)
        screen = load_screening(root, plan)
        selected, rows = {}, []
        for variant in plan['grid']['variants']:
            directory, _ = method_study(root, plan, shared, screen, variant)
            choice = select(directory)
            selected[variant] = choice['sha256']
            row = next(r for r in choice['development'] if r['strength'] == choice['strength'])
            rows.append(dict(variant=variant, **row, training_steps=choice['training_steps']))
        winner = min(rows, key=lambda r: (-r['D_usable_mean'], -r['D_realistic_mean'], VARIANTS.index(r['variant'])))
        write_csv(root / 'development.csv', rows, list(rows[0]))
        return freeze(root / 'selection.json', dict(comparison_sha256=plan['sha256'],
            screening_sha256=screen['sha256'], winner=winner['variant'], selections=selected,
            development=rows, rule=plan['method_rule']))


def load_comparison_selection(root):
    plan, shared = load_comparison(root)
    screen = load_screening(root, plan)
    selected = verified_json(root / 'selection.json')
    if selected['comparison_sha256'] != plan['sha256'] or selected['screening_sha256'] != screen['sha256']:
        raise ValueError('Comparison selection provenance changed')
    for variant in plan['grid']['variants']:
        directory, study = method_study(root, plan, shared, screen, variant)
        if load_selection(directory, study)['sha256'] != selected['selections'][variant]:
            raise ValueError('A method selection changed')
    return plan, shared, screen, selected


def refit_comparison(root, device='cuda:0'):
    """Finish all adapter training before ratings; do not generate or inspect H1."""
    root = Path(root).resolve()
    with lock(root):
        plan, shared = load_comparison(root)
        screen = load_screening(root, plan)
        rows = []
        for variant in plan['grid']['variants']:
            directory, study = method_study(root, plan, shared, screen, variant)
            config = refit_config(directory, study)
            output = directory / 'final/training'
            result = train(directory / 'data/full', output, config, device,
                           resume=(output / 'protocol.json').exists())
            verified_training(directory, output, study, config['train'], study['datasets']['data/full'])
            rows.append(dict(variant=variant, training_steps=config['train']['max_steps'],
                             adapter_sha256=result['adapter_sha256']))
        return freeze(root / 'refit.json', dict(comparison_sha256=plan['sha256'],
            screening_sha256=screen['sha256'], status='all_adapters_trained_awaiting_selection', variants=rows))


def final_comparison(root, device='cuda:0'):
    root = Path(root).resolve()
    with lock(root):
        plan, _, _, selected = load_comparison_selection(root)
        # Produce the preselected H2 candidate first; no H1 result is used to pick it.
        order = [selected['winner']] + [v for v in plan['grid']['variants'] if v != selected['winner']]
        for variant in order:
            run_final(root / 'studies' / variant, device)
        prefix = f"studies/{selected['winner']}/final"
        handoff = dict(comparison_selection_sha256=selected['sha256'], variant=selected['winner'],
                       C=f'{prefix}/production/train/C', D=f'{prefix}/production/train/D',
                       adapter=f'{prefix}/training/adapter')
        freeze(root / 'handoff.json', handoff)
    return dict(status='awaiting_final_human_ratings', **handoff)


def report_comparison(root, output, pdf=False):
    import statistics
    from reporting import build_report, report_provenance, write_markdown, write_pdf
    from research_stats import clustered_delta

    root, output = Path(root).resolve(), Path(output).resolve()
    plan, _, screen, selected = load_comparison_selection(root)
    rows, pairs, artifacts = [], {}, {}
    evaluations = set()
    for variant in plan['grid']['variants']:
        directory = root / 'studies' / variant
        target = output / 'variants' / variant
        build_report(directory, target, pdf=pdf)
        summary = read_json(target / 'summary.json')
        evaluations.update(r.get('evaluation', 'two_human_raters') for r in summary['per_seed'])
        chosen = read_json(directory / 'selection.json')
        training = read_json(directory / 'final/training/trained.json')
        winner = screen['winners'][variant]
        rows.append(dict(variant=variant, rank=winner['rank'], learning_rate=winner['learning_rate'],
                         strength=chosen['strength'], training_steps=chosen['training_steps'],
                         trainable_parameters=training['trainable_parameters'],
                         training_seconds=training['training_seconds'], peak_cuda_memory_bytes=training['peak_cuda_memory_bytes'],
                         D_usable=statistics.mean(r['D_usable'] for r in summary['per_seed']),
                         D_realistic=statistics.mean(r['D_realistic'] for r in summary['per_seed']),
                         delta_to_own_C_pp=summary['delta_pp_mean']))
        pairs[variant] = {(r['template_id'], r['generation_seed']): int(r['D'])
                          for r in read_csv(target / 'paired_all_seeds.csv')}
        artifacts[variant] = sha256(target / 'report_provenance.json')
    baseline = pairs['lora']
    differences = []
    for variant, values in pairs.items():
        if values.keys() != baseline.keys():
            raise ValueError('H1 comparisons require identical template IDs and generation seeds')
        if variant != 'lora':
            estimate = clustered_delta([dict(template_id=key[0], C=baseline[key], D=values[key]) for key in values])
            differences.append(dict(variant=variant, baseline='lora', **estimate))
    # Keep the existing team-report interface: summary.json is the preselected H2 candidate's H1.
    build_report(root / 'studies' / selected['winner'], output, pdf=False)
    blocks = [dict(kind='heading', text='Сравнение LoRA, DoRA и LoCon'),
              dict(kind='text', text=('H1 оценил один AI-ассистент, участвовавший в разработке. Это не независимая человеческая оценка. '
                   'Пригодность означает сохранение формы и отсутствие крупных артефактов; она не означает фотореализм.'
                   if evaluations == {'single_assistant_h1'} else
                   'Протоколы оценивания H1: ' + ', '.join(sorted(evaluations)))),
              dict(kind='text', text=f"Короткий отбор: ранги {plan['grid']['ranks']}, learning rates {plan['grid']['learning_rates']}, "
                   f"{plan['grid']['screen_steps']} шагов на кандидат. Alpha attention равна rank; LoCon conv rank/alpha = "
                   f"{plan['grid']['conv_rank']}/{plan['grid']['conv_alpha']}. У всех методов общие данные, folds и seed."),
              dict(kind='text', text='В каждом методе рецепт выбран по fixed-noise MSE на одном общем разбиении. '
                   'Это экономный отбор, не метрика реализма. Последующая CV повторно использует это разбиение; '
                   'её нельзя трактовать как независимую оценку обобщения. Итоговый H1 не участвовал в подборе.'),
              dict(kind='table', rows=[['Метод', 'Rank', 'LR', 'Strength', 'Шаги', 'Параметры']] +
                   [[r[k] for k in ('variant', 'rank', 'learning_rate', 'strength', 'training_steps', 'trainable_parameters')] for r in rows]),
              dict(kind='table', rows=[['Метод', 'H1: пригодность', 'H1: реализм', 'D - свой C, п.п.', 'Обучение, с']] +
                   [[r['variant'], f"{r['D_usable']:.3f}", f"{r['D_realistic']:.3f}", f"{r['delta_to_own_C_pp']:.2f}", f"{r['training_seconds']:.1f}"] for r in rows]),
              dict(kind='text', text=f"Для H2 до просмотра H1 выбран {selected['winner']} по независимым dev-оценкам. "
                   'Методы имеют разные числа параметров. После отдельного подбора strength сравниваются полные рецепты; '
                   'это не изолированное изменение архитектуры при общей strength. Сравнение C/D внутри каждого рецепта остаётся парным.')]
    for row in differences:
        blocks.append(dict(kind='text', text=f"{row['variant']} - LoRA: {row['mean']:.2f} п.п.; "
                           f"95% кластерный bootstrap [{row['ci95'][0]:.2f}, {row['ci95'][1]:.2f}], "
                           f"единица - шаблон ({row['units']}). Интервал описательный, без поправки на множественные сравнения."))
    blocks += read_json(output / 'report_blocks.json')
    write_csv(output / 'adapter_comparison.csv', rows, list(rows[0]))
    write_json(output / 'adapter_comparison.json', dict(selection=selected, screening=screen,
                                                       variants=rows, paired_differences=differences))
    write_json(output / 'report_blocks.json', blocks)
    write_markdown(blocks, output)
    if pdf:
        write_pdf(blocks, output, title='Сравнение адаптеров для генерации российских номеров')
    identity = read_json(output / 'report_provenance.json')
    identity.pop('artifacts', None)
    identity.update(comparison_sha256=plan['sha256'], comparison_selection_sha256=selected['sha256'],
                    method_reports=artifacts, selected_variant=selected['winner'])
    report_provenance(output, identity)
    return dict(status='complete', selected_variant=selected['winner'], markdown=str(output / 'report.md'),
                pdf=str(output / 'report.pdf') if pdf else None)
