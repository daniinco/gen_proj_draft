"""Build the generator chapter from completed, traceable study evidence."""
from __future__ import annotations

import html
import shutil
from pathlib import Path

from common import atomic_bytes, read_csv, read_json, sha256, write_json
from study import load_selection, load_study, summarize_final

REFERENCES = [
    "Ho J., Jain A., Abbeel P. Denoising Diffusion Probabilistic Models. NeurIPS, 2020. https://arxiv.org/abs/2006.11239",
    "Rombach R. et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR, 2022. https://arxiv.org/abs/2112.10752",
    "Hu E. J. et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022. https://arxiv.org/abs/2106.09685",
    "Song J., Meng C., Ermon S. Denoising Diffusion Implicit Models. ICLR, 2021. https://arxiv.org/abs/2010.02502",
    "Liu S.-Y. et al. DoRA: Weight-Decomposed Low-Rank Adaptation. ICML, 2024. https://arxiv.org/abs/2402.09353",
    "Yeh S.-Y. et al. Navigating Text-To-Image Customization: From LyCORIS Fine-Tuning to Model Evaluation. ICLR, 2024. https://openreview.net/forum?id=wfzXa8e783",
]


def figures(root, output, plan, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = output / "figures"
    target.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    paths = []

    def save(fig, name):
        fig.tight_layout()
        path = target / f"{name}.png"
        fig.savefig(path, dpi=180)
        fig.savefig(target / f"{name}.pdf")
        plt.close(fig)
        paths.append(path)

    fig, axis = plt.subplots(figsize=(7, 3.2))
    for training_id in sorted({r["training_id"] for r in plan["trials"]}):
        rows = read_csv(root / "training" / training_id / "validation.csv")
        axis.plot([int(r["step"]) for r in rows], [float(r["noise_mse"]) for r in rows], marker="o", label=training_id)
    axis.set(xlabel="Шаг обучения", ylabel="MSE на отложенных кропах", title="Выбор чекпоинта внутри train")
    axis.legend(fontsize=7)
    axis.grid(alpha=0.25)
    save(fig, "validation")

    rows = read_csv(root / "development_summary.csv")
    fig, axis = plt.subplots(figsize=(7, 3.2))
    axis.bar([str(r["strength"]) for r in rows], [float(r["D_usable_mean"]) for r in rows],
             yerr=[float(r["D_usable_sd"] or 0) for r in rows], capsize=4, color="#2865a8")
    axis.set(xlabel="Сила img2img", ylabel="Доля пригодных D", title="Подбор на dev: среднее и SD по CV-запускам")
    axis.grid(axis="y", alpha=0.25)
    save(fig, "development")

    rows = summary["per_seed"]
    fig, axis = plt.subplots(figsize=(7, 3.2))
    values = [r["delta_pp"] for r in rows]
    axis.errorbar(range(len(rows)), values,
                  yerr=[[v - r["ci_low"] for v, r in zip(values, rows)],
                        [r["ci_high"] - v for v, r in zip(values, rows)]], fmt="o", capsize=5)
    axis.set_xticks(range(len(rows)), [str(r["generation_seed"]) for r in rows])
    axis.axhline(0, color="#555555", linewidth=1)
    axis.set(xlabel="Seed генерации", ylabel="D - C, процентные пункты", title="H1: парные 95% bootstrap-интервалы")
    axis.grid(alpha=0.25)
    save(fig, "h1")

    fig = plt.figure(figsize=(7, 1.5))
    formulas = [r"$z_t=\sqrt{\bar{\alpha}_t}z_0+\sqrt{1-\bar{\alpha}_t}\,\epsilon$",
                r"$\mathcal{L}=\mathbb{E}\left[\|\epsilon-\epsilon_\theta(z_t,t,c)\|_2^2\right],\quad W'=W+\frac{\alpha}{r}BA$"]
    for y, formula in zip((0.7, 0.25), formulas):
        fig.text(0.03, y, formula, fontsize=14)
    save(fig, "method")
    return paths


def example_blocks(root, output, plan):
    selected = {}
    for seed in plan["input"]["settings"]["final_generation_seeds"]:
        directory = root / "final/h1" / f"seed_{seed}"
        key = read_csv(directory / "pack/private/key.csv")
        pairs = {r["template_id"]: r for r in read_csv(directory / "report/paired.csv")}
        for item in sorted(key, key=lambda r: (r["template_id"], r["mode"])):
            mode = item["mode"]
            usable = int(pairs[item["template_id"]][mode])
            category = (mode, usable)
            if category in selected:
                continue
            source = directory / "pack/blind/images" / f"{item['sample_id']}.png"
            if sha256(source) != item["output_sha256"]:
                raise ValueError("Example image changed")
            target = output / "examples" / f"{mode}_{usable}.png"
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, target)
            selected[category] = {"kind": "image", "path": str(target.relative_to(output)),
                                  "text": f"{mode}, {'пригоден' if usable else 'непригоден'}, seed {seed}, {item['template_id']}"}
    return [selected[key] for key in sorted(selected)]


def write_markdown(blocks, output):
    pieces = []
    for block in blocks:
        if block["kind"] == "heading":
            pieces.append("## " + block["text"])
        elif block["kind"] == "text":
            pieces.append(block["text"])
        elif block["kind"] == "image":
            pieces.append(f"![{block['text']}]({block['path']})")
        elif block["kind"] == "references":
            pieces.append("## Литература\n\n" + "\n\n".join(block["items"]))
        else:
            rows = block["rows"]
            line = lambda row: "| " + " | ".join(str(v) for v in row) + " |"
            pieces.append("\n".join([line(rows[0]), line(["---"] * len(rows[0])), *map(line, rows[1:])]))
    atomic_bytes(output / "report.md", ("\n\n".join(pieces) + "\n").encode())


def write_pdf(blocks, output, title="Генерация российских номеров: эксперимент участника 2"):
    from matplotlib import font_manager
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.enums import TA_LEFT
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
    from PIL import Image as PILImage

    for name, weight in (("Role2", "normal"), ("Role2Bold", "bold")):
        pdfmetrics.registerFont(TTFont(name, font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight))))
    styles = getSampleStyleSheet()
    body = ParagraphStyle("BodyRu", parent=styles["BodyText"], fontName="Role2", fontSize=9, leading=13,
                          spaceAfter=8, alignment=TA_LEFT)
    heading = ParagraphStyle("HeadingRu", parent=body, fontName="Role2Bold", fontSize=14, leading=18,
                             spaceBefore=14, spaceAfter=9, keepWithNext=True)
    small = ParagraphStyle("CellRu", parent=body, fontSize=8, leading=11, spaceAfter=0)
    document = SimpleDocTemplate(str(output / "report.pdf"), pagesize=(595.28, 841.89),
                                 rightMargin=42, leftMargin=42, topMargin=36, bottomMargin=38,
                                 title=title)
    flow = []
    for block in blocks:
        if block["kind"] in {"heading", "text"}:
            flow.append(Paragraph(html.escape(block["text"]), heading if block["kind"] == "heading" else body))
        elif block["kind"] == "references":
            flow.append(KeepTogether([Paragraph("Литература", heading),
                                      *[Paragraph(html.escape(item), body) for item in block["items"]]]))
        elif block["kind"] == "image":
            path = output / block["path"]
            with PILImage.open(path) as image:
                width, height = image.size
            scale = min(500 / width, 245 / height)
            flow.append(KeepTogether([Image(str(path), width=width * scale, height=height * scale),
                                      Paragraph(html.escape(block["text"]), small), Spacer(1, 10)]))
        else:
            rows = [[Paragraph(html.escape(str(value)), small) for value in row] for row in block["rows"]]
            table = Table(rows, colWidths=[document.width / len(rows[0])] * len(rows[0]), repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                                       ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c7cdd4")),
                                       ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                       ("LEFTPADDING", (0, 0), (-1, -1), 7),
                                       ("RIGHTPADDING", (0, 0), (-1, -1), 7)]))
            flow.extend([table, Spacer(1, 10)])
    def footer(canvas, doc):
        canvas.setFont("Role2", 8)
        canvas.drawRightString(553, 23, str(doc.page))
    document.build(flow, onFirstPage=footer, onLaterPages=footer)


def build_report(root, output, pdf=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    plan = load_study(root)
    selection = load_selection(root, plan)
    summary = summarize_final(root, output)
    final_evaluations = {row.get('evaluation', 'two_human_raters') for row in summary['per_seed']}
    final_observers = (
        'H1 оценил один AI-ассистент, участвовавший в разработке проекта. '
        'Это не независимая человеческая оценка; межэкспертное согласие не измерялось.'
        if final_evaluations == {'single_assistant_h1'} else
        'H1 оценили два человека; расхождения согласованы.'
        if final_evaluations == {'two_human_raters'} else
        'Способы оценки H1 различаются по seed: ' + ', '.join(sorted(final_evaluations)))
    config = read_json(root / "final/protocol.json")["config"]
    settings = plan["input"]["settings"]
    model = read_json(root / "execution.json")["base_model"]
    variant = config['train'].get('variant', 'lora')
    dev_rater_counts = sorted({read_json(root / 'trials' / trial['id'] / 'report/inputs.json').get('rater_count', 2)
                               for trial in plan['trials']})
    dev_observers = ('один человек; межэкспертное согласие на dev не измерялось' if dev_rater_counts == [1]
                     else 'два независимых оценщика' if dev_rater_counts == [2]
                     else 'число оценщиков по trial: ' + str(dev_rater_counts))
    write_json(output / "experiment_config.json", {"config": config, "study_settings": settings,
                                                   "base_model": model, "selection": selection})
    # Plot/PDF dependencies are imported only for this reporting command.
    figures(root, output, plan, summary)
    h = lambda text: {"kind": "heading", "text": text}
    p = lambda text: {"kind": "text", "text": text}
    t = lambda rows: {"kind": "table", "rows": rows}
    image = lambda name, text: {"kind": "image", "path": f"figures/{name}.png", "text": text}
    full = load_prepared_count(root)
    low, high = summary["cluster_bootstrap"]["ci95"]
    blocks = [h("Генератор российских номеров: метод и эксперимент"),
              p("Задача - получить изображения табличек для расширения выборки детектора номеров на фотографиях автомобилей. "
                "Этот раздел оценивает качество генерации; пользу для детектора проверяет отдельный эксперимент H2."),
              h("Связанные работы и метод"),
              p("Используется Stable Diffusion 1.5 в режиме img2img. Латентная диффузия переносит обучение в пространство VAE [1, 2]. "
                "LoRA обучает низкоранговые добавки к attention-проекциям UNet [3]. DoRA дополнительно обучает величину весов [5]. "
                "Вариант LoCon в этом проекте добавляет LoRA к conv1/conv2 блоков ResNet UNet [6]. VAE, текстовый энкодер и исходные веса UNet заморожены. "
                "Для сравнения C/D применён одинаковый DDIM-сэмплер [4]; в D включён адаптер."),
              p(f"Вариант этого исследования: {variant}. Для LoCon ранг свёрток: {config['train'].get('conv_rank', 4)}. "
                "Формула низкоранговой поправки ниже описывает LoRA; DoRA дополнительно нормирует направление и обучает величину весов."),
              image("method", "Добавление шума, функция потерь для SD 1.5 и низкоранговая поправка LoRA."),
              p("z0 - латентное представление реальной вырезки, epsilon - гауссов шум, c - общая текстовая подпись. "
                "Матрицы A и B обучаются, W фиксирована. На генерации исходный шаблон задаёт геометрию, а strength определяет глубину его преобразования."),
              h("Данные и валидация"),
              p(f"Для LoRA использованы {full} вырезок 512x128 только из train детектора. Внутренние {settings['folds']} folds "
                "сформированы по frame_id: все кропы одного исходного кадра остаются в одной группе. Исходные train/val/test детектора не меняются. "
                "Повторные ракурсы одного автомобиля могут иметь разные frame_id; это ограничение группировки."),
              t([["Fold", "Train: кропы", "Validation: кропы", "Train: кадры", "Validation: кадры"],
                 *[[r[k] for k in ("fold", "train_images", "validation_images", "train_groups", "validation_groups")] for r in plan["folds"]]]),
              p(f"Чекпоинт каждого CV-запуска выбран по минимальной MSE предсказания фиксированного шума на отложенных кропах. "
                f"Для каждой картинки используются {config['validation']['noise_samples']} фиксированных реализаций. "
                "Это диагностическая функция потерь, а не мера фотореализма. Значение на шаге 0 показывает исходную модель; "
                "выбор выполняется среди обученных чекпоинтов. Увеличение ошибки относительно шага 0 следует рассматривать как сигнал возможного переобучения."),
              image("validation", "Validation-кривые всех CV-запусков."),
              h("Выбор гиперпараметров и абляция"),
              p(f"Проверены strength={settings['strengths']} на {settings['development_templates']} заранее выбранных train-шаблонах. "
                f"Оценка слепая; {dev_observers}. Выбор: максимум средней пригодности D, затем реалистичности D, затем меньшая strength. "
                "Число шагов финального обучения - медиана лучших шагов CV. Правило зафиксировано до финального H1."),
              t([["Параметр", "Значение"], ["Выбранная strength", selection["strength"]],
                 ["Шаги финального обучения", selection["training_steps"]], ["LoRA rank / alpha", f"{config['train']['rank']} / {config['train']['alpha']}"],
                 ["Learning rate / batch", f"{config['train']['learning_rate']} / {config['train']['batch_size']}"],
                 ["CV: предел шагов / интервал оценки", f"{plan['input']['config']['train']['max_steps']} / {config['train']['checkpoint_every']}"],
                 ["CV training seeds", str(settings["training_seeds"])],
                 ["Split / validation / dev seeds", f"{settings['split_seed']} / {config['validation']['seed']} / {settings['development_seed']}"],
                 ["Точность / max grad norm", f"{config['train']['precision']} / {config['train']['max_grad_norm']}"],
                 ["Train seed", settings["final_training_seed"]], ["Generation seeds", str(settings["final_generation_seeds"])],
                 ["DDIM steps / guidance / LoRA scale", f"{config['generation']['steps']} / {config['generation']['guidance_scale']} / {config['generation']['lora_scale']}"]]),
              p("Оптимизатор - AdamW с постоянной скоростью обучения, betas 0.9/0.999, weight decay 0.01, eps 1e-8; "
                "без накопления градиентов. Последний батч эпохи может быть меньше. Rank, learning rate, batch и guidance "
                "заданы входной конфигурацией этого исследования. При запуске через comparison ранг и learning rate выбирает внешний короткий отбор. "
                "Внутри этого study подбираются число шагов и сила img2img. C/D - включение выбранного адаптера при прочих равных."),
              p(f"Подпись обучения: {config['caption']}. Prompt: {config['generation']['prompt']}. "
                f"Negative prompt: {config['generation']['negative_prompt']}. "
                "Полная конфигурация и неизменная версия базовой модели сохранены в experiment_config.json."),
              image("development", "Сравнение силы img2img на dev; C/D используют одни шаблоны, настройки и seed."),
              h("Финальная оценка H1"),
              p(f"Финальный адаптер обучен на всех {full} кропах с бюджетом, выбранным по CV. Настройки генерации зафиксированы до H1. "
                f"Финальные {settings['h1_pairs']} H1-шаблонов не участвовали в подборе. "
                "Пригодность означает целую табличку, узнаваемую компоновку и отсутствие крупных артефактов. "
                "Реалистичность оценивается отдельно; брак остаётся в знаменателе. " + final_observers),
              t([["Seed генерации", "C: пригодность", "D: пригодность", "D - C, п.п."],
                 *[[r['generation_seed'], f"{r['C_usable']:.3f}", f"{r['D_usable']:.3f}", f"{r['delta_pp']:.2f}"] for r in summary["per_seed"]]]),
              t([["Seed генерации", "C: реализм", "D: реализм", "Согласие оценщиков", "Спорных изображений"],
                 *[[r['generation_seed'], f"{r['C_realistic']:.3f}", f"{r['D_realistic']:.3f}",
                    f"{r['rater_agreement_mean']:.3f}" if r['rater_agreement_mean'] is not None else '—',
                    r['disputed_images']] for r in summary["per_seed"]]]),
              p("Для оценки одним ассистентом согласие оценщиков не определено; ноль спорных изображений не означает согласие двух экспертов."
                if final_evaluations == {"single_assistant_h1"} else
                "Согласие - средняя доля совпадений независимых оценок по четырём критериям до согласования. "
                "Это описательная метрика; поправка на случайное совпадение не применяется."),
              image("h1", "Эффект LoRA на одной и той же выборке шаблонов при разных seed генерации."),
              p(f"Средняя разница D - C: {summary['delta_pp_mean']:.2f} п.п.; 95% кластерный bootstrap-интервал [{low:.2f}, {high:.2f}]. "
                "Единица пересэмплирования - template_id; повторы одного шаблона по seed остаются вместе. "
                "Интервал описывает вариацию шаблонов, но не устраняет субъективность оценки."),
              h("Примеры и ограничения"),
              p("Ниже приведён первый по ID пример каждой имеющейся категории C/D и пригоден/непригоден. "
                "Если категория отсутствует, пример для неё не создаётся. Полные галереи и исходные оценки сохраняются в каталогах запусков."),
              *example_blocks(root, output, plan),
              p("Все финальные seed генерации используют одну переобученную LoRA. Эти повторы не измеряют вариацию от seed обучения. "
                f"SD разницы по seed генерации: {summary['delta_pp_sd'] if summary['delta_pp_sd'] is not None else 'не определено для одного запуска'} п.п."),
              p("Следует учитывать небольшой объём реальных кропов, особенности шаблонов и субъективную оценку. "
                "Точная передача символов и отсутствие запоминания обучающих примеров этим экспериментом не доказаны. "
                "Вывод о полезности синтетики для детекции требует результатов H2."),
              h("Заключение и дальнейшая работа"),
              p("Приведённые таблицы фиксируют измеренный эффект выбранной адаптации на H1. "
                "Следующие проверки: устойчивость к seed обучения LoRA, анализ ближайших обучающих примеров и итоговая детекция на реальных кадрах. "
                "Литературный обзор, ограничения и выводы необходимо согласовать с общим отчётом команды."),
              h("Вклад и благодарности"),
              p("Участник 1 предоставляет кропы, шаблоны и композитинг; участник 2 отвечает за генератор, CV и H1; "
                "участник 3 оценивает детектор и H2. Имена, фактический вклад людей и благодарности оформляются в общем отчёте."),
              {"kind": "references", "items": [f"[{i}] {reference}" for i, reference in enumerate(REFERENCES, 1)]}]
    write_markdown(blocks, output)
    write_json(output / "report_blocks.json", blocks)
    if pdf:
        write_pdf(blocks, output)
    report_provenance(output, {"study_sha256": plan["sha256"],
                                                   "selection_sha256": selection["sha256"],
                                                   "summary_sha256": sha256(output / "summary.json")})
    return {"status": "complete", "markdown": str(output / "report.md"),
            "pdf": str(output / "report.pdf") if pdf else None, "final_generation_runs": summary["generation_runs"]}


def load_prepared_count(root):
    return len(read_json(root / "data/full/manifest.json")["images"])


def report_provenance(output, identity):
    write_json(output / 'report_provenance.json', {**identity, 'artifacts': {
        str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob('*'))
        if p.is_file() and p.name != 'report_provenance.json'}})
