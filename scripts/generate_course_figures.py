"""Reproduce the course diagrams and slide-sized charts from verified aggregates."""

import argparse
import csv
import json
import math
import statistics
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter, NullLocator

from render_architecture_paper_results import AP, LABELS, SEEDS, validate_final, verified_pairs


ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, TEAL, ORANGE, GRID = "#182D3B", "#4A5C67", "#00767A", "#935743", "#B6C2C8"
PALE, COOL, WARM = "#E8F4F2", "#EBF1F4", "#FAEEE6"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 12, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": INK,
                     "pdf.fonttype": 42, "savefig.facecolor": "white"})


def save(fig, target, name):
    fig.savefig(target / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08,
                metadata={"CreationDate": None, "ModDate": None})
    if name in {"causal_method", "time_protocol_en"}:
        fig.savefig(target / f"{name}.png", dpi=170, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def canvas(height, ymax):
    fig, axis = plt.subplots(figsize=(10.5, height))
    fig.subplots_adjust(0.01, 0.02, 0.99, 0.99)
    axis.set(xlim=(0, 10), ylim=(0, ymax))
    axis.set_axis_off()
    return fig, axis


def box(axis, x, y, width, height, title, below="", color=COOL, scale=12):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.035,rounding_size=.11",
                                 linewidth=1.1, edgecolor=GRID, facecolor=color))
    axis.text(x + width / 2, y + height * (0.66 if below else 0.5), title,
              ha="center", va="center", fontsize=scale, fontweight="bold")
    if below:
        axis.text(x + width / 2, y + height * 0.27, below, ha="center", va="center", fontsize=scale - 2, color=MUTED)


def arrow(axis, start, end, color=TEAL, style="-|>", line="-"):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=13, linewidth=1.35,
                                  color=color, linestyle=line, shrinkA=0, shrinkB=0))


def causal_method(out):
    fig, ax = canvas(4.0, 4.25)
    ax.axvspan(0.45, 6.23, ymin=0.64, ymax=0.993, color=PALE, lw=0)
    arrow(ax, (0.55, 3.27), (9.5, 3.27), color=MUTED)
    ax.text(9.49, 3.45, "время", ha="right", fontsize=10)
    ax.text(2.94, 3.91, "Доступная история · совпали значения атрибутов", ha="center", fontweight="bold")
    for pos, index in zip((1.10, 2.9, 4.72), (1, 2, 3)):
        ax.scatter(pos, 3.27, s=87, color=TEAL, zorder=3)
        ax.text(pos, 3.48, rf"$x_{index}$", ha="center")
    ax.plot([6.24, 6.24], [2.77, 4.18], color=TEAL, linewidth=1., linestyle="--")
    ax.scatter(6.24, 3.27, marker="D", s=103, color=TEAL, zorder=3)
    ax.text(6.27, 3.91, "Текущая операция", fontsize=11, ha="left", fontweight="bold")
    ax.text(6.27, 3.53, r"$x_v$ в момент $t_v$", ha="left")
    ax.scatter(8.68, 3.27, s=77, facecolors="white", edgecolors=GRID, zorder=3, linewidth=1.1)
    ax.text(8.68, 2.91, "Будущая операция недоступна", ha="center", fontsize=10, color=MUTED)
    ax.text(2.94, 2.91, r"Отсечка истории $t_u < t_v$", ha="center", color=TEAL, fontsize=11)

    box(ax, 0.32, 1.47, 2.90, 0.83, "Явные агрегаты", "Количество, суммы, давность")
    box(ax, 3.55, 1.47, 2.90, 0.83, "Временные сообщения", "Агрегация событий по типам связей", color=PALE)
    box(ax, 6.78, 1.47, 2.90, 0.83, "Текущие признаки", "Согласованный Root-only")
    arrow(ax, (2.18, 2.72), (1.77, 2.30))
    arrow(ax, (3.72, 2.72), (4.99, 2.30))
    arrow(ax, (6.28, 2.72), (8.22, 2.30))
    for x in (1.77, 4.99, 8.22):
        arrow(ax, (x, 1.43), (x, 1.01))
    box(ax, 0.32, 0.19, 9.36, 0.78, "Общие текущие поля, обучающие ID и временные окна",
        "Сравнение Average Precision и времени скоринга", color=PALE)
    save(fig, out, "causal_method")


def typed_history(out):
    fig, ax = canvas(3.35, 3.57)
    ax.text(2.65, 3.29, "Прошлые транзакции", ha="center", fontweight="bold")
    ax.text(7.55, 3.29, "Оценка в момент $t_v$", ha="center", fontweight="bold")
    box(ax, .52, 2.19, 1.77, .70, r"$u_1$", "более ранняя")
    box(ax, 2.61, 2.19, 1.77, .70, r"$u_2$", "более ранняя")
    box(ax, 6.36, 2.19, 2.05, .70, r"$v$", "текущая", color=PALE)
    box(ax, 2.04, .52, 2.15, .81, "карта", r"$\mathtt{card1}=a$")
    box(ax, 5.06, .52, 2.15, .81, "домен", r"$\mathtt{P\_emaildomain}=b$")
    for start, end, color in (((1.41, 2.18), (2.64, 1.35), TEAL),
                              ((3.48, 2.18), (5.66, 1.35), ORANGE),
                              ((3.55, 1.35), (7.02, 2.18), TEAL),
                              ((6.72, 1.35), (7.78, 2.18), ORANGE)):
        arrow(ax, start, end, color, style="-")
    ax.text(8.73, 1.78, r"$t_{u_1},t_{u_2}<t_v$", ha="center", fontsize=12, color=TEAL)
    ax.text(8.73, 1.24, "Ребро означает\nсовпадение значения", ha="center", fontsize=10, color=MUTED)
    ax.text(0.48, 0.12, "Пример двух из 11 типов отношений IEEE-CIS", fontsize=10, color=MUTED)
    save(fig, out, "typed_history")


def neighborhood_encoder(out):
    fig, ax = canvas(3.32, 3.5)
    box(ax, 0.25, 2.28, 2.64, 0.80, "Предыдущие события", r"$x_u$, тип $r$, возраст $\Delta t$", color=PALE)
    box(ax, 3.67, 2.28, 2.65, 0.80, "Соседский агрегат", r"$w_{uv}=\exp(-\Delta t/\tau_r)$", color=PALE)
    box(ax, 7.13, 2.28, 2.63, 0.80, "Вектор истории", "Среднее доступных отношений", color=PALE)
    for start, end in (((2.92, 2.68), (3.62, 2.68)), ((6.34, 2.68), (7.08, 2.68)),
                       ((8.45, 2.24), (8.45, 1.50))):
        arrow(ax, start, end)
    box(ax, 0.25, .66, 2.64, .80, "Текущая транзакция", r"Поля $x_v$ для всех моделей")
    box(ax, 3.67, .66, 2.65, .80, "Опционально", "Таблицы сущностей и частоты")
    box(ax, 7.13, .66, 2.63, .80, "Объединение и MLP", "Один скор для транзакции", color=PALE)
    # Keep both the root feature path and the optional path outside the middle box.
    ax.plot([1.62, 1.62, 8.44], [.64, .48, .48], color=MUTED, linewidth=1.35, linestyle="--")
    arrow(ax, (8.44, .48), (8.44, .63), color=MUTED, line="--")
    arrow(ax, (6.35, .89), (7.08, .89), color=ORANGE)
    ax.text(.25, .20, r"$\tau_r$ — масштаб времени в отношении $r$. Root-only отключает верхний путь.",
            fontsize=10, color=MUTED)
    save(fig, out, "neighborhood_encoder")


def time_protocol(out, english=False):
    fig, ax = canvas(2.90, 2.8)
    title = ("590,540 labeled transactions · 20,663 fraud cases" if english
             else "590 540 размеченных транзакций · 20 663 случая fraud")
    ax.text(.22, 2.58, title, fontweight="bold")
    primary = (
        (.6, "Train · 60 %", "354,324 events" if english else "354 324 события", PALE),
        (.2, "Validation · 20 %", "118,108" if english else "118 108", COOL),
        (.2, "Test · 20 %", "118,108" if english else "118 108", WARM),
    )
    start = .24
    for fraction, title, label, fill in primary:
        size = fraction * 9.50
        box(ax, start, 1.66, size - .06, .63, title, label, color=fill, scale=11)
        start += size
    subtitle = "Chronological windows within validation" if english else "Структура времени внутри validation"
    ax.text(.22, 1.33, subtitle, fontweight="bold")
    validation = ((.50, "Early half", "Selection · checkpoint · calibration", COOL),
                  (.25, "Window 1", "Held-out validation", PALE),
                  (.25, "Window 2", "Held-out validation", PALE)) if english else (
                  (.50, "Ранняя половина", "Поиск · checkpoint · калибровка", COOL),
                  (.25, "Окно 1", "Отложенная оценка", PALE),
                  (.25, "Окно 2", "Отложенная оценка", PALE))
    start = .24
    for fraction, title, label, fill in validation:
        size = fraction * 9.50
        box(ax, start, .46, size - .06, .63, title, label, color=fill, scale=11)
        start += size
    arrow(ax, (.25, .22), (9.75, .22), color=MUTED)
    ax.text(9.31, .035, "time" if english else "время", fontsize=9, ha="right", color=MUTED)
    save(fig, out, "time_protocol_en" if english else "time_protocol")


def literature_controls(out):
    fig, ax = canvas(2.61, 2.8)
    for middle, title in ((1.65, "GraphSAGE"), (5.00, "Temporal Graph Networks"), (8.35, "GATv2")):
        ax.text(middle, 2.55, title, ha="center", fontweight="bold")
    for y in (.78, 1.31, 1.84):
        ax.plot([.62, 2.46], [y, 1.31], color=TEAL, linewidth=1.3, zorder=1)
        ax.scatter(.62, y, color=TEAL, s=48, zorder=3)
    ax.scatter(2.46, 1.31, marker="D", s=63, color=TEAL, zorder=3)
    ax.text(1.65, .25, "Одинаковый набор соседей", ha="center", fontsize=11, color=MUTED)
    arrow(ax, (3.80, 1.31), (6.15, 1.31), color=MUTED)
    ax.scatter([4.02, 4.65, 5.29], [1.31] * 3, color=TEAL, s=48, zorder=3)
    ax.scatter(5.85, 1.31, marker="D", color=TEAL, s=63, zorder=3)
    ax.text(5.85, 1.60, r"$t_v$", ha="center")
    ax.text(5., .25, "История к моменту события", ha="center", fontsize=11, color=MUTED)
    for y, line in ((.78, .65), (1.31, 2.7), (1.84, 1.32)):
        ax.plot([7.21, 9.10], [y, 1.31], color=TEAL, linewidth=line, zorder=1)
        ax.scatter(7.21, y, color=TEAL, s=48, zorder=3)
    ax.scatter(9.10, 1.31, marker="D", s=63, color=TEAL, zorder=3)
    ax.text(8.35, .25, "Значимость зависит от корня", ha="center", fontsize=11, color=MUTED)
    save(fig, out, "literature_controls")


def load_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(rows, names, expected):
    columns = ("average_precision", "train_s", "inference_s")
    output = {}
    for name in names:
        examples = [row for row in rows if row["model"] == name]
        if sorted(int(row["seed"]) for row in examples) != list(expected):
            raise ValueError(f"{name}: expected measured results for seeds {expected}")
        values = {column: [float(row[column]) for row in examples] for column in columns}
        output[name] = {key: (statistics.mean(sequence), statistics.stdev(sequence))
                        for key, sequence in values.items()}
    return output


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def tex_decimal(value, digits=4):
    return decimal(value, digits).replace(",", "{,}")


def dot_chart(summary, titles, out, name, xlabel, highlight=None):
    names = sorted(summary, key=lambda key: summary[key][AP][0])
    fig, ax = plt.subplots(figsize=(10.2, 0.38 * len(names) + 1.48), layout="constrained")
    for y, model in enumerate(names):
        ap, sd = summary[model][AP]
        color = TEAL if model == highlight or model.startswith("neighbor") else ORANGE if model.startswith("catboost") else MUTED
        ax.errorbar(ap, y, xerr=sd, color=color, fmt="o", markersize=6, capsize=3, linewidth=1.4, zorder=4)
        ax.annotate(decimal(ap), (ap + sd, y), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=10, color=INK)
    low = min(summary[key][AP][0]-summary[key][AP][1] for key in names)
    high = max(summary[key][AP][0]+summary[key][AP][1] for key in names)
    margin = max(high - low, .03)
    ax.set(xlim=(low - .10 * margin, high + .23 * margin),
           yticks=range(len(names)), yticklabels=[titles[key] for key in names], xlabel=xlabel)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: decimal(value, 3)))
    ax.grid(axis="x", color=GRID, alpha=.5, linewidth=.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, out, name)


def efficiency_chart(summary, titles, out, name, ylabel, xlabel):
    fig, ax = plt.subplots(figsize=(8.9, 3.25), layout="constrained")
    ordered = sorted(summary, key=lambda model: (summary[model]["inference_s"][0], -summary[model][AP][0]))
    frontier, highest = [], -1.
    for model in ordered:
        x, y = summary[model]["inference_s"][0], summary[model][AP][0]
        if y > highest:
            frontier.append((x, y))
            highest = y
        ax.scatter(x, y, color=TEAL if titles[model] == "Neighbor-only" else MUTED, s=35, zorder=3)
    if len(frontier) > 1:
        ax.step(*zip(*frontier), where="post", color=TEAL, linewidth=1.35)
    if frontier:
        x_values, ap_values = zip(*frontier)
        ax.scatter(x_values, ap_values, facecolors="none", edgecolors=TEAL, linewidths=1.1, s=90, zorder=4)
    for model in ordered:
        x, y = summary[model]["inference_s"][0], summary[model][AP][0]
        if model == ordered[-1] or titles[model] in {"CatBoost", "MLP", "Neighbor-only", "LightGBM + history"}:
            align = "right" if x == max(summary[m]["inference_s"][0] for m in ordered) else "left"
            ax.annotate(titles[model], (x, y), xytext=(-5 if align == "right" else 5, 6), ha=align,
                        textcoords="offset points", fontsize=10)
    ax.set(xlabel=xlabel, ylabel=ylabel, xscale="log")
    ax.grid(color=GRID, alpha=.5, linewidth=.7)
    ax.margins(.12, .17)
    lower, upper = ax.get_xlim()
    ticks = [value for power in range(-2, 4) for value in (1 * 10**power, 2 * 10**power, 5 * 10**power)
             if lower <= value <= upper]
    if len(ticks) < 3:
        ticks = [value for value in (.4, .6, .8, 1., 1.4, 2., 2.6, 3.2, 4., 5., 8., 10.) if lower <= value <= upper]
    ax.set_xticks(ticks, [decimal(value, 2).rstrip("0").rstrip(",") for value in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out, name)


def stage_b(results, out):
    lock = json.loads((results / "architecture_lock.json").read_text())
    rows = [row for row in load_rows(results / "trials.csv") if row["stage"] == "B" and row["split"] == "val"]
    roles = {"mlp": "MLP", "neighbor": "Neighbor-only", "root": "Root-only", "entity": "Entity-only",
             "hybrid": "Full GNN", "temporal": "TemporalRelationNet", "classical": "Relational GraphConv"}
    selected = {lock["selected"][role]: label for role, label in roles.items()}
    data = summarize(rows, selected, (42, 43, 44))
    dot_chart(data, selected, out, "stage_b_comparison", "AP на ранней validation", highlight=lock["selected"]["neighbor"])
    efficiency_chart(data, selected, out, "stage_b_cost", "AP на ранней validation", "Оценка 12 288 операций, с")
    aggregates = {"neighbor_weighted_mean": "Взвешенное среднее", "neighbor_mean": "Среднее",
                  "neighbor_attention": "Attention", "neighbor_attention_decay": "Attention и затухание",
                  "neighbor_transformer": "Transformer"}
    data = summarize(rows, aggregates, (42, 43, 44))
    dot_chart(data, aggregates, out, "stage_b_aggregation", "AP на ранней validation", highlight="neighbor_weighted_mean")


def historical_alerts(out):
    rows = [row for row in load_rows(ROOT / "results/message_passing/alert_overlap.csv")
            if row["dataset"] == "ieee-cis" and row["phase"] == "final" and int(row["budget"]) == 100
            and row["reference"] == "lightgbm_history" and row["model"] == "decay_relation_fixed"]
    if sorted(int(row["seed"]) for row in rows) != list(SEEDS):
        raise ValueError("The historic alert comparison requires the archived five-seed protocol")
    fields = ("gnn_only", "both", "boost_only")
    labels = ("Только GNN", "Оба метода", "Только LightGBM")
    values = [statistics.mean(int(row[field]) for row in rows) for field in fields]
    fig, ax = plt.subplots(figsize=(8.8, 2.9), layout="constrained")
    bars = ax.barh(labels, values, height=.53, color=[TEAL, "#546F79", ORANGE])
    ax.bar_label(bars, labels=[decimal(value, 1) for value in values], padding=5, fontsize=11)
    ax.set(xlabel="Найденные случаи fraud, среднее по пяти seed", xlim=(0, 1.15 * max(values)))
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, alpha=.5, linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, out, "historical_alerts")


def label_budget_figure(out):
    models = {
        "lightgbm_history": ("LightGBM с историей", "#182D3B", "s"),
        "decay_relation_fixed": ("Временная GNN", TEAL, "D"),
        "full": ("Сообщения и эмбеддинги", "#546F79", "^"),
        "neighbors": ("Только сообщения", "#518278", "v"),
        "entity_only": ("Только эмбеддинги", ORANGE, "P"),
        "root_only": ("Только текущие поля", "#778596", "o"),
    }
    budgets = [16_384, 32_768, 65_536, 131_072]
    source = ROOT / "results/message_passing/label_curves_common_seeds.csv"
    rows = load_rows(source)
    if len(rows) != len(models) * len(budgets):
        raise ValueError(f"{source}: the earlier label experiment needs all six models at four budgets")
    fig, axis = plt.subplots(figsize=(7.1, 3.65), layout="constrained")
    for model, (label, color, marker) in models.items():
        series = sorted((row for row in rows if row["model"] == model), key=lambda row: int(row["budget"]))
        if [int(row["budget"]) for row in series] != budgets or any(row["n_seeds"] != "3" for row in series):
            raise ValueError(f"{source}: {model} lacks shared three-seed aggregates")
        axis.errorbar(budgets, [float(row["average_precision_mean"]) for row in series],
                      [float(row["average_precision_sd"]) for row in series], color=color, marker=marker,
                      markersize=4, capsize=2, linewidth=1.1, label=label)
    axis.set(xlabel="Размеченные обучающие транзакции", ylabel="AP на разведочном тесте",
             xscale="log", title="Прежняя серия временных сообщений · три общих seed")
    axis.set_xticks(budgets, [f"{value:,}".replace(",", " ") for value in budgets])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: decimal(value, 2)))
    axis.grid(color=GRID, alpha=.5, linewidth=.7)
    axis.spines[["top", "right"]].set_visible(False)
    fig.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    save(fig, out, "temporal_label_budget")


def screening_sweeps(results, out):
    rows = [row for row in load_rows(results / "trials.csv") if row["stage"] == "A" and row["split"] == "val"]
    widths = [32, 64, 96, 128, 192, 256]
    fanouts = [1, 3, 5, 10, 20, 50]
    fig, (size, history) = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True, layout="constrained")
    for role, name, color in (("root", "Root-only", MUTED), ("neighbor", "Neighbor-only", TEAL), ("hybrid", "Full GNN", ORANGE)):
        series = [row for row in rows if row["search_axis"] == "width" and row["search_role"] == role and row["search_parent"]]
        series.sort(key=lambda row: int(row["search_value"]))
        if [int(row["search_value"]) for row in series] != widths:
            raise ValueError(f"Stage A lacks the six-width controlled sweep for {role}")
        size.plot([int(row["trainable_parameters"]) / 1e6 for row in series], [float(row[AP]) for row in series],
                  "o-", color=color, linewidth=1.15, markersize=4, label=name)
    series = sorted((row for row in rows if row["search_axis"] == "fanout"), key=lambda row: int(row["search_value"]))
    if [int(row["search_value"]) for row in series] != fanouts:
        raise ValueError("Stage A lacks the six-point controlled first-hop fanout sweep")
    history.plot(fanouts, [float(row[AP]) for row in series], "o-", color=TEAL, linewidth=1.15, markersize=4)
    size.set(xlabel="Обучаемые параметры, млн", ylabel="AP на ранней валидации", title="Перебор ширины")
    history.set(xlabel="Предел соседей на отношение", xscale="log", title="Один переход, ширина 64")
    history.set_xticks(fanouts, [str(value) for value in fanouts])
    history.xaxis.set_minor_locator(NullLocator())
    size.xaxis.set_major_formatter(FuncFormatter(lambda value, _: decimal(value, 1)))
    size.yaxis.set_major_formatter(FuncFormatter(lambda value, _: decimal(value, 3)))
    for axis in (size, history):
        axis.grid(color=GRID, alpha=.5, linewidth=.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.title.set_size(11)
    size.legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("Этап A · 16 384 меток · seed 42", fontsize=11, fontweight="bold")
    save(fig, out, "stage_a_sweeps")


def write_macros(path, definitions):
    temporary = path.with_suffix(".tmp")
    text = ["% Generated from verified IEEE-CIS aggregates by scripts/generate_course_figures.py."]
    text.extend(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in definitions.items())
    temporary.write_text("\n".join(text) + "\n", encoding="utf-8")
    temporary.replace(path)


def error_figure(results, out):
    groups = {"Low": "Низкая", "Medium": "Средняя", "High": "Высокая"}
    rows = [row for row in load_rows(results / "subgroups.csv") if row["split"] == "test" and row["factor"] == "degree"
            and row["model"] == "neighbor_only" and row["reference"] == "matched_root" and row["level"] in groups]
    fig, ax = plt.subplots(figsize=(8.8, 2.9), layout="constrained")
    ax.axvline(0, color=GRID, linewidth=1.0)
    ticks, labels, differences = [], [], []
    for position, (key, label) in enumerate(groups.items()):
        group = [row for row in rows if row["level"] == key]
        if sorted(int(row["seed"]) for row in group) != list(SEEDS):
            continue
        count = {int(row["positive"]) for row in group}
        if len(count) != 1 or next(iter(count)) == 0:
            raise ValueError(f"{key}: test subgroup members differ across seeds")
        delta = [float(row["ap_delta"]) for row in group]
        ax.scatter(delta, [position] * len(delta), color=TEAL, alpha=.75, s=30)
        ax.scatter(statistics.mean(delta), position, marker="|", color=ORANGE, s=125, zorder=4)
        ticks.append(position)
        labels.append(f"{label} · {count.pop()} fraud")
        differences.append((label.lower(), statistics.mean(delta)))
    if len(differences) != len(groups):
        raise ValueError("The primary comparison requires all three historical degree groups")
    ax.set(xlabel="AP Neighbor-only минус AP Root-only", yticks=ticks, yticklabels=labels)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: decimal(value, 3)))
    ax.grid(axis="x", color=GRID, alpha=.5, linewidth=.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, out, "stage_c_error")
    low, middle, high = map(lambda value: tex_decimal(value[1]), differences)
    return rf"В трёх группах средний эффект составил \({low}\), \({middle}\) и \({high}\) AP."


def weekly_pairs(rows, manifests, seeds=SEEDS, minimum_positives=30):
    models = ("neighbor_only", "matched_root")
    by_week = {}
    for row in rows:
        if row["factor"] != "week" or row["split"] != "test" or row["model"] not in models:
            continue
        week, seed, model = int(row["level"]), int(row["seed"]), row["model"]
        record = manifests.get(seed)
        if (week < 1 or record is None or row["stage"] != "C" or row["reference"] != models[1]
                or any(row[field] != str(record[field]) for field in ("run", "dataset", "budget", "code_sha256"))):
            raise ValueError(f"Unexpected weekly comparison row for week {week}, seed {seed}, model {model}")
        group = by_week.setdefault(week, {})
        if (seed, model) in group:
            raise ValueError(f"Duplicate row for week {week}, seed {seed}, model {model}")
        group[seed, model] = row

    weeks = {}
    expected = set(product(seeds, models))
    for week, group in sorted(by_week.items()):
        supports = {(int(row["targets"]), int(row["positive"])) for row in group.values()}
        if group.keys() != expected or len(supports) != 1:
            raise ValueError(f"Week {week} requires identical support for both models across all seeds")
        n_transactions, n_fraud = supports.pop()
        if not 0 <= n_fraud <= n_transactions or n_transactions < 1:
            raise ValueError(f"Week {week} has invalid transaction or fraud counts")
        differences = []
        if minimum_positives <= n_fraud < n_transactions:
            for seed in seeds:
                model, root = (group[seed, name] for name in models)
                delta = float(model["ap_delta"])
                if not math.isclose(delta, float(model[AP]) - float(root[AP]), rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"Week {week}, seed {seed} has an inconsistent AP contrast")
                differences.append(delta)
        weeks[week] = (n_transactions, n_fraud, differences)
    cohort = manifests[seeds[0]]["cohorts"]["test"]
    if (sum(week[0] for week in weeks.values()) != cohort["n_unique"]
            or sum(week[1] for week in weeks.values()) != cohort["n_positive"]
            or not any(data[2] for data in weeks.values())):
        raise ValueError("The weekly comparison must cover the complete test cohort and include a supported week")
    return weeks


def weekly_figure(weeks, out):
    fig, ax = plt.subplots(figsize=(7.1, 3.25), layout="constrained")
    offsets = [(index - (len(SEEDS) - 1) / 2) * 0.057 for index in range(len(SEEDS))]
    points = [(week + offset, value) for week, (_, _, values) in weeks.items() for offset, value in zip(offsets, values)]
    means = [statistics.mean(data[2]) if data[2] else math.nan for data in weeks.values()]
    ax.axhline(0, color=GRID, linewidth=1.1)
    ax.scatter(*zip(*points), s=32, color=TEAL, alpha=.68, label="Повторы", zorder=3)
    ax.plot(list(weeks), means, color=ORANGE, marker="D", linewidth=1.25, markersize=4.8, label="Среднее по seed", zorder=4)
    for week, (_, _, values) in weeks.items():
        if not values:
            ax.annotate("AP опущена", (week, .02), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=8, color=MUTED)
    labels = [f"{week}\n{count:,} / {total:,}".replace(",", " ") for week, (total, count, _) in weeks.items()]
    ax.set(title="Разведочный IEEE-CIS test", xlabel="Неделя от начала теста\nFraud / всего транзакций",
           ylabel="AP Neighbor-only минус AP Root-only", xticks=list(weeks), xticklabels=labels)
    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)
    ax.xaxis.set_tick_params(labelsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: decimal(value, 3)))
    ax.yaxis.set_tick_params(labelsize=10)
    ax.grid(axis="y", color=GRID, alpha=.45, linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=False, fontsize=9)
    ax.margins(x=.08, y=.13)
    save(fig, out, "stage_c_weekly")


def final_figures(results, out, slides):
    values, _, manifests, _ = validate_final(results)
    differences, _ = verified_pairs(results, values)
    weeks = weekly_pairs(load_rows(results / "subgroups.csv"), manifests)
    models = {name: LABELS[name] for name in ("catboost", "lgb_history", "full_gnn", "best_mlp", "matched_root",
                                              "neighbor_only")}
    scores = summarize([row for (_, _, split), row in values.items() if split == "test"], models, SEEDS)
    dot_chart(scores, models, out, "stage_c_ap", "AP на разведочном тесте", highlight="neighbor_only")
    efficiency_chart(scores, models, out, "stage_c_cost", "AP на разведочном тесте", "Оценка 118 108 операций, с")
    error = error_figure(results, out)
    weekly_figure(weeks, out)
    test = [differences[seed, "test"] for seed in SEEDS]
    holdout_means = [statistics.mean(differences[seed, split] for seed in SEEDS)
                     for split in ("val_holdout_early", "val_holdout_late")]
    model = scores["neighbor_only"]
    root = scores["matched_root"]
    deltas = [tex_decimal(mean) for mean in (*holdout_means, statistics.mean(test))]
    winner = max(scores, key=lambda name: scores[name][AP][0])
    write_macros(slides / "verified_c.tex", {
        "CourseFinalAP": r"На разведочном тесте наибольшая средняя AP у "
                         rf"{LABELS[winner]} \({tex_decimal(scores[winner][AP][0])}\).",
        "CourseFinalIdea": rf"На разведочном тесте разность AP Neighbor-only и Root-only составила \({deltas[2]}\).",
        "CourseFinalPaired": rf"Разности AP Neighbor-only и Root-only равны \({deltas[0]}\), \({deltas[1]}\) и \({deltas[2]}\).",
        "CourseFinalCosts": rf"Neighbor-only \({tex_decimal(model['inference_s'][0], 2)}\) с, "
                            rf"Root-only \({tex_decimal(root['inference_s'][0], 2)}\) с.",
        "CourseFinalError": error,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/architecture_search")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--slides", type=Path, default=ROOT / "slides")
    parser.add_argument("--final", action="store_true", help="Require all five verified C repeats and add their figures.")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.final:
        try:
            final_figures(args.results, args.out, args.slides)
        except (OSError, KeyError, ValueError) as error:
            parser.exit(2, f"Final slide figures unavailable: {error}\n")
    for draw in (causal_method, typed_history, neighborhood_encoder, time_protocol, literature_controls, historical_alerts):
        draw(args.out)
    time_protocol(args.out, english=True)
    stage_b(args.results, args.out)
    label_budget_figure(args.out)
    screening_sweeps(args.results, args.out)


if __name__ == "__main__":
    main()
