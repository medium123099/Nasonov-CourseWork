from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

NAVY = "#1F4E79"
RED = "#B22222"
GREEN = "#2E7D32"
ORANGE = "#D95F02"
BROWN = "#8A5A00"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "axes.linewidth": 0.9,
    }
)


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _box(ax, cx, cy, w, h, text, fc="#F2F6FA", ec=NAVY, fs=10.5, lw=1.4):
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=2,
        )
    )
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.25)


def _arrow(ax, p1, p2, color="#222222", lw=1.3, style="-|>", ls="-", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle=style,
            mutation_scale=13,
            color=color,
            linewidth=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def _label(ax, x, y, text, fs=10, ha="center"):
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=fs,
        zorder=4,
        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"),
    )


def draw_scheme() -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(-1.9, 6.2)
    ax.axis("off")

    ax.text(0.1, 5.95, "Этап 1. Обучение (отрицательный отбор)", fontsize=11.5, fontweight="bold", color=NAVY, va="center")
    y1 = 4.5
    _box(ax, 1.5, y1, 2.4, 1.3, "Генерация\nкандидатов\nдетекторов $c$")
    _box(ax, 4.9, y1, 2.8, 1.3, "Цензурирование:\nсравнение с Self\n$d(c, s) > r_{self}$?", fc="#FFF8E7", ec=BROWN)
    _box(ax, 8.2, y1, 2.6, 1.3, "Расчёт радиуса\n$r_d = d_{min} - r_{self}$\nи сохранение", fc="#EDF7ED", ec=GREEN)
    _box(ax, 10.9, y1, 2.0, 1.3, "Популяция\nзрелых\nдетекторов $D$")
    _arrow(ax, (2.7, y1), (3.5, y1))
    _arrow(ax, (6.3, y1), (6.9, y1))
    _label(ax, 6.6, y1 + 0.28, "Да")
    _arrow(ax, (9.5, y1), (9.9, y1))
    _box(ax, 4.9, 2.95, 2.8, 0.8, "Уничтожение кандидата\n(апоптоз)", fc="#FDECEC", ec=RED, fs=10)
    _arrow(ax, (4.9, y1 - 0.65), (4.9, 3.35))
    _label(ax, 5.15, 3.6, "Нет", ha="left")

    ax.text(0.1, 1.95, "Этап 2. Классификация входных сообщений", fontsize=11.5, fontweight="bold", color=NAVY, va="center")
    y2 = 0.55
    _box(ax, 1.5, y2, 2.4, 1.1, "Новое сообщение\n$\\rightarrow$ вектор $x$")
    _box(ax, 4.9, y2, 2.8, 1.1, "Вычисление расстояния\nдо всех детекторов $D$", fc="#FFF8E7", ec=BROWN)
    _box(ax, 8.2, y2, 2.6, 1.1, "Найдётся детектор:\n$d(x, c_i) \\leq r_i$?", fc="#FFF8E7", ec=BROWN)
    _box(ax, 10.9, y2, 2.0, 1.1, "$\\rightarrow$ СПАМ", fc="#FDECEC", ec=RED)
    _box(ax, 8.2, -1.25, 2.6, 0.9, "$\\rightarrow$ Обычное сообщение", fc="#EDF7ED", ec=GREEN, fs=10)
    _arrow(ax, (2.7, y2), (3.5, y2))
    _arrow(ax, (6.3, y2), (6.9, y2))
    _arrow(ax, (9.5, y2), (9.9, y2))
    _label(ax, 9.7, y2 + 0.28, "Да")
    _arrow(ax, (8.2, y2 - 0.55), (8.2, -0.8))
    _label(ax, 8.45, -0.12, "Нет", ha="left")

    ax.plot([10.9, 10.9], [y1 - 0.65, 1.55], color=NAVY, lw=1.3, ls="--", zorder=1)
    ax.plot([10.9, 4.9], [1.55, 1.55], color=NAVY, lw=1.3, ls="--", zorder=1)
    _arrow(ax, (4.9, 1.55), (4.9, y2 + 0.55), color=NAVY, ls="--")
    _label(ax, 10.9, 2.75, "передача $D$", fs=9.5)
    plt.tight_layout()
    _save(fig, "fig1_ais_scheme.png")


def draw_geometry() -> None:
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(6.6, 6.0))

    cluster_a = rng.normal([0.32, 0.40], [0.07, 0.06], size=(26, 2))
    cluster_b = rng.normal([0.64, 0.29], [0.06, 0.05], size=(20, 2))
    self_pts = np.clip(np.vstack([cluster_a, cluster_b]), 0.06, 0.94)
    r_self = 0.085

    spam_pts = np.array(
        [[0.20, 0.80], [0.50, 0.78], [0.80, 0.72], [0.82, 0.50], [0.15, 0.65], [0.68, 0.82]]
    )

    detectors, radii = [], []

    def try_add(cand: np.ndarray, cap: float, min_r: float, overlap: float) -> bool:
        d_min = float(np.min(np.linalg.norm(self_pts - cand, axis=1)))
        if d_min <= r_self:
            return False
        r = min(d_min - r_self, cap)
        if r < min_r:
            return False
        if detectors:
            gaps = np.linalg.norm(np.array(detectors) - cand, axis=1)
            if np.any(gaps < np.array(radii) * overlap):
                return False
        detectors.append(cand)
        radii.append(r)
        return True

    for sp in spam_pts:
        for _ in range(60):
            if try_add(np.clip(sp + rng.normal(0, 0.035, 2), 0.04, 0.96), 0.16, 0.06, 0.8):
                break
    for _ in range(4000):
        if len(detectors) >= 14:
            break
        try_add(rng.uniform(0.06, 0.94, 2), 0.18, 0.05, 0.9)

    for pt in self_pts:
        ax.add_patch(patches.Circle(pt, r_self, fc="#CFE2F3", ec="none", alpha=0.5, zorder=1))
    for c, r in zip(detectors, radii):
        ax.add_patch(patches.Circle(c, r, fc="#F4CCCC", ec="#A61C00", lw=1.1, alpha=0.5, zorder=2))

    det = np.array(detectors)
    ax.scatter(self_pts[:, 0], self_pts[:, 1], c=NAVY, s=26, zorder=4, label="Обычные сообщения (Self)")
    ax.scatter(det[:, 0], det[:, 1], c="#A61C00", marker="x", s=42, linewidths=1.6, zorder=5, label="Центры детекторов V-detector")
    ax.scatter(spam_pts[:, 0], spam_pts[:, 1], c=ORANGE, marker="^", s=70, edgecolor="black", linewidth=0.7, zorder=6, label="Спам-сообщения (Non-Self)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Признак $x_1$ (нормированная координата)")
    ax.set_ylabel("Признак $x_2$ (нормированная координата)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, frameon=False)
    plt.tight_layout()
    _save(fig, "fig2_vdetector_geometry.png")


def draw_flowchart() -> None:
    fig, ax = plt.subplots(figsize=(8.4, 9.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.6, 14)
    ax.set_aspect("equal")
    ax.axis("off")

    def term(cx, cy, w, h, text):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.3", fc="white", ec="black", lw=1.3, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=10.5, zorder=3)

    def proc(cx, cy, w, h, text):
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="white", ec="black", lw=1.3, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=10, zorder=3, linespacing=1.25)

    def io(cx, cy, w, h, text):
        s = 0.35
        pts = [(cx - w / 2 + s, cy + h / 2), (cx + w / 2 + s, cy + h / 2), (cx + w / 2 - s, cy - h / 2), (cx - w / 2 - s, cy - h / 2)]
        ax.add_patch(Polygon(pts, closed=True, fc="white", ec="black", lw=1.3, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=10, zorder=3, linespacing=1.25)

    def dec(cx, cy, w, h, text):
        pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
        ax.add_patch(Polygon(pts, closed=True, fc="white", ec="black", lw=1.3, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=10, zorder=3, linespacing=1.25)

    def line(xs, ys):
        ax.plot(xs, ys, color="black", lw=1.3, solid_capstyle="butt", zorder=1)

    def arr(p1, p2):
        _arrow(ax, p1, p2, color="black", lw=1.3)

    lx, rx = 3.2, 9.0
    ys = dict(start=13.2, inp=11.9, prep=10.45, init=9.1, loop=7.5, gen=5.8, cens=4.2, add=2.4)

    term(lx, ys["start"], 2.6, 0.8, "Начало")
    io(lx, ys["inp"], 4.6, 1.0, "Ввод корпуса текстов,\nпараметров $N$, $r_{self}$, $K_{max}$")
    proc(lx, ys["prep"], 4.8, 1.1, "Предобработка, TF-IDF + SVD,\nструктурные признаки, L2-норма")
    proc(lx, ys["init"], 4.8, 0.9, "Формирование Self (ham),\n$D = \\{\\}$, $k = 0$")
    dec(lx, ys["loop"], 4.8, 1.5, "$|D| < N$ и\n$k < K_{max}$?")
    proc(lx, ys["gen"], 4.8, 1.1, "$k = k + 1$; генерация\nкандидата $c$, расчёт $d_{min}(c, Self)$")
    dec(lx, ys["cens"], 4.2, 1.3, "$d_{min} > r_{self}$?")
    proc(lx, ys["add"], 4.8, 1.2, "$r_d = d_{min} - r_{self}$;\nесли нет перекрытия:\nдобавить $(c, r_d)$ в $D$")

    arr((lx, ys["start"] - 0.4), (lx, ys["inp"] + 0.5))
    arr((lx, ys["inp"] - 0.5), (lx, ys["prep"] + 0.55))
    arr((lx, ys["prep"] - 0.55), (lx, ys["init"] + 0.45))
    arr((lx, ys["init"] - 0.45), (lx, ys["loop"] + 0.75))
    arr((lx, ys["loop"] - 0.75), (lx, ys["gen"] + 0.55))
    _label(ax, lx + 0.4, 6.4, "Да")
    arr((lx, ys["gen"] - 0.55), (lx, ys["cens"] + 0.65))
    arr((lx, ys["cens"] - 0.65), (lx, ys["add"] + 0.6))
    _label(ax, lx + 0.4, 3.3, "Да")

    back_x = 0.45
    line([lx - 2.1, back_x], [ys["cens"], ys["cens"]])
    line([back_x, back_x], [ys["cens"], ys["loop"]])
    arr((back_x, ys["loop"]), (lx - 2.4, ys["loop"]))
    _label(ax, 0.95, ys["cens"] + 0.35, "Нет")
    line([lx, lx], [ys["add"] - 0.6, 1.2])
    line([lx, back_x + 0.0], [1.2, 1.2])
    line([back_x, back_x], [1.2, ys["cens"]])

    r_io, r_gen, r_dec = ys["loop"], 5.75, 3.85
    io(rx, r_io, 3.4, 1.0, "Ввод тестового\nсообщения $x$")
    proc(rx, r_gen, 3.6, 1.3, "Векторизация $x$,\nрасчёт $d(x, c_i)$\nдля всех $(c_i, r_i)$ из $D$")
    dec(rx, r_dec, 3.8, 1.5, "Найдётся $i$:\n$d(x, c_i) \\leq r_i$?")
    proc(rx, 2.25, 3.2, 0.9, "Метка: СПАМ\n(Non-Self)")
    proc(rx, 0.9, 3.2, 0.9, "Метка: Обычное\n(Self)")
    term(lx, 0.1, 2.6, 0.7, "Конец")

    arr((lx + 2.4, ys["loop"]), (rx - 1.7, ys["loop"]))
    _label(ax, lx + 3.0, ys["loop"] + 0.3, "Нет")
    arr((rx, r_io - 0.5), (rx, r_gen + 0.65))
    arr((rx, r_gen - 0.65), (rx, r_dec + 0.75))
    arr((rx, r_dec - 0.75), (rx, 2.7))
    _label(ax, rx + 0.4, 2.95, "Да")

    out_x = 11.4
    line([rx + 1.9, out_x], [r_dec, r_dec])
    line([out_x, out_x], [r_dec, 0.9])
    arr((out_x, 0.9), (rx + 1.6, 0.9))
    _label(ax, rx + 2.65, r_dec + 0.3, "Нет")

    line([rx - 1.6, 6.0], [2.25, 2.25])
    line([6.0, 6.0], [2.25, 0.1])
    arr((6.0, 0.1), (lx + 1.3, 0.1))
    line([rx - 1.6, 6.0], [0.9, 0.9])

    _save(fig, "fig3_flowchart.png")


def draw_rself_curve(results: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    rs = [d["r_self"] for d in results]
    best = max(results, key=lambda d: d["f1"])["r_self"]
    styles = [
        ("accuracy", "Accuracy", "o", "#1F77B4", 1.9),
        ("precision", "Precision", "s", "#FF7F0E", 1.9),
        ("recall", "Recall", "^", "#2CA02C", 1.9),
        ("f1", "F1-score", "D", RED, 2.5),
    ]
    for key, name, marker, color, lw in styles:
        ax.plot(rs, [d[key] for d in results], marker=marker, lw=lw, ms=6.5, color=color, label=name)
    ax.axvline(best, color="gray", linestyle="--", lw=1.2, label=f"Оптимум $r_{{self}} = {best:.2f}$")
    ax.set_xlabel("Радиус самотолерантности $r_{self}$")
    ax.set_ylabel("Значение метрики")
    ax.set_xlim(0, max(rs) + 0.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, columnspacing=1.2, handlelength=1.8)
    plt.tight_layout()
    _save(fig, "fig4_rself_metrics.png")


def draw_detectors_curve(results: list[dict]) -> None:
    fig, ax1 = plt.subplots(figsize=(7.4, 4.9))
    ns = [d["n_actual"] for d in results]
    l1 = ax1.plot(ns, [d["f1"] for d in results], marker="o", lw=2.2, ms=7, color=NAVY, label="F1-score")
    l2 = ax1.plot(ns, [d["accuracy"] for d in results], marker="s", lw=1.9, ms=6.5, ls="--", color=GREEN, label="Accuracy")
    ax1.set_xlabel("Количество детекторов $N$")
    ax1.set_ylabel("Значение метрики (Accuracy, F1-score)")
    ax1.set_ylim(0.75, 1.0)
    ax1.set_xlim(0, max(ns) * 1.05)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    l3 = ax2.plot(ns, [d["train_time"] for d in results], marker="^", lw=2.0, ms=7, color="#C0392B", label="Время обучения, с")
    ax2.set_ylabel("Время обучения, с", color="#C0392B")
    ax2.tick_params(axis="y", labelcolor="#C0392B")
    ax2.set_ylim(0, max(d["train_time"] for d in results) * 1.12)

    handles = l1 + l2 + l3
    ax1.legend(handles, [h.get_label() for h in handles], loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    plt.tight_layout()
    _save(fig, "fig5_detectors_curve.png")


def draw_confusion_roc(cm, roc_curves: dict, aucs: dict) -> None:
    cm = np.asarray(cm)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})

    ax1.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    labels = ["Обычное\n(Self)", "Спам\n(Non-Self)"]
    ax1.set_xticks([0, 1], labels)
    ax1.set_yticks([0, 1], labels)
    ax1.set_xlabel("Предсказанный класс")
    ax1.set_ylabel("Истинный класс")
    ax1.set_title("а) Матрица ошибок V-detector", pad=10)
    total = cm.sum(axis=1, keepdims=True)
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() * 0.5
            ax1.text(j, i - 0.06, f"{cm[i, j]}", ha="center", va="center", fontsize=15, fontweight="bold", color="white" if dark else "black")
            ax1.text(j, i + 0.2, f"{cm[i, j] / total[i, 0] * 100:.1f} %", ha="center", va="center", fontsize=10, color="white" if dark else "#333333")
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.tick_params(length=0)

    colors = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"]
    inset = ax2.inset_axes([0.55, 0.1, 0.4, 0.38])
    for (name, (fpr, tpr)), color in zip(roc_curves.items(), colors):
        short = name.split(" (")[0]
        lw = 2.4 if "V-detector" in name else 1.5
        label = f"{short} (AUC = {aucs[name]:.3f})"
        ax2.plot(fpr, tpr, lw=lw, color=color, label=label)
        inset.plot(fpr, tpr, lw=lw, color=color)
    ax2.plot([0, 1], [0, 1], color="gray", ls="--", lw=1.0)
    ax2.set_xlim(-0.02, 1.0)
    ax2.set_ylim(0.0, 1.03)
    ax2.set_xlabel("Доля ложных срабатываний (FPR)")
    ax2.set_ylabel("Полнота обнаружения (TPR)")
    ax2.set_title("б) ROC-кривые классификаторов", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=9)

    inset.set_xlim(0, 0.1)
    inset.set_ylim(0.88, 1.005)
    inset.grid(True, linestyle=":", alpha=0.6)
    inset.tick_params(labelsize=8)
    inset.set_facecolor("white")
    _, connectors = ax2.indicate_inset_zoom(inset, edgecolor="gray", alpha=0.9)
    for connector in connectors:
        connector.set_visible(False)

    plt.tight_layout(w_pad=2.5)
    _save(fig, "fig6_confusion_roc.png")


def draw_static_figures() -> None:
    draw_scheme()
    draw_geometry()
    draw_flowchart()


def load_metrics(path: Path | None = None) -> dict:
    path = path or RES_DIR / "metrics.json"
    return json.loads(Path(path).read_text(encoding="utf-8"))


def draw_experiment_figures(summary: dict) -> None:
    draw_rself_curve(summary["r_self_experiment"])
    draw_detectors_curve(summary["n_detectors_experiment"])


if __name__ == "__main__":
    draw_static_figures()
    data = load_metrics()
    draw_experiment_figures(data)
