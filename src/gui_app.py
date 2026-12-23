from __future__ import annotations

import csv
import re
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from tkinter import font as tkfont

from engine import SpamFilter, TrainReport, Verdict
from immune_classifier import (
    BEST_MUTATION_MULTIPLIER,
    BEST_MUTATION_SCALE,
    BEST_N_DETECTORS,
    BEST_OVERLAP_FACTOR,
    BEST_P_GUIDED,
    BEST_R_SELF,
)
from main import DEFAULT_DATASET

SPAM_EXAMPLE = (
    "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! "
    "Txt the word CLAIM to No: 81010 now! www.dbuk.net"
)
HAM_EXAMPLE = "Hey, are we still meeting at the library at 5pm to review the coursework?"

PALETTE = {
    "bg": "#F5F6F8",
    "card": "#FFFFFF",
    "input_bg": "#F9FAFB",
    "border": "#E5E7EB",
    "border_strong": "#D1D5DB",
    "text": "#111827",
    "text_soft": "#374151",
    "muted": "#6B7280",
    "primary": "#1E293B",
    "primary_hover": "#334155",
    "primary_disabled": "#CBD5E1",
    "chip_bg": "#F3F4F6",
    "chip_hover": "#E5E7EB",
    "spam_bg": "#FEF2F2",
    "spam_border": "#FECACA",
    "spam_fg": "#B91C1C",
    "spam_accent": "#DC2626",
    "ham_bg": "#ECFDF5",
    "ham_border": "#A7F3D0",
    "ham_fg": "#047857",
    "ham_accent": "#059669",
    "idle_bg": "#F1F5F9",
    "idle_border": "#E2E8F0",
    "idle_fg": "#475569",
    "idle_dot": "#94A3B8",
    "ok_dot": "#10B981",
}


def pick_font_family() -> str:
    try:
        available = set(tkfont.families())
    except tk.TclError:
        return "DejaVu Sans"
    for name in ("Inter", "Segoe UI", "SF Pro Text", "Helvetica Neue", "Ubuntu", "DejaVu Sans"):
        if name in available:
            return name
    return "TkDefaultFont"


def draw_rounded_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, r: float, **kwargs) -> int:
    r = max(0.0, min(r, (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    pts = [
        x1 + r, y1,
        x2 - r, y1,
        x2, y1,
        x2, y1 + r,
        x2, y2 - r,
        x2, y2,
        x2 - r, y2,
        x1 + r, y2,
        x1, y2,
        x1, y2 - r,
        x1, y1 + r,
        x1, y1,
    ]
    return canvas.create_polygon(pts, smooth=True, **kwargs)


def extract_feature_badges(text: str) -> list[tuple[str, bool]]:
    badges: list[tuple[str, bool]] = []
    if re.search(r"(https?://|www\.)", text, flags=re.I):
        badges.append(("URL-ссылка", True))
    if re.search(r"(\+?\d[\d\-\s]{6,}|\b\d{4,6}\b)", text):
        badges.append(("Номер / код", True))
    if re.search(r"[£$€₽]|prize|jackpot|free|win|won|claim|cash", text, flags=re.I):
        badges.append(("Приз / выгода", True))
    if re.search(r"urgent|now|call|txt|reply|stop", text, flags=re.I):
        badges.append(("Призыв к действию", True))
    letters = [c for c in text if c.isalpha()]
    upper_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0.0
    if upper_ratio >= 0.25:
        badges.append((f"КАПС {upper_ratio * 100:.0f}%", True))
    excl = text.count("!")
    if excl >= 2:
        badges.append((f"Восклицания ×{excl}", True))
    if not badges:
        badges.append(("Обычная лексика", False))
    badges.append((f"{len(text)} симв.", False))
    return badges[:6]


class PillButton(tk.Canvas):
    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        command,
        bg_color: str,
        hover_color: str,
        fg_color: str,
        parent_bg: str,
        border_color: str | None = None,
        font_tuple: tuple = ("Inter", 10, "normal"),
        pad_x: int = 16,
        pad_y: int = 8,
        radius: int = 10,
        full_width: bool = False,
    ) -> None:
        self._text = text
        self._command = command
        self._bg_color = bg_color
        self._hover_color = hover_color
        self._fg_color = fg_color
        self._border_color = border_color or bg_color
        self._font = tkfont.Font(font=font_tuple)
        self._radius = radius
        self._pad_x = pad_x
        self._pad_y = pad_y
        self._enabled = True
        self._hovered = False

        w = max(80, self._font.measure(text) + pad_x * 2)
        h = self._font.metrics("linespace") + pad_y * 2
        super().__init__(
            parent,
            width=w if not full_width else 10,
            height=h,
            bg=parent_bg,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self._full_width = full_width
        self.bind("<Configure>", lambda _e: self._render())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonRelease-1>", self._on_click)
        self._render()

    def set_text(self, text: str) -> None:
        self._text = text
        if not self._full_width:
            self.configure(width=max(70, self._font.measure(text) + self._pad_x * 2))
        self._render()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow")
        self._render()

    def _on_enter(self, _e) -> None:
        if self._enabled:
            self._hovered = True
            self._render()

    def _on_leave(self, _e) -> None:
        self._hovered = False
        self._render()

    def _on_click(self, e) -> None:
        if not self._enabled or self._command is None:
            return
        if 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height():
            self._command()

    def _render(self) -> None:
        self.delete("all")
        w = max(2, self.winfo_width())
        h = max(2, self.winfo_height())
        if not self._enabled:
            fill = PALETTE["primary_disabled"] if self._bg_color == PALETTE["primary"] else PALETTE["chip_bg"]
            fg = "#94A3B8"
            outline = fill
        else:
            fill = self._hover_color if self._hovered else self._bg_color
            fg = self._fg_color
            outline = self._border_color if not self._hovered else self._hover_color
        draw_rounded_rect(self, 1, 1, w - 1, h - 1, self._radius, fill=fill, outline=outline, width=1)
        self.create_text(w / 2, h / 2, text=self._text, fill=fg, font=self._font)


class StatusBadge(tk.Canvas):
    def __init__(self, parent: tk.Widget, parent_bg: str, font_tuple: tuple) -> None:
        self._font = tkfont.Font(font=font_tuple)
        self._text = "V-detector • Не обучена"
        self._active = False
        super().__init__(parent, width=220, height=30, bg=parent_bg, highlightthickness=0, bd=0)
        self.set_state("V-detector • Не обучена", active=False)

    def set_state(self, text: str, active: bool) -> None:
        self._text = text
        self._active = active
        w = self._font.measure(text) + 38
        h = 30
        self.configure(width=w, height=h)
        self.delete("all")
        bg = PALETTE["ham_bg"] if active else PALETTE["idle_bg"]
        border = PALETTE["ham_border"] if active else PALETTE["idle_border"]
        fg = PALETTE["ham_fg"] if active else PALETTE["idle_fg"]
        dot = PALETTE["ok_dot"] if active else PALETTE["idle_dot"]
        draw_rounded_rect(self, 1, 1, w - 1, h - 1, 14, fill=bg, outline=border, width=1)
        self.create_oval(12, h / 2 - 4, 20, h / 2 + 4, fill=dot, outline="")
        self.create_text(27, h / 2, text=text, fill=fg, font=self._font, anchor="w")


class CardFrame(tk.Frame):
    def __init__(self, parent: tk.Widget, bg: str | None = None, border: str | None = None, pad: int = 18) -> None:
        outer_border = border or PALETTE["border"]
        inner_bg = bg or PALETTE["card"]
        super().__init__(parent, bg=outer_border, bd=0, highlightthickness=0)
        self.body = tk.Frame(self, bg=inner_bg, bd=0, highlightthickness=0)
        self.body.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        self.inner = tk.Frame(self.body, bg=inner_bg, bd=0, highlightthickness=0)
        self.inner.pack(fill=tk.BOTH, expand=True, padx=pad, pady=pad)

    def set_colors(self, bg: str, border: str) -> None:
        self.configure(bg=border)
        self.body.configure(bg=bg)
        self.inner.configure(bg=bg)


class ImmuneSpamApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Иммунный фильтр спама • V-detector")
        self.geometry("1060x765")
        self.minsize(920, 660)
        self.configure(bg=PALETTE["bg"])

        self.family = pick_font_family()
        self.engine = SpamFilter()

        self.dataset_var = tk.StringVar(value=str(DEFAULT_DATASET))
        self.detectors_var = tk.IntVar(value=BEST_N_DETECTORS)
        self.rself_var = tk.DoubleVar(value=round(BEST_R_SELF, 4))
        self.status_var = tk.StringVar(value="Задайте параметры и обучите модель.")
        self.metric_vars = {
            "f1": tk.StringVar(value="—"),
            "precision": tk.StringVar(value="—"),
            "recall": tk.StringVar(value="—"),
            "accuracy": tk.StringVar(value="—"),
            "time": tk.StringVar(value="Модель ещё не обучена"),
        }
        self.history: list[tuple[str, float, str]] = []
        self._history_expanded = True
        self._training = False
        self._last_score: float | None = None
        self._last_verdict: Verdict | None = None
        self._last_text = ""

        self._build_layout()
        self._bind_shortcuts()
        self._set_check_enabled(False)
        self._draw_gauge(None)

    @property
    def extractor(self):
        return self.engine.extractor

    @property
    def classifier(self):
        return self.engine.classifier

    def _font(self, size: int = 10, weight: str = "normal") -> tuple:
        return (self.family, size, weight)

    def _build_layout(self) -> None:
        root_pad = tk.Frame(self, bg=PALETTE["bg"])
        root_pad.pack(fill=tk.BOTH, expand=True, padx=24, pady=(18, 16))

        header = tk.Frame(root_pad, bg=PALETTE["bg"])
        header.pack(fill=tk.X, pady=(0, 18))

        title_col = tk.Frame(header, bg=PALETTE["bg"])
        title_col.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(
            title_col,
            text="Иммунный фильтр спама",
            bg=PALETTE["bg"],
            fg=PALETTE["text"],
            font=self._font(20, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_col,
            text="Классификация SMS на базе алгоритма отрицательного отбора V-detector",
            bg=PALETTE["bg"],
            fg=PALETTE["muted"],
            font=self._font(10),
        ).pack(anchor="w", pady=(2, 0))

        self.status_badge = StatusBadge(header, PALETTE["bg"], self._font(9, "bold"))
        self.status_badge.pack(side=tk.RIGHT, anchor="center", pady=(4, 0))

        grid = tk.Frame(root_pad, bg=PALETTE["bg"])
        grid.pack(fill=tk.BOTH, expand=True)
        grid.columnconfigure(0, weight=13, uniform="col")
        grid.columnconfigure(1, weight=9, uniform="col")
        grid.rowconfigure(0, weight=1)

        left = tk.Frame(grid, bg=PALETTE["bg"])
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        right = tk.Frame(grid, bg=PALETTE["bg"])
        right.grid(row=0, column=1, sticky="nsew", padx=(12, 0))

        self._build_input_card(left)
        self._build_result_card(left)
        self._build_model_card(right)
        self._build_history_card(right)

        footer = tk.Frame(root_pad, bg=PALETTE["bg"])
        footer.pack(fill=tk.X, pady=(12, 0))
        self.footer_label = tk.Label(
            footer,
            textvariable=self.status_var,
            bg=PALETTE["bg"],
            fg=PALETTE["muted"],
            font=self._font(9),
        )
        self.footer_label.pack(side=tk.LEFT)
        tk.Label(
            footer,
            text=f"σ = {BEST_MUTATION_SCALE:.4f}  •  α = {BEST_OVERLAP_FACTOR:.4f}  •  p_guided = {BEST_P_GUIDED:.4f}  •  m = {BEST_MUTATION_MULTIPLIER:.2f}",
            bg=PALETTE["bg"],
            fg=PALETTE["muted"],
            font=self._font(8),
        ).pack(side=tk.RIGHT)

    def _build_input_card(self, parent: tk.Frame) -> None:
        card = CardFrame(parent, pad=18)
        card.pack(fill=tk.X, pady=(0, 14))
        inner = card.inner

        top = tk.Frame(inner, bg=PALETTE["card"])
        top.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            top,
            text="Проверка сообщения",
            bg=PALETTE["card"],
            fg=PALETTE["text"],
            font=self._font(12, "bold"),
        ).pack(side=tk.LEFT)

        chips = tk.Frame(top, bg=PALETTE["card"])
        chips.pack(side=tk.RIGHT)
        for label, cmd in [
            ("Спам", lambda: self._fill_example(SPAM_EXAMPLE)),
            ("Обычное", lambda: self._fill_example(HAM_EXAMPLE)),
            ("Очистить", self._clear_input),
        ]:
            btn = PillButton(
                chips,
                text=label,
                command=cmd,
                bg_color=PALETTE["chip_bg"],
                hover_color=PALETTE["chip_hover"],
                fg_color=PALETTE["text_soft"],
                parent_bg=PALETTE["card"],
                border_color=PALETTE["border"],
                font_tuple=self._font(9),
                pad_x=11,
                pad_y=5,
                radius=8,
            )
            btn.pack(side=tk.LEFT, padx=(6, 0))

        input_border = tk.Frame(inner, bg=PALETTE["border"], bd=0)
        input_border.pack(fill=tk.X)
        self.text_input = tk.Text(
            input_border,
            height=5,
            wrap=tk.WORD,
            bg=PALETTE["input_bg"],
            fg=PALETTE["text"],
            insertbackground=PALETTE["primary"],
            selectbackground="#DBEAFE",
            relief=tk.FLAT,
            bd=0,
            padx=12,
            pady=10,
            font=self._font(10),
            spacing1=2,
            spacing3=2,
        )
        self.text_input.pack(fill=tk.X, padx=1, pady=1)
        self.text_input.insert("1.0", SPAM_EXAMPLE)

        bottom = tk.Frame(inner, bg=PALETTE["card"])
        bottom.pack(fill=tk.X, pady=(12, 0))
        tk.Label(
            bottom,
            text="Ctrl+Enter — проверить сообщение",
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            font=self._font(8),
        ).pack(side=tk.LEFT, anchor="center")

        self.check_btn = PillButton(
            bottom,
            text="Проверить сообщение",
            command=self._classify_current,
            bg_color=PALETTE["primary"],
            hover_color=PALETTE["primary_hover"],
            fg_color="#FFFFFF",
            parent_bg=PALETTE["card"],
            font_tuple=self._font(10, "bold"),
            pad_x=20,
            pad_y=9,
            radius=10,
        )
        self.check_btn.pack(side=tk.RIGHT)

    def _build_result_card(self, parent: tk.Frame) -> None:
        self.result_card = CardFrame(parent, pad=18)
        self.result_card.pack(fill=tk.BOTH, expand=True)
        inner = self.result_card.inner

        tk.Label(
            inner,
            text="Результат классификации",
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            font=self._font(9, "bold"),
        ).pack(anchor="w")
        self.res_section_lbl = inner.winfo_children()[-1]

        verdict_row = tk.Frame(inner, bg=PALETTE["card"])
        verdict_row.pack(fill=tk.X, pady=(6, 4))
        self.verdict_row = verdict_row

        self.verdict_label = tk.Label(
            verdict_row,
            text="Ожидание проверки",
            bg=PALETTE["card"],
            fg=PALETTE["text"],
            font=self._font(22, "bold"),
        )
        self.verdict_label.pack(side=tk.LEFT)

        self.verdict_pill = tk.Label(
            verdict_row,
            text="—",
            bg=PALETTE["chip_bg"],
            fg=PALETTE["muted"],
            font=self._font(9, "bold"),
            padx=10,
            pady=4,
        )
        self.verdict_pill.pack(side=tk.RIGHT, anchor="center")

        self.score_subtitle = tk.Label(
            inner,
            text="Обучите модель и нажмите «Проверить сообщение».",
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            font=self._font(9),
        )
        self.score_subtitle.pack(anchor="w", pady=(0, 12))

        self.gauge_canvas = tk.Canvas(
            inner,
            height=46,
            bg=PALETTE["card"],
            highlightthickness=0,
            bd=0,
        )
        self.gauge_canvas.pack(fill=tk.X, pady=(0, 14))
        self.gauge_canvas.bind("<Configure>", lambda _e: self._draw_gauge(self._last_score))

        tk.Label(
            inner,
            text="Обнаруженные признаки текста",
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            font=self._font(8, "bold"),
        ).pack(anchor="w", pady=(0, 6))
        self.features_lbl = inner.winfo_children()[-1]

        self.features_frame = tk.Frame(inner, bg=PALETTE["card"])
        self.features_frame.pack(fill=tk.X)
        self._render_feature_chips([])

    def _build_model_card(self, parent: tk.Frame) -> None:
        card = CardFrame(parent, pad=18)
        card.pack(fill=tk.X, pady=(0, 14))
        inner = card.inner

        tk.Label(
            inner,
            text="Параметры модели",
            bg=PALETTE["card"],
            fg=PALETTE["text"],
            font=self._font(12, "bold"),
        ).pack(anchor="w", pady=(0, 12))

        params = tk.Frame(inner, bg=PALETTE["card"])
        params.pack(fill=tk.X, pady=(0, 12))
        params.columnconfigure(0, weight=1)
        params.columnconfigure(1, weight=1)

        self._build_param_input(params, "Детекторы (N)", self.detectors_var, 0, padx=(0, 8))
        self._build_param_input(params, "Радиус r_self", self.rself_var, 1, padx=(8, 0))

        self.train_btn = PillButton(
            inner,
            text="Обучить модель",
            command=self._start_training,
            bg_color=PALETTE["primary"],
            hover_color=PALETTE["primary_hover"],
            fg_color="#FFFFFF",
            parent_bg=PALETTE["card"],
            font_tuple=self._font(10, "bold"),
            pad_x=16,
            pad_y=9,
            radius=10,
            full_width=True,
        )
        self.train_btn.pack(fill=tk.X, pady=(0, 14))

        kpi_grid = tk.Frame(inner, bg=PALETTE["card"])
        kpi_grid.pack(fill=tk.X)
        kpi_grid.columnconfigure(0, weight=1, uniform="kpi")
        kpi_grid.columnconfigure(1, weight=1, uniform="kpi")

        kpis = [
            ("f1", "F1-score", 0, 0),
            ("precision", "Precision", 0, 1),
            ("recall", "Recall", 1, 0),
            ("accuracy", "Accuracy", 1, 1),
        ]
        for key, title, r, c in kpis:
            tile_outer = tk.Frame(kpi_grid, bg=PALETTE["border"], bd=0)
            tile_outer.grid(
                row=r,
                column=c,
                sticky="nsew",
                padx=(0 if c == 0 else 4, 4 if c == 0 else 0),
                pady=(0 if r == 0 else 4, 4 if r == 0 else 0),
            )
            tile = tk.Frame(tile_outer, bg=PALETTE["input_bg"], padx=10, pady=8)
            tile.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
            tk.Label(tile, text=title, bg=PALETTE["input_bg"], fg=PALETTE["muted"], font=self._font(8)).pack(anchor="w")
            tk.Label(tile, textvariable=self.metric_vars[key], bg=PALETTE["input_bg"], fg=PALETTE["text"], font=self._font(14, "bold")).pack(anchor="w", pady=(1, 0))

        tk.Label(
            inner,
            textvariable=self.metric_vars["time"],
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            font=self._font(8),
        ).pack(anchor="w", pady=(8, 10))

        actions = tk.Frame(inner, bg=PALETTE["card"])
        actions.pack(fill=tk.X)
        PillButton(
            actions,
            text="Корпус SMS…",
            command=self._choose_dataset,
            bg_color=PALETTE["chip_bg"],
            hover_color=PALETTE["chip_hover"],
            fg_color=PALETTE["text_soft"],
            parent_bg=PALETTE["card"],
            border_color=PALETTE["border"],
            font_tuple=self._font(8),
            pad_x=10,
            pad_y=5,
            radius=8,
        ).pack(side=tk.LEFT)
        PillButton(
            actions,
            text="Экспорт CSV",
            command=self._export_history,
            bg_color=PALETTE["chip_bg"],
            hover_color=PALETTE["chip_hover"],
            fg_color=PALETTE["text_soft"],
            parent_bg=PALETTE["card"],
            border_color=PALETTE["border"],
            font_tuple=self._font(8),
            pad_x=10,
            pad_y=5,
            radius=8,
        ).pack(side=tk.RIGHT)

    def _build_param_input(self, parent: tk.Frame, label: str, var: tk.Variable, col: int, padx: tuple[int, int]) -> None:
        box = tk.Frame(parent, bg=PALETTE["card"])
        box.grid(row=0, column=col, sticky="ew", padx=padx)
        tk.Label(box, text=label, bg=PALETTE["card"], fg=PALETTE["muted"], font=self._font(8, "bold")).pack(anchor="w", pady=(0, 4))
        border = tk.Frame(box, bg=PALETTE["border"], bd=0)
        border.pack(fill=tk.X)
        entry = tk.Entry(
            border,
            textvariable=var,
            bg=PALETTE["input_bg"],
            fg=PALETTE["text"],
            insertbackground=PALETTE["primary"],
            relief=tk.FLAT,
            bd=0,
            font=self._font(10, "bold"),
            justify=tk.CENTER,
        )
        entry.pack(fill=tk.X, padx=1, pady=1, ipady=6)

    def _build_history_card(self, parent: tk.Frame) -> None:
        card = CardFrame(parent, pad=16)
        card.pack(fill=tk.BOTH, expand=True)
        inner = card.inner

        hdr = tk.Frame(inner, bg=PALETTE["card"])
        hdr.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            hdr,
            text="История проверок",
            bg=PALETTE["card"],
            fg=PALETTE["text"],
            font=self._font(11, "bold"),
        ).pack(side=tk.LEFT)

        self.toggle_hist_btn = PillButton(
            hdr,
            text="Скрыть",
            command=self._toggle_history,
            bg_color=PALETTE["chip_bg"],
            hover_color=PALETTE["chip_hover"],
            fg_color=PALETTE["muted"],
            parent_bg=PALETTE["card"],
            border_color=PALETTE["border"],
            font_tuple=self._font(8),
            pad_x=9,
            pad_y=3,
            radius=7,
        )
        self.toggle_hist_btn.pack(side=tk.RIGHT)

        self.hist_container = tk.Frame(inner, bg=PALETTE["card"])
        self.hist_container.pack(fill=tk.BOTH, expand=True)
        self._render_history()

    def _toggle_history(self) -> None:
        self._history_expanded = not self._history_expanded
        if self._history_expanded:
            self.hist_container.pack(fill=tk.BOTH, expand=True)
            self.toggle_hist_btn.set_text("Скрыть")
        else:
            self.hist_container.pack_forget()
            self.toggle_hist_btn.set_text("Показать")

    def _render_history(self) -> None:
        for child in self.hist_container.winfo_children():
            child.destroy()
        if not self.history:
            tk.Label(
                self.hist_container,
                text="Проверенные сообщения появятся здесь.",
                bg=PALETTE["card"],
                fg=PALETTE["muted"],
                font=self._font(9),
            ).pack(anchor="w", pady=6)
            return

        for label, score, preview in self.history[:5]:
            is_spam = "СПАМ" in label
            row = tk.Frame(self.hist_container, bg=PALETTE["input_bg"], padx=10, pady=7)
            row.pack(fill=tk.X, pady=(0, 6))

            badge = tk.Label(
                row,
                text="СПАМ" if is_spam else "OK",
                bg=PALETTE["spam_bg"] if is_spam else PALETTE["ham_bg"],
                fg=PALETTE["spam_fg"] if is_spam else PALETTE["ham_fg"],
                font=self._font(7, "bold"),
                width=5,
                pady=2,
            )
            badge.pack(side=tk.LEFT)

            short = preview if len(preview) <= 34 else preview[:33] + "…"
            tk.Label(
                row,
                text=short,
                bg=PALETTE["input_bg"],
                fg=PALETTE["text_soft"],
                font=self._font(8),
                anchor="w",
            ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 6))

            tk.Label(
                row,
                text=f"{score:+.2f}",
                bg=PALETTE["input_bg"],
                fg=PALETTE["spam_fg"] if is_spam else PALETTE["ham_fg"],
                font=self._font(8, "bold"),
            ).pack(side=tk.RIGHT)

    def _render_feature_chips(self, badges: list[tuple[str, bool]]) -> None:
        for child in self.features_frame.winfo_children():
            child.destroy()
        bg_card = self.result_card.inner.cget("bg")
        self.features_frame.configure(bg=bg_card)
        if not badges:
            tk.Label(
                self.features_frame,
                text="Признаки будут показаны после классификации",
                bg=bg_card,
                fg=PALETTE["muted"],
                font=self._font(8),
            ).pack(anchor="w")
            return
        for text, highlight in badges:
            chip_bg = "#FEE2E2" if (highlight and self._last_verdict and self._last_verdict.is_spam) else PALETTE["chip_bg"]
            chip_fg = PALETTE["spam_fg"] if (highlight and self._last_verdict and self._last_verdict.is_spam) else PALETTE["text_soft"]
            tk.Label(
                self.features_frame,
                text=text,
                bg=chip_bg,
                fg=chip_fg,
                font=self._font(8, "bold" if highlight else "normal"),
                padx=9,
                pady=4,
            ).pack(side=tk.LEFT, padx=(0, 6), pady=(0, 4))

    def _draw_gauge(self, score: float | None) -> None:
        c = self.gauge_canvas
        bg = self.result_card.inner.cget("bg")
        c.configure(bg=bg)
        c.delete("all")
        w = max(200, c.winfo_width())
        pad = 2
        bar_y1, bar_y2 = 8, 22
        draw_rounded_rect(c, pad, bar_y1, w - pad, bar_y2, 7, fill="#E5E7EB", outline="")

        mid_x = w / 2.0
        if score is not None:
            norm = max(-1.0, min(1.0, score))
            pos_x = pad + (norm + 1.0) / 2.0 * (w - 2 * pad)
            if score >= 0.0:
                draw_rounded_rect(c, mid_x, bar_y1, max(mid_x + 8, pos_x), bar_y2, 7, fill=PALETTE["spam_accent"], outline="")
            else:
                draw_rounded_rect(c, min(mid_x - 8, pos_x), bar_y1, mid_x, bar_y2, 7, fill=PALETTE["ham_accent"], outline="")
            c.create_oval(pos_x - 7, (bar_y1 + bar_y2) / 2 - 7, pos_x + 7, (bar_y1 + bar_y2) / 2 + 7, fill="#FFFFFF", outline=PALETTE["text"], width=2)

        c.create_line(mid_x, bar_y1 - 3, mid_x, bar_y2 + 3, fill=PALETTE["text_soft"], width=1.5)

        c.create_text(pad, 36, text="Не спам (−1.0)", fill=PALETTE["muted"], font=self._font(8), anchor="w")
        c.create_text(mid_x, 36, text="Порог 0.0", fill=PALETTE["text_soft"], font=self._font(8, "bold"), anchor="center")
        c.create_text(w - pad, 36, text="Спам (+1.0)", fill=PALETTE["muted"], font=self._font(8), anchor="e")

    def _apply_result_theme(self, verdict: Verdict | None) -> None:
        if verdict is None:
            bg, border, fg = PALETTE["card"], PALETTE["border"], PALETTE["text"]
            pill_bg, pill_fg, pill_txt = PALETTE["chip_bg"], PALETTE["muted"], "—"
        elif verdict.is_spam:
            bg, border, fg = PALETTE["spam_bg"], PALETTE["spam_border"], PALETTE["spam_fg"]
            pill_bg, pill_fg, pill_txt = "#FEE2E2", PALETTE["spam_fg"], "Non-Self"
        else:
            bg, border, fg = PALETTE["ham_bg"], PALETTE["ham_border"], PALETTE["ham_fg"]
            pill_bg, pill_fg, pill_txt = "#D1FAE5", PALETTE["ham_fg"], "Self"

        self.result_card.set_colors(bg, border)
        for widget in (self.res_section_lbl, self.verdict_row, self.verdict_label, self.score_subtitle, self.features_lbl):
            widget.configure(bg=bg)
        self.verdict_label.configure(fg=fg)
        self.verdict_pill.configure(bg=pill_bg, fg=pill_fg, text=pill_txt)
        self._draw_gauge(self._last_score)

    def _bind_shortcuts(self) -> None:
        self.bind("<Control-Return>", lambda _e: self._classify_current())

    def _set_check_enabled(self, enabled: bool) -> None:
        self.check_btn.set_enabled(enabled)

    def _fill_example(self, text: str) -> None:
        self.text_input.delete("1.0", tk.END)
        self.text_input.insert("1.0", text)

    def _clear_input(self) -> None:
        self.text_input.delete("1.0", tk.END)

    def _choose_dataset(self) -> None:
        path = filedialog.askopenfilename(title="Выберите корпус SMSSpamCollection")
        if path:
            self.dataset_var.set(path)
            self.status_var.set(f"Выбран корпус: {Path(path).name}")

    def _export_history(self) -> None:
        if not self.history:
            messagebox.showinfo("Экспорт", "История проверок пуста.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(["verdict", "score", "message"])
            writer.writerows(self.history)
        self.status_var.set(f"История сохранена: {Path(path).name}")

    def _start_training(self) -> None:
        if self._training:
            return
        dataset_path = Path(self.dataset_var.get())
        if not dataset_path.is_file():
            messagebox.showerror("Ошибка", f"Файл корпуса не найден:\n{dataset_path}")
            return
        try:
            n_det = max(50, int(self.detectors_var.get()))
            r_self = float(self.rself_var.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("Ошибка", "Проверьте числовые значения N и r_self.")
            return

        self._training = True
        self.train_btn.set_enabled(False)
        self.train_btn.set_text("Обучение…")
        self._set_check_enabled(False)
        self.status_var.set(f"Обучение V-detector (N={n_det}, r_self={r_self:.4f})…")

        def worker() -> None:
            try:
                report = self.engine.train(dataset_path, n_detectors=n_det, r_self=r_self)
                self.after(0, lambda: self._on_train_done(report))
            except Exception as exc:
                self.after(0, lambda err=exc: self._on_train_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_train_done(self, report: TrainReport) -> None:
        self._training = False
        self.train_btn.set_enabled(True)
        self.train_btn.set_text("Переобучить модель")
        self._set_check_enabled(True)

        self.metric_vars["f1"].set(f"{report.f1:.4f}")
        self.metric_vars["precision"].set(f"{report.precision * 100:.1f}%")
        self.metric_vars["recall"].set(f"{report.recall * 100:.1f}%")
        self.metric_vars["accuracy"].set(f"{report.accuracy * 100:.2f}%")
        self.metric_vars["time"].set(f"Обучено {report.n_detectors} детекторов за {report.train_time:.2f} с (тест 70/15/15)")

        self.status_badge.set_state(f"V-detector • Обучена ({report.n_detectors})", active=True)
        self.status_var.set("Модель готова к проверке сообщений.")

    def _on_train_error(self, exc: Exception) -> None:
        self._training = False
        self.train_btn.set_enabled(True)
        self.train_btn.set_text("Обучить модель")
        self.status_var.set("Ошибка обучения модели.")
        messagebox.showerror("Ошибка обучения", str(exc))

    def _classify_current(self) -> None:
        if not self.engine.ready:
            return
        text = self.text_input.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo("Проверка", "Введите текст сообщения.")
            return
        verdict = self.engine.classify(text)
        self._last_score = verdict.score
        self._last_verdict = verdict
        self._last_text = text

        if verdict.is_spam:
            self.verdict_label.configure(text="СПАМ")
            self.score_subtitle.configure(
                text=f"Активация детектора: {verdict.score:+.4f} — сообщение попало в зону Non-Self."
            )
        else:
            self.verdict_label.configure(text="НЕ СПАМ")
            self.score_subtitle.configure(
                text=f"Активация детектора: {verdict.score:+.4f} — сообщение осталось в зоне Self."
            )

        self._apply_result_theme(verdict)
        self._render_feature_chips(extract_feature_badges(text))

        preview = " ".join(text.split())
        self.history.insert(0, (verdict.label, verdict.score, preview))
        self._render_history()
        self.status_var.set(f"Проверено: {verdict.label} (активация {verdict.score:+.4f})")


def main() -> None:
    app = ImmuneSpamApp()
    app.mainloop()


if __name__ == "__main__":
    main()
