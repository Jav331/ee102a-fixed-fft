"""Build every figure from results/.

    python make_figures.py      -> report/figures/<name>.pdf (for LaTeX) and .png (preview)

Run `python -m experiments.sweep` and `python -m experiments.audio` first.
Each plot is a panel function that draws into a given Axes, so the same plot
can be saved alone or placed side by side in a report figure. Report figures
are drawn at their printed size (6.5 in wide), so the text stays readable.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from analysis import theory  # noqa: E402
from analysis.signals import DEFAULT_AMPLITUDE  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGDIR = ROOT / "report" / "figures"

# Light-mode reference palette (validated: categorical slots 1-3 all-pairs, blue ordinal ramp).
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
N_COLOR = {256: "#2a78d6", 1024: "#eb6834", 4096: "#1baf7a"}  # one color per FFT size, in every figure
B_RAMP = ("#86b6ef", "#2a78d6", "#104281")  # ordinal: light = fewer bits
ACCENT = "#6250d6"
CORE_NS = (256, 1024, 4096)
DASH = (0, (4, 3))
DOT = (0, (1, 2))
SINGLE, PAIR, STRIP = (6.0, 3.6), (6.5, 2.5), (6.5, 2.2)

INT_COLS = {"N", "B", "Bw", "stage", "trials", "overflows", "k_strong", "k_weak", "taps", "hop", "kept_bins", "L"}
STR_COLS = {"signal", "mode", "scaling", "scene", "filter"}


def style() -> None:
    plt.rcParams.update({
        "figure.figsize": SINGLE, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.size": 8.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 9.5, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "legend.frameon": False, "legend.fontsize": 7.5, "legend.labelcolor": INK2,
        "lines.linewidth": 1.5, "lines.markersize": 5, "axes.unicode_minus": True,
    })


# ---------------------------------------------------------------- data helpers

def load(name: str) -> list[dict] | None:
    path = RESULTS / name
    if not path.exists():
        print(f"skip: {path.relative_to(ROOT)} not found (run the experiments first)")
        return None
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k in STR_COLS or v is None:
                continue
            r[k] = float(v) if v != "" else float("nan")
            if k in INT_COLS:
                r[k] = int(r[k])
    return rows


def load_npz(name: str):
    path = RESULTS / name
    if not path.exists():
        print(f"skip: {path.relative_to(ROOT)} not found (run python -m experiments.audio)")
        return None
    return np.load(path)


def select(rows, key="B", **match) -> list[dict]:
    return sorted([r for r in rows if all(r[k] == v for k, v in match.items())], key=lambda r: r[key])


def col(rows, key) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=float)


def power(rows) -> float:
    return float(np.mean(col(rows, "input_power")))


# ---------------------------------------------------------------- drawing helpers

def end_labels(ax, items, gap_pt: float = 9.5) -> None:
    """Direct labels right of each series' last point, nudged apart so they never overlap.

    items: (x, y, text) tuples. Call after the axis limits are final.
    """
    items = [(x, y, t) for x, y, t in items if np.isfinite(y)]
    if not items:
        return
    ax.get_xlim(), ax.get_ylim()  # settle autoscaling before reading pixel positions
    px_per_pt = ax.figure.dpi / 72
    rows = sorted(((ax.transData.transform((x, y))[1], x, y, t) for x, y, t in items), key=lambda r: r[0])
    targets, last = [], -np.inf
    for y_px, *_ in rows:  # push up just enough to clear the label below
        last = max(y_px, last + gap_pt * px_per_pt)
        targets.append(last)
    shift = np.mean([r[0] for r in rows]) - np.mean(targets)  # re-center the stack on the data
    for (y_px, x, y, text), target in zip(rows, targets):
        ax.annotate(text, (x, y), xytext=(5, (target + shift - y_px) / px_per_pt),
                    textcoords="offset points", va="center", ha="left", color=INK2, fontsize=7.5)


def measured(ax, x, y, color, filled=True, label=None, marker="o", ms=5.0) -> None:
    ax.plot(x, y, marker, color=color, mfc=color if filled else SURFACE,
            mec=SURFACE if filled else color, mew=0.9 if filled else 1.3, ms=ms,
            ls="none", zorder=3, label=label)


def key_measured(label="measured", marker="o"):
    return Line2D([], [], marker=marker, ls="none", color=MUTED, mec=SURFACE, label=label)


def key_line(label, ls="-", lw=1.5, color=MUTED):
    return Line2D([], [], color=color, ls=ls, lw=lw, label=label)


def bits_axis(ax, right=26.6) -> None:
    ax.set_xlabel("Word length B (bits)")
    ax.xaxis.set_major_locator(FixedLocator(range(8, 25, 4)))
    ax.set_xlim(7.2, right)  # room on the right for end labels


def lsb_limit_db(B) -> np.ndarray:
    """A tone's bin after the 1/N scaling (A/2) over one output LSB."""
    return 20 * np.log10((DEFAULT_AMPLITUDE / 2) / 2.0 ** -(np.asarray(B, dtype=float) - 1))


def save(fig, name: str) -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote report/figures/{name}.pdf/.png")


def single(name, panel, *args, title=None, figsize=SINGLE):
    fig, ax = plt.subplots(figsize=figsize)
    panel(ax, *args)
    if title:
        ax.set_title(title)
    save(fig, name)


def pair(name, left, right, titles):
    fig, axes = plt.subplots(1, 2, figsize=PAIR)
    for ax, (panel, *args), t in zip(axes, (left, right), titles):
        panel(ax, *args)
        ax.set_title(t, fontsize=9)
    fig.tight_layout(w_pad=2.0)
    save(fig, name)


# ---------------------------------------------------------------- panels

def p_snr_vs_B(ax, rows, signal: str, legend=True) -> None:
    """Measured output SNR vs B for each N, with the model."""
    labels = []
    for N in CORE_NS:
        r = select(rows, signal=signal, N=N, mode="round")
        if not r:
            continue
        B, snr = col(r, "B"), col(r, "snr_arith_db")
        ax.plot(B, theory.fft_output_snr_db(B, N, power(r)), color=N_COLOR[N], zorder=2)
        measured(ax, B, snr, N_COLOR[N], label=f"N = {N}")
        labels.append((B[-1], snr[-1], f"N = {N}"))
    keys = [key_measured(), key_line("model")]
    if signal == "tone":
        Bs = np.arange(8, 25)
        ax.plot(Bs, theory.ideal_quantization_snr_db(Bs), ls=DASH, lw=1, color=MUTED, zorder=1)
        keys.append(key_line("ideal quantizer", DASH, 1))
    bits_axis(ax)
    ax.set_ylabel("Output SNR (dB)")
    if legend:
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=handles + keys if signal != "tone" else keys, loc="lower right")
    end_labels(ax, labels)


def p_snr_vs_N(ax, rows, Bs=(12, 16, 20)) -> None:
    labels = []
    for B, color in zip(Bs, B_RAMP):
        r = select(rows, key="N", signal="noise", B=B, mode="round")
        if not r:
            continue
        N, snr = col(r, "N"), col(r, "snr_arith_db")
        slope = np.polyfit(np.log2(N), snr, 1)[0]
        ax.plot(N, theory.fft_output_snr_db(B, N.astype(int), power(r)), color=color, zorder=2)
        measured(ax, N, snr, color, label=f"B = {B}")
        labels.append((N[-1], snr[-1], f"B = {B}  ({slope:+.2f} dB per doubling)".replace("-", "−")))
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([64, 128, 256, 512, 1024, 2048, 4096]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(50, 4096 * 9)
    ax.set_xlabel("FFT size N")
    ax.set_ylabel("Output SNR (dB)")
    ax.legend(handles=[key_measured(), key_line("model")], loc="lower left", ncol=2)
    end_labels(ax, labels)


def p_residuals(axes, rows) -> None:
    for ax, mode in zip(axes, ("round", "truncate")):
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        for N in CORE_NS:
            r = select(rows, signal="noise", N=N, mode=mode)
            if not r:
                continue
            B, snr, P = col(r, "B"), col(r, "snr_arith_db"), power(r)
            measured(ax, B, snr - theory.fft_output_snr_db(B, N, P, mode), N_COLOR[N], label=f"N = {N}")
            measured(ax, B, snr - theory.oppenheim_schafer_snr_db(B, N, P), N_COLOR[N], filled=False)
        ax.set_title(f"({'a' if mode == 'round' else 'b'}) {mode}", fontsize=9)
        ax.set_xlabel("Word length B (bits)")
        ax.xaxis.set_major_locator(FixedLocator(range(8, 25, 4)))
    axes[0].set_ylabel("Measured − predicted SNR (dB)")
    axes[0].set_ylim(-1.0, 0.5)
    handles, _ = axes[0].get_legend_handles_labels()
    handles += [key_measured("this model"),
                Line2D([], [], marker="o", ls="none", color=MUTED, mfc=SURFACE, mew=1.3, label="textbook model")]
    axes[1].legend(handles=handles, loc="center right")


def p_round_vs_truncate(ax, rows, N: int = 1024) -> None:
    color, labels = N_COLOR[N], []
    for mode, filled, ls in (("round", True, "-"), ("truncate", False, DASH)):
        r = select(rows, signal="noise", N=N, mode=mode)
        B, snr = col(r, "B"), col(r, "snr_arith_db")
        ax.plot(B, theory.fft_output_snr_db(B, N, power(r), mode), color=color, ls=ls, zorder=2)
        measured(ax, B, snr, color, filled=filled, label=mode)
        labels.append((B[-1], snr[-1], mode))
    r = select(rows, signal="noise", N=N, mode="round")
    B = col(r, "B")
    ax.plot(B, theory.oppenheim_schafer_snr_db(B, N, power(r)), ls=DOT, lw=1.2, color=MUTED, zorder=1)
    bits_axis(ax)
    ax.set_ylabel("Output SNR (dB)")
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [key_line("model, round"), key_line("model, truncate", DASH),
                                 key_line("textbook (no bias)", DOT, 1.2)], loc="upper left")
    end_labels(ax, labels)


def p_sfdr(ax, rows) -> None:
    r_all = [r for r in rows if r["signal"] == "tone_coherent" and r["mode"] == "round"]
    Bs = np.array(sorted({r["B"] for r in r_all}), dtype=float)
    ax.plot(Bs, lsb_limit_db(Bs), lw=1, color=INK2, zorder=1)
    ref = [np.mean([r["sfdr_input_db"] for r in r_all if r["B"] == b]) for b in Bs]
    ax.plot(Bs, ref, ls=DASH, lw=1, color=MUTED, zorder=1)
    styles = ax.legend(handles=[key_line("one output LSB", lw=1, color=INK2),
                                key_line("input quantization only", DASH, 1)], loc="upper left")
    ax.add_artist(styles)
    labels, any_inf = [], False
    for i, N in enumerate(CORE_NS):
        r = select(rows, signal="tone_coherent", N=N, mode="round")
        B, sfdr = col(r, "B"), col(r, "sfdr_db")
        fin = np.isfinite(sfdr)
        measured(ax, B[fin], sfdr[fin], N_COLOR[N], label=f"N = {N}")
        if (~fin).any():  # no non-zero spur at all: SFDR is at least the LSB limit
            any_inf = True
            measured(ax, B[~fin] + (i - 1) * 0.25, lsb_limit_db(B[~fin]), N_COLOR[N], filled=False, marker="^")
        labels.append((B[-1], sfdr[-1] if fin[-1] else lsb_limit_db(B[-1]), f"N = {N}"))
    bits_axis(ax)
    ax.set_ylabel("SFDR (dB)")
    handles, _ = ax.get_legend_handles_labels()
    if any_inf:
        handles.append(Line2D([], [], marker="^", ls="none", color=MUTED, mfc=SURFACE, mew=1.3,
                              label="no spur"))
    ax.legend(handles=handles, loc="lower right")
    end_labels(ax, labels)


def p_weak(ax, rows, mode: str = "round") -> None:
    floor = -12.0
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    labels, any_zero = [], False
    for i, N in enumerate(CORE_NS):
        r = select(rows, N=N, mode=mode)
        B, margin = col(r, "B"), col(r, "min_margin_db")
        ok = np.isfinite(margin)
        ax.plot(B[ok], margin[ok], color=N_COLOR[N], lw=1, alpha=0.6, zorder=2)
        measured(ax, B[ok], margin[ok], N_COLOR[N], label=f"N = {N}")
        if (~ok).any():  # the weak-tone bin rounded to exactly zero; jitter x so all N stay visible
            any_zero = True
            measured(ax, B[~ok] + (i - 1) * 0.25, np.full((~ok).sum(), floor), N_COLOR[N],
                     filled=False, marker="v")
        labels.append((B[-1], margin[-1], f"N = {N}"))
        always = [b for b in B if all(rr["detect_rate"] == 1 for rr in r if rr["B"] >= b)]
        print(f"  weak tone, N={N}: detected in every trial for B >= {int(min(always)) if always else 'none'}")
    ax.annotate("detection threshold", (26.4, 0), xytext=(0, 3), textcoords="offset points",
                color=INK2, fontsize=7, va="bottom", ha="right")
    bits_axis(ax)
    ax.set_ylim(bottom=floor - 6)
    ax.set_ylabel("Weak-tone margin (dB, worst trial)")
    handles, _ = ax.get_legend_handles_labels()
    if any_zero:
        handles.append(Line2D([], [], marker="v", ls="none", color=MUTED, mfc=SURFACE, mew=1.3,
                              label="weak bin rounds to 0"))
    ax.legend(handles=handles, loc="upper left")
    end_labels(ax, labels)


def p_stage_exact(ax, rows) -> None:
    style_of = {"noise": (INK2, "o", "white noise"), "tone": (MUTED, "s", "off-bin tone"),
                "tone_coherent": (ACCENT, "D", "on-bin tone")}
    labels = []
    for signal, (color, marker, name) in style_of.items():
        r = select(rows, key="stage", signal=signal)
        st, fr = col(r, "stage"), col(r, "exact_fraction")
        ax.plot(st, fr, color=color, lw=1, alpha=0.7, zorder=2)
        measured(ax, st, fr, color, marker=marker, label=name)
        labels.append((st[-1], fr[-1], name))
    st = np.arange(1, int(max(r["stage"] for r in rows)) + 1)
    ax.plot(st, [theory.trivial_fraction(s) / 2 for s in st], ls=DASH, lw=1, color=MUTED, zorder=1,
            label="busy-signal model (ties in trivial butterflies)")
    ax.set_xlabel("Stage")
    ax.set_ylabel("Fraction of roundings that are exact")
    ax.set_ylim(-0.03, 1.05)
    ax.xaxis.set_major_locator(FixedLocator(range(1, int(st[-1]) + 1)))
    ax.set_xlim(0.6, st[-1] + 2.4)
    ax.legend(loc="center right")
    end_labels(ax, labels)


def p_twiddle(ax, rows) -> None:
    labels = []
    for N in sorted({r["N"] for r in rows}):
        r = select(rows, key="Bw", N=N)
        Bw, snr, B = col(r, "Bw"), col(r, "snr_arith_db"), r[0]["B"]
        ax.plot(Bw, [theory.fft_output_snr_db(B, N, power(r), twiddle_bits=int(b)) for b in Bw],
                color=N_COLOR.get(N, INK2), zorder=2)
        measured(ax, Bw, snr, N_COLOR.get(N, INK2), label=f"N = {N}")
        labels.append((Bw[-1], snr[-1], f"N = {N}"))
    ax.set_xlabel("Twiddle ROM width Bw (bits)")
    ax.set_ylabel("Output SNR (dB)")
    ax.set_xlim(5.4, rows[0]["B"] + 2.8)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [key_measured(), key_line("model")], loc="lower right")
    end_labels(ax, labels)


def p_organ_psd(ax, d) -> None:
    f = d["f"]
    ax.plot(f, 10 * np.log10(d["input"]), color=MUTED, lw=0.9, ls=DASH, zorder=1)
    ax.plot(f, 10 * np.log10(d["float"]), color=INK, lw=1.0, zorder=3)
    labels = [(f[-1], 10 * np.log10(d["input"][-1]), "input"), (f[-1], 10 * np.log10(d["float"][-1]), "float")]
    for B, color in zip((8, 12, 16), B_RAMP):
        y = 10 * np.log10(d[f"B{B}"])
        ax.plot(f, y, color=color, lw=1.0, zorder=2)
        labels.append((f[-1], y[-1], f"B = {B}"))
    ax.axvline(float(d["cutoff"]), color=INK2, lw=0.8, ls=DASH)
    ax.set_xlim(0, f[-1] * 1.22)
    ax.set_ylim(-230, -10)
    ax.annotate("cutoff", (float(d["cutoff"]), -10), xytext=(3, -3), textcoords="offset points",
                va="top", fontsize=7, color=INK2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB/Hz)")
    end_labels(ax, labels)


def p_filter_snr(ax, fc, fm) -> None:
    labels = []
    for N in CORE_NS:
        r = select(fc, N=N)
        B = col(r, "B")
        ax.plot(B, col(r, "theory_db"), color=N_COLOR[N], zorder=2)
        measured(ax, B, col(r, "snr_arith_db"), N_COLOR[N])
        labels.append((B[-1], r[-1]["snr_arith_db"], f"N = {N}"))
    r = select(fm)
    B = col(r, "B")
    ax.plot(B, col(r, "theory_db"), color=INK2, zorder=2)
    measured(ax, B, col(r, "snr_arith_db"), INK2, marker="D", ms=4.5)
    labels.append((B[-1], r[-1]["snr_arith_db"], "N = 65536"))
    bits_axis(ax, right=27.8)
    ax.set_ylabel("Filter output SNR (dB)")
    ax.legend(handles=[key_measured("organ, overlap-add"), key_measured("F major, one FFT", "D"),
                       key_line("model")], loc="upper left")
    end_labels(ax, labels)


def kilo_ticks(axis) -> None:
    """Readable log-axis ticks: 2k, 5k, 10k, ... instead of 2x10^3."""
    from matplotlib.ticker import FixedLocator as FL, FuncFormatter as FF, NullFormatter
    axis.set_major_locator(FL([1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6]))
    axis.set_major_formatter(FF(lambda v, _: f"{v / 1000:g}k"))
    axis.set_minor_formatter(NullFormatter())


def p_hw_cells(ax, rows) -> None:
    """Gate count vs word length, with the fitted power law."""
    labels = []
    for key, color, marker, name in (("butterfly_cells", INK2, "o", "butterfly"),
                                     ("fft16_cells", ACCENT, "D", "16-point FFT")):
        B, c = col(rows, "B"), col(rows, key)
        alpha = np.polyfit(np.log(B), np.log(c), 1)[0]
        ax.plot(B, c, color=color, lw=1, alpha=0.7, zorder=2)
        measured(ax, B, c, color, marker=marker)
        labels.append((B[-1], c[-1], f"{name} ($\\propto B^{{{alpha:.1f}}}$)"))
    ax.set_yscale("log")
    kilo_ticks(ax.yaxis)
    ax.set_xlabel("Word length B (bits)")
    ax.set_ylabel("Gates (Yosys, generic cells)")
    ax.xaxis.set_major_locator(FixedLocator(range(8, 25, 4)))
    ax.set_xlim(7.2, 34)
    end_labels(ax, labels)


def p_hw_tradeoff(ax, rows) -> None:
    """Accuracy vs hardware cost for the 16-point FFT; each point is one word length."""
    c, snr, B = col(rows, "fft16_cells"), col(rows, "fft16_snr_db"), col(rows, "B")
    ax.plot(c, snr, color=ACCENT, lw=1, alpha=0.7, zorder=2)
    measured(ax, c, snr, ACCENT, marker="D")
    for x, y, b in zip(c, snr, B):
        ax.annotate(f"B = {int(b)}", (x, y), xytext=(6, -3), textcoords="offset points", ha="left",
                    va="top", fontsize=7, color=INK2)
    ax.set_xscale("log")
    kilo_ticks(ax.xaxis)
    ax.set_xlim(c.min() / 1.15, c.max() * 1.6)
    ax.set_xlabel("Gates for the 16-point FFT")
    ax.set_ylabel("Output SNR (dB)")


def chord_figure(d) -> None:
    Bs = (8, 12, 16)
    fig, axes = plt.subplots(len(Bs), 1, figsize=(6.5, 3.35), sharex=True, sharey=True)
    f, ref = d["f"], d["float"]
    band = f <= 1600
    for ax, B, color in zip(axes, Bs, B_RAMP):
        fx = d[f"B{B}"].astype(float)
        fx[fx < -230] = np.nan  # bins that rounded to exactly 0: nothing to plot
        ax.plot(f[band], ref[band], color=MUTED, lw=0.7, zorder=2)
        ax.plot(f[band], fx[band], color=color, lw=1.0, zorder=3)
        lsb_db = 20 * np.log10(2.0 ** -(B - 1))
        ax.axhline(lsb_db, color=INK2, lw=0.8, ls=DASH, zorder=1)
        ax.annotate(f"one output LSB ({lsb_db:.0f} dB)".replace("-", "−"), (1595, lsb_db), xytext=(0, 3),
                    textcoords="offset points", ha="right", va="bottom", fontsize=7, color=INK2)
        ax.set_title(f"B = {B}", loc="left", fontsize=8.5, pad=2)
        for note in d["notes"]:
            ax.axvline(note, color=GRID, lw=0.8, zorder=0)
        ax.set_ylim(-140, -10)
        ax.set_ylabel("dB")
    for note, name in zip(d["notes"], ("C4", "E4", "G4")):
        axes[0].annotate(name, (note, -10), xytext=(0, 2), textcoords="offset points", ha="center",
                         va="bottom", fontsize=7, color=INK2, annotation_clip=False)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.95))
    fig.legend(handles=[key_line("float FFT", lw=0.7), key_line("fixed-point FFT (bins that round to 0 not drawn)",
                                                                 lw=1.0, color=B_RAMP[1])],
               loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=2)
    save(fig, "chord_spectra")


def residuals_figure(rows) -> None:
    fig, axes = plt.subplots(1, 2, figsize=PAIR)
    p_residuals(axes, rows)
    fig.tight_layout(w_pad=2.0)
    save(fig, "theory_residuals")


# ---------------------------------------------------------------- extensions: BFP, altimeter, 2-D

def p_bfp_vs_N(ax, rows, B: int = 16) -> None:
    """1-D white-noise SNR vs N at fixed B: fixed scaling vs BFP, round vs round_even."""
    labels = []
    specs = [
        ("bfp", "round_even", N_COLOR[256], "D", True, DASH, "BFP, round-even"),
        ("bfp", "round", N_COLOR[4096], "o", True, "-", "BFP, round"),
        ("fixed", "round_even", ACCENT, "D", False, DASH, "fixed, round-even"),
        ("fixed", "round", N_COLOR[1024], "o", True, "-", "fixed, round"),
        ("fixed", "truncate", MUTED, "s", False, DOT, "fixed, truncate"),
    ]
    for scaling, mode, color, marker, filled, ls, label in specs:
        r = select(rows, key="N", signal="noise", scaling=scaling, mode=mode, B=B)
        if not r:
            continue
        N, snr, th = col(r, "N"), col(r, "snr_arith_db"), col(r, "theory_db")
        ax.plot(N, th, color=color, ls=ls, lw=1.3, zorder=2)
        measured(ax, N, snr, color, filled=filled, marker=marker, ms=4.5)
        slope = np.polyfit(np.log2(N), snr, 1)[0]
        if mode == "round" or (scaling == "bfp" and mode == "round_even") or mode == "truncate":
            tag = f"{label} ({slope:+.1f} dB/2x)".replace("-", "−") if mode == "round" else label
            labels.append((N[-1], snr[-1], tag))
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([64, 256, 1024, 4096]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(48, 4096 * 14)
    ax.set_ylim(37, 84)
    ax.set_xlabel("FFT size N")
    ax.set_ylabel("Output SNR (dB)")
    ax.legend(handles=[key_measured(), key_line("model")], loc="lower left", ncol=1)
    end_labels(ax, labels, gap_pt=8.5)


def p_bfp_weak(ax, rows, N: int = 1024) -> None:
    """Weak tone (-60 dB below 8-tone broadband interferer) margin: fixed vs BFP."""
    floor = -14.0
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    labels, any_zero = [], False
    for scaling, color, marker, name in (
        ("bfp", N_COLOR[4096], "D", "BFP"),
        ("fixed", N_COLOR[1024], "o", "fixed scaling"),
    ):
        r = select(rows, scene="multitone", scaling=scaling, N=N)
        if not r:
            continue
        B, margin = col(r, "B"), col(r, "min_margin_db")
        ok = np.isfinite(margin)
        ax.plot(B[ok], margin[ok], color=color, lw=1.2, alpha=0.8, zorder=2)
        measured(ax, B[ok], margin[ok], color, marker=marker, label=name)
        if (~ok).any():
            any_zero = True
            measured(ax, B[~ok], np.full((~ok).sum(), floor), color, filled=False, marker="v")
        if ok.any():
            labels.append((B[ok][-1], margin[ok][-1], name))
    ax.annotate("detection threshold", (22.7, 0), xytext=(0, 3), textcoords="offset points",
                color=INK2, fontsize=7, va="bottom", ha="right")
    ax.set_xlabel("Word length B (bits)")
    ax.xaxis.set_major_locator(FixedLocator(range(8, 21, 2)))
    ax.set_xlim(7.4, 23.4)
    ax.set_ylim(bottom=floor - 5)
    ax.set_ylabel("Weak-tone margin (dB, worst trial)")
    handles = [key_measured("BFP", "D"), key_measured("fixed scaling", "o")]
    if any_zero:
        handles.append(Line2D([], [], marker="v", ls="none", color=MUTED, mfc=SURFACE, mew=1.3,
                              label="weak bin rounds to 0"))
    ax.legend(handles=handles, loc="upper left")
    end_labels(ax, labels)


def p_alt_pulse_err(ax, rows) -> None:
    """Pulse altimeter RMS range error (mm): whole-sample vs parabolic, fixed vs BFP."""
    # Reference whole-sample quantization floor: c/(2*fs*sqrt(12)) = 1.03 mm
    ax.axhline(1.03, color=MUTED, lw=0.9, ls=DOT, zorder=1)
    ax.annotate("whole-sample grid (1.03 mm)", (20.3, 1.03), xytext=(0, -3),
                textcoords="offset points", ha="right", va="top", fontsize=6.8, color=MUTED)
    for scaling, color, marker, name in (
        ("fixed", N_COLOR[1024], "o", "fixed (parabolic)"),
        ("bfp", N_COLOR[4096], "D", "BFP (parabolic)"),
    ):
        r = [x for x in select(rows, scaling=scaling) if x["detect_rate"] >= 0.5]
        if not r:
            continue
        B, ep, ei = col(r, "B"), col(r, "rms_err_par_mm"), col(r, "rms_err_int_mm")
        ax.plot(B, ep, color=color, lw=1.2, zorder=2)
        measured(ax, B, ep, color, marker=marker, label=name)
        if scaling == "bfp":
            ax.plot(B, ei, color=INK2, lw=0.9, ls=DASH, zorder=2)
            measured(ax, B, ei, INK2, filled=False, marker="s", ms=4.0, label="whole-sample")
    ax.set_yscale("log")
    ax.set_xlabel("Word length B (bits)")
    ax.set_ylabel("RMS range error (mm)")
    ax.xaxis.set_major_locator(FixedLocator(range(8, 21, 2)))
    ax.set_xlim(7.5, 20.8)
    ax.set_ylim(0.055, 2.6)
    ax.legend(loc="lower left", fontsize=7.0)


def p_alt_fmcw_margin(ax, rows) -> None:
    """FMCW beat-FFT weak-wall detection margin (dB) vs B: fixed vs BFP."""
    floor = -8.0
    ax.axhline(3.0, color=INK2, lw=0.8, ls=DASH, zorder=1)
    ax.annotate("3 dB threshold", (20.4, 3.0), xytext=(0, 3), textcoords="offset points",
                ha="right", va="bottom", fontsize=7, color=INK2)
    any_zero = False
    for scaling, color, marker, name in (
        ("bfp", N_COLOR[4096], "D", "BFP"),
        ("fixed", N_COLOR[1024], "o", "fixed scaling"),
    ):
        r = select(rows, scaling=scaling)
        B, m = col(r, "B"), col(r, "median_margin_db")
        ok = np.isfinite(m)
        ax.plot(B[ok], m[ok], color=color, lw=1.2, zorder=2)
        measured(ax, B[ok], m[ok], color, marker=marker, label=name)
        if (~ok).any():
            any_zero = True
            measured(ax, B[~ok], np.full((~ok).sum(), floor), color, filled=False, marker="v")
    ax.set_xlabel("Word length B (bits)")
    ax.set_ylabel("Beat-peak margin (dB, median)")
    ax.xaxis.set_major_locator(FixedLocator(range(8, 21, 2)))
    ax.set_xlim(7.5, 20.8)
    ax.set_ylim(floor - 4, 35)
    handles, _ = ax.get_legend_handles_labels()
    if any_zero:
        handles.append(Line2D([], [], marker="v", ls="none", color=MUTED, mfc=SURFACE, mew=1.3,
                              label="wall bin rounds to 0"))
    ax.legend(handles=handles, loc="lower right", fontsize=7.0)


def altimeter_spectra_figure(d) -> None:
    """Side-by-side waveforms: two-wall pulse correlation (B=12) and FMCW beat spectrum (B=10)."""
    fig, axes = plt.subplots(1, 2, figsize=PAIR)

    # (a) Pulse correlation at B = 12: two walls at 1.50 m and 2.00 m
    ax = axes[0]
    h = d["pulse_h_axis"]
    sel = (h >= 0.8) & (h <= 2.4)
    ax.plot(h[sel], d["pulse_fixed_B12"][sel], color=N_COLOR[1024], lw=0.8, alpha=0.85, label="fixed (B=12)")
    ax.plot(h[sel], d["pulse_bfp_B12"][sel], color=N_COLOR[4096], lw=0.9, label="BFP (B=12)")
    for w in (1.50, 2.00):
        ax.axvline(w, color=INK2, lw=0.7, ls=DASH, zorder=1)
    ax.set_xlim(0.8, 2.4)
    ax.set_ylim(-0.065, 0.065)
    ax.set_xlabel("Height h (m)")
    ax.set_ylabel("Correlation (direct = 1)")
    ax.set_title("(a) pulse correlation, B = 12 (walls at 1.5, 2.0 m)", fontsize=8.8)
    ax.legend(loc="upper right")

    # (b) FMCW beat spectrum at B = 10: strong clutter at 0.38 m, weak wall at 2.00 m
    ax = axes[1]
    hf = d["fmcw_h"]
    sel = (hf >= 0.15) & (hf <= 2.6)
    eps = 1e-9
    ref = 20 * np.log10(np.maximum(d["fmcw_float"][sel], eps))
    fix = 20 * np.log10(np.maximum(d["fmcw_fixed_B10"][sel], eps))
    bfp = 20 * np.log10(np.maximum(d["fmcw_bfp_B10"][sel], eps))
    fix[d["fmcw_fixed_B10"][sel] == 0] = np.nan
    bfp[d["fmcw_bfp_B10"][sel] == 0] = np.nan
    ax.plot(hf[sel], ref, color=MUTED, lw=0.7, label="float")
    ax.plot(hf[sel], fix, color=N_COLOR[1024], lw=1.0, label="fixed (B=10)")
    ax.plot(hf[sel], bfp, color=N_COLOR[4096], lw=1.0, label="BFP (B=10)")
    ax.axvline(2.00, color=INK2, lw=0.7, ls=DASH, zorder=1)
    ax.annotate("wall (2.0 m)", (2.00, -18), xytext=(-4, 0), textcoords="offset points",
                ha="right", va="top", fontsize=7, color=INK2)
    ax.set_ylim(-100, -15)
    ax.set_xlabel("Height h (m)")
    ax.set_ylabel("Beat spectrum (dB)")
    ax.set_title("(b) FMCW beat spectrum, B = 10 (weak wall at 2.0 m)", fontsize=8.8)
    ax.legend(loc="lower left")

    fig.tight_layout(w_pad=2.0)
    save(fig, "altimeter_spectra")


def p_fft2_vs_N(ax, rows, B: int = 16) -> None:
    """2-D N x N FFT output SNR vs N at B=16: fixed scaling (-6 dB/doubling) vs 2-D BFP."""
    labels = []
    for scaling, mode, color, marker, ls, name in (
        ("bfp", "round", N_COLOR[4096], "D", "-", "2-D BFP, round"),
        ("bfp", "truncate", N_COLOR[256], "s", DASH, "2-D BFP, truncate"),
        ("fixed", "round", N_COLOR[1024], "o", "-", "2-D fixed, round"),
        ("fixed", "truncate", MUTED, "s", DASH, "2-D fixed, truncate"),
    ):
        r = select(rows, key="N", scaling=scaling, mode=mode, B=B)
        if not r:
            continue
        N, snr, th = col(r, "N"), col(r, "snr_arith_db"), col(r, "theory_db")
        ax.plot(N, th, color=color, ls=ls, lw=1.3, zorder=2)
        measured(ax, N, snr, color, marker=marker, ms=4.5)
        slope = np.polyfit(np.log2(N), snr, 1)[0]
        tag = f"{name} ({slope:+.1f} dB/2x)".replace("-", "−") if mode == "round" else name
        labels.append((N[-1], snr[-1], tag))
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([16, 32, 64, 128, 256]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(13, 256 * 14)
    ax.set_ylim(25, 81)
    ax.set_xlabel("2-D image side N (N × N FFT)")
    ax.set_ylabel("Output SNR (dB)")
    ax.legend(handles=[key_measured(), key_line("2-D model")], loc="lower left", ncol=1)
    end_labels(ax, labels, gap_pt=8.5)


def p_deblur_snr(ax, rows) -> None:
    """2-D motion deblurring SNR vs B: naive inverse vs Wiener, fixed vs 2-D BFP."""
    for flt, scaling, color, marker, ls, name in (
        ("naive", "bfp", N_COLOR[4096], "D", "-", "naive, BFP"),
        ("naive", "fixed", N_COLOR[1024], "o", "-", "naive, fixed"),
        ("wiener", "bfp", N_COLOR[256], "s", DASH, "Wiener, BFP"),
        ("wiener", "fixed", ACCENT, "^", DASH, "Wiener, fixed"),
    ):
        r = select(rows, filter=flt, scaling=scaling)
        if not r:
            continue
        B, snr = col(r, "B"), col(r, "snr_vs_sharp_db")
        ax.plot(B, snr, color=color, ls=ls, lw=1.2, zorder=2)
        measured(ax, B, snr, color, marker=marker, ms=4.3, label=name)
    ax.axhline(rows[0]["float_snr_db"], color=MUTED, lw=0.8, ls=DOT, zorder=1)
    ax.annotate("float naive ceiling (23.4 dB)", (8.0, rows[0]["float_snr_db"]), xytext=(2, 2),
                textcoords="offset points", ha="left", va="bottom", fontsize=6.8, color=MUTED)
    bits_axis(ax, right=24.8)
    ax.set_ylim(-12, 27)
    ax.set_ylabel("Deblurred SNR vs sharp (dB)")
    ax.legend(loc="lower right", fontsize=7.0)


def deblur_grid_figure(d) -> None:
    """Visual 128x128 motion deblurring comparison (L=9 box blur, sinc zeros)."""
    panels = [
        ("sharp", "Ground truth"),
        ("blurred", "Blurred (L = 9)"),
        ("naive_fixed_B12", "Naive, fixed B=12"),
        ("wiener_fixed_B12", "Wiener, fixed B=12"),
        ("naive_bfp_B14", "Naive, BFP B=14") if "naive_bfp_B14" in d else ("naive_bfp_B16", "Naive, BFP B=16"),
    ]
    # Use B=12 BFP naive vs B=12 fixed naive & Wiener for apples-to-apples 12-bit comparison!
    panels[-1] = ("naive_bfp_B12", "Naive, BFP B=12")
    fig, axes = plt.subplots(1, 5, figsize=(6.5, 1.75))
    vmin, vmax = float(d["sharp"].min()), float(d["sharp"].max())
    for ax, (key, title) in zip(axes, panels):
        img = np.clip(d[key], vmin, vmax)
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=7.8, loc="center", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(AXIS)
            sp.set_linewidth(0.6)
    fig.tight_layout(w_pad=0.6)
    save(fig, "deblur_grid")


# ---------------------------------------------------------------- main

def main() -> int:
    style()
    sweep, weak = load("sweep.csv"), load("weak_tone.csv")
    exact, tw = load("stage_exact.csv"), load("twiddle.csv")
    fc, fm = load("fastconv.csv"), load("fmajor.csv")
    chord, psd = load_npz("chord_spectra.npz"), load_npz("organ_psd.npz")

    if sweep:
        # report figures
        pair("core_pair", (p_snr_vs_B, sweep, "noise"), (p_snr_vs_B, sweep, "tone"),
             ("(a) white-noise input", "(b) off-bin tone input"))
        single("snr_vs_N", p_snr_vs_N, sweep, figsize=STRIP)
        residuals_figure(sweep)
        # stand-alone versions
        single("snr_vs_B_noise", p_snr_vs_B, sweep, "noise",
               title="Output SNR vs word length (white-noise input, rounding)")
        single("snr_vs_B_tone", p_snr_vs_B, sweep, "tone",
               title="Output SNR vs word length (off-bin tone input, rounding)")
        single("round_vs_truncate", p_round_vs_truncate, sweep,
               title="Rounding vs truncation in the butterfly (N = 1024, white-noise input)")
        single("sfdr_vs_B", p_sfdr, sweep, title="Spur-free dynamic range (on-bin tone, rounding)")
    if weak:
        single("weak_tone", p_weak, weak, title="Detecting a tone 60 dB below a strong tone")
    if sweep and weak:
        pair("floor_pair", (p_sfdr, sweep), (p_weak, weak),
             ("(a) spur-free dynamic range, on-bin tone", "(b) a tone 60 dB below a strong tone"))
    if exact:
        single("stage_exact", p_stage_exact, exact, figsize=STRIP)
    if tw:
        single("twiddle", p_twiddle, tw, title="Twiddle ROM width vs output SNR (20-bit data)")
    if chord is not None:
        chord_figure(chord)
    if psd is not None:
        single("organ_psd", p_organ_psd, psd, title="Organ through a 1 kHz fixed-point low-pass (N = 1024)")
    if fc and fm:
        single("filter_snr", p_filter_snr, fc, fm, title="Fixed-point filtering SNR vs word length")
    hw = load("hw_cost.csv")
    if hw:
        pair("hw_pair", (p_hw_cells, hw), (p_hw_tradeoff, hw),
             ("(a) hardware cost vs word length", "(b) accuracy vs cost, 16-point FFT"))
    if psd is not None and fc and fm:
        pair("filter_pair", (p_organ_psd, psd), (p_filter_snr, fc, fm),
             ("(a) organ through a 1 kHz low-pass, N = 1024", "(b) filtering SNR vs word length"))

    # Extension figures (BFP, convergent rounding, radar altimeter, 2-D FFT & deblurring)
    bfp_sw, bfp_wk = load("bfp_sweep.csv"), load("bfp_weak_tone.csv")
    if bfp_sw and bfp_wk:
        pair("bfp_pair", (p_bfp_vs_N, bfp_sw), (p_bfp_weak, bfp_wk),
             ("(a) SNR vs N at B = 16 (fixed vs BFP)", "(b) weak tone (−60 dB below 8-tone jammer)"))
    alt_p, alt_f = load("altimeter_pulse.csv"), load("altimeter_fmcw.csv")
    if alt_p and alt_f:
        pair("altimeter_pair", (p_alt_pulse_err, alt_p), (p_alt_fmcw_margin, alt_f),
             ("(a) pulse altimeter RMS range error (N = 4096)", "(b) FMCW weak-wall detection margin"))
    alt_ex = load_npz("altimeter_example.npz")
    if alt_ex is not None:
        altimeter_spectra_figure(alt_ex)
    f2_sw, deb = load("fft2_sweep.csv"), load("deblur.csv")
    if f2_sw and deb:
        pair("fft2_pair", (p_fft2_vs_N, f2_sw), (p_deblur_snr, deb),
             ("(a) 2-D N × N FFT SNR at B = 16", "(b) 2-D motion deblurring (128 × 128, L = 9)"))
    deb_ex = load_npz("deblur_examples.npz")
    if deb_ex is not None:
        deblur_grid_figure(deb_ex)
    return 0


if __name__ == "__main__":
    sys.exit(main())
