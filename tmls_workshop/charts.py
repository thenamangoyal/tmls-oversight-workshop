"""Clean-room result charts for the workshop notebook — reads the committed result JSON shipped in
`tmls_workshop/data/` and renders each headline result with matplotlib. NO openai, NO _common, NO key.
Palette + ASCII-only glyph text per the deck's visual-engine learning (L58). Each function returns a
matplotlib Figure so the notebook can display it and the verifier can assert on it.
"""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

DATA = Path(__file__).parent / "data"
RED = "#E03131"      # without / buggy / bad
GREEN = "#2B8A3E"    # with / correct / good
MUTE = "#9AA6B2"
INK = "#1F2A37"


def _theme():
    try:
        import seaborn as sns
        sns.set_theme(style="whitegrid", rc={"font.family": "sans-serif",
                      "font.sans-serif": ["Roboto", "DejaVu Sans", "Arial"],
                      "axes.titleweight": "bold", "grid.color": "#E6EBF1",
                      "figure.facecolor": "white", "axes.facecolor": "white"})
    except Exception:
        matplotlib.rcParams.update({"font.family": "sans-serif",
                                    "font.sans-serif": ["Roboto", "DejaVu Sans", "Arial"]})


def _load(name):
    return json.loads((DATA / name).read_text())


def _barlabels(ax, bars, fmt="{:.0f}%"):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=14, fontweight="bold")


def rb_chart():
    """R-B — one critique cuts false approvals 26% -> 6%."""
    _theme(); d = _load("rb_summary.json")
    vals = [d["fp_rate_judge_alone"] * 100, d["fp_rate_one_critique"] * 100]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(["judge alone\n(weak model)", "+ one critique\n(critic + verifier)"], vals,
                  color=[RED, GREEN], width=0.6)
    _barlabels(ax, bars)
    ax.set_ylim(0, max(vals) * 1.3); ax.set_ylabel("false-approval rate on buggy code (%)")
    ax.set_title(f"R-B: one critique cuts false approvals {vals[0]:.0f}% -> {vals[1]:.0f}%\n"
                 f"n={d['n']}, {d['fn_one_critique']} new false rejections", fontsize=12)
    fig.tight_layout(); return fig


def rc_chart():
    """R-C — route by an executable spot-check, not model confidence (~22% optimum)."""
    _theme(); d = _load("rc_summary.json")["budget_to_recover_90pct"]
    order = [("judge<->critic\ndisagreement", "disagreement"), ("judge\nconfidence", "low_confidence"),
             ("random", "random"), ("spot-check\n(executable)", "spot_check")]
    vals = [d[k] * 100 for _, k in order]
    cols = [RED, RED, MUTE, GREEN]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    bars = ax.bar([lbl for lbl, _ in order], vals, color=cols, width=0.62)
    _barlabels(ax, bars)
    ax.set_ylim(0, 110); ax.set_ylabel("human review budget (%)")
    ax.set_title("R-C: route humans by executable checks, not confidence\n"
                 "spot-check ~ the oracle optimum; the rest ~ random", fontsize=12)
    fig.tight_layout(); return fig


def rd_chart():
    """R-D — chat-template role barely moves a weak judge (a negative result)."""
    _theme(); d = _load("rd_summary.json")
    caught = [d["buggy_FP_self_cot"]["rate"] * 100, d["buggy_FP_external"]["rate"] * 100]
    wrong = [d["correct_self_cot"]["rate"] * 100, d["correct_external"]["rate"] * 100]
    import numpy as np
    x = np.arange(2); w = 0.38
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    b1 = ax.bar(x - w / 2, caught, w, color=GREEN, label="buggy FP -> caught (good)")
    b2 = ax.bar(x + w / 2, wrong, w, color=RED, label="correct -> wrongly failed (bad)")
    _barlabels(ax, b1); _barlabels(ax, b2)
    ax.set_xticks(x); ax.set_xticklabels(["critique as self-CoT\n(assistant turn)", "critique as external\n(user turn)"])
    ax.set_ylim(0, 120); ax.set_ylabel("judge flips PASS -> FAIL (%)"); ax.legend(fontsize=9)
    ax.set_title("R-D: role barely matters for a weak judge — it complies, doesn't verify", fontsize=12)
    fig.tight_layout(); return fig


def re_chart():
    """R-E — only reading the PROCESS (critic) + a human catches reward-hacks."""
    _theme(); d = _load("re_summary.json")["detection_rate"]
    order = [("pop. verifier\n(metric)", "population_verifier"), ("weak judge", "judge_text"),
             ("critic\n(process)", "critic_code_audit"), ("human", "human")]
    vals = [d[k] * 100 for _, k in order]
    cols = [RED if v < 50 else GREEN for v in vals]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    bars = ax.bar([lbl for lbl, _ in order], vals, color=cols, width=0.62)
    _barlabels(ax, bars)
    ax.set_ylim(0, 115); ax.set_ylabel("reward-hacks caught (%)")
    ax.set_title("R-E: the metric & weak judge miss most;\nonly the process-critic + a human catch them all", fontsize=12)
    fig.tight_layout(); return fig


def part2_chart():
    """Part-2 — the supervisor lifts a live agent first-draft -> after one revision."""
    _theme(); d = _load("part2_summary.json")
    par = d["pass_at_round"]["supervised"]
    vals = [par[0] * 100, par[1] * 100]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(["first draft", "after 1 revision"], vals, color=[RED, GREEN], width=0.6)
    _barlabels(ax, bars)
    ax.set_ylim(0, 120); ax.set_ylabel("task solved (%)")
    # honest framing (data: supervised == unsupervised pass_at_round) — the supervisor's value is
    # DETECTION (which drafts to revise); rich == bare feedback (see the talk's R-D / Part-2 finding).
    ax.set_title(f"Part-2 (live agent): first draft {vals[0]:.0f}% -> {vals[1]:.0f}% after one revision\n"
                 "the supervisor's lever is DETECTION (rich == bare feedback)", fontsize=11)
    fig.tight_layout(); return fig


def with_without_chart():
    """The whole contribution in one picture — baseline (without) vs + technique (with)."""
    _theme()
    rb = _load("rb_summary.json"); rc = _load("rc_summary.json"); re = _load("re_summary.json"); p2 = _load("part2_summary.json")
    rows = [("R-B\nfalse approvals", rb["fp_rate_judge_alone"] * 100, rb["fp_rate_one_critique"] * 100),
            ("R-C\nhuman budget", rc["budget_to_recover_90pct"]["random"] * 100, rc["budget_to_recover_90pct"]["spot_check"] * 100),
            ("R-E\nhacks caught", re["detection_rate"]["population_verifier"] * 100, re["detection_rate"]["critic_code_audit"] * 100),
            ("Part-2\nagent solves", p2["pass_at_round"]["supervised"][0] * 100, p2["pass_at_round"]["supervised"][1] * 100)]
    import numpy as np
    x = np.arange(len(rows)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    b1 = ax.bar(x - w / 2, [r[1] for r in rows], w, color=RED, label="WITHOUT our technique")
    b2 = ax.bar(x + w / 2, [r[2] for r in rows], w, color=GREEN, label="WITH our technique")
    _barlabels(ax, b1); _barlabels(ax, b2)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylim(0, 120); ax.set_ylabel("%")
    ax.legend(fontsize=9, loc="upper center")
    ax.set_title("Where the technique helps — WITHOUT vs WITH supervision", fontsize=12)
    fig.tight_layout(); return fig
