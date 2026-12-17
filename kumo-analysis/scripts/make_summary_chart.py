"""Build figures/fig_summary.png: one chart for the email summary (Kumo vs expert model vs rule of thumb)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import make_report as m  # noqa: E402

ROWS = {r["id"]: r for r in m.task_rows()}

YES_NO = [("syn_churn", "Synerise: will stop buying"), ("syn_prop", "Synerise: will buy key categories"),
          ("hm_churn", "H&M: will stop buying"), ("ar23_neg", "Amazon beauty: negative review"),
          ("amz_uchurn", "Amazon books: customer stops"), ("amz_ichurn", "Amazon books: product stops selling"),
          ("tb_click", "Taobao: will click")]
DEMAND = [("fr_censor", "Fresh food: sales lost to empty shelf"), ("fr_fc", "Fresh food: next 7 days"),
          ("dom_demand", "Orange juice: next week"), ("dom_h12", "Orange juice: 12 weeks ahead")]

COL = {"Kumo": "#76b900", "Expert model (LightGBM)": "#333333", "Rule of thumb": "#b0b0b0"}


def panel(ax, items, scale, base, fmt, xlabel, title, xlim):
    h = 0.26
    for i, (tid, label) in enumerate(items):
        r = ROWS[tid]
        vals = {"Rule of thumb": r["s"], "Expert model (LightGBM)": r["l"], "Kumo": r["k"]}
        for j, (name, v) in enumerate(vals.items()):
            y, x = i + (j - 1) * h, v * scale
            ax.barh(y, x - base, left=base, height=h * 0.92, color=COL[name], label=name if i == 0 else None)
            ax.text(x + (xlim[1] - xlim[0]) * 0.006, y, fmt(x), va="center", fontsize=7.5,
                    fontweight="bold" if name == "Kumo" else "normal", color="#222222")
    ax.set_yticks(range(len(items)), [lab for _, lab in items], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig, (a, b) = plt.subplots(2, 1, figsize=(8.5, 9.6), gridspec_kw={"height_ratios": [7, 4.4]})
panel(a, YES_NO, 1, 0.5, lambda x: f"{x:.2f}",
      "Score (AUROC). Bars start at 0.5 = coin flip; 1.0 = perfect.  Longer bar is better.\n"
      "A rule-of-thumb value of 0.50 means no rule was built for that question, so it was compared with a coin flip.",
      "Yes/no questions: which customers or products will...", (0.5, 0.86))
panel(b, DEMAND, 100, 0, lambda x: f"{int(x + 0.5)}%", "Average % error.  Shorter bar is better.",
      "Demand questions: how many units will sell?", (0, 130))
a.legend(loc="lower left", bbox_to_anchor=(0, 1.05), ncol=3, fontsize=8.5, frameon=False)
fig.tight_layout()
fig.savefig(m.FIG / "fig_summary.png", dpi=160, bbox_inches="tight")
print(m.FIG / "fig_summary.png")
