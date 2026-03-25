"""
Session Report Generator
------------------------
Reads session_log.csv and produces:
  1. A matplotlib timeline chart (saved as session_report.png)
  2. A printed summary with % time per state

Run after tracker.py:
    python report.py
"""

import csv
import os
from datetime import datetime
from collections import Counter

import matplotlib
matplotlib.use("Agg")           # Non-interactive backend (works everywhere)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

LOG_FILE    = os.path.join(os.path.dirname(__file__), "session_log.csv")
REPORT_FILE = os.path.join(os.path.dirname(__file__), "session_report.png")

STATE_COLORS = {
    "Focused":    "#32c832",
    "Drowsy":     "#ffa500",
    "Distracted": "#ff3333",
    "Away":       "#888888",
}

STATE_ORDER = ["Focused", "Drowsy", "Distracted", "Away"]


def load_log():
    rows = []
    if not os.path.exists(LOG_FILE):
        print(f"Log file not found: {LOG_FILE}")
        return rows

    with open(LOG_FILE, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ts    = datetime.fromisoformat(row["timestamp"])
                state = row["state"]
                ear   = float(row.get("ear", 0))
                rows.append({"time": ts, "state": state, "ear": ear})
            except Exception:
                continue
    return rows


def make_report(rows):
    if not rows:
        print("No data to report.")
        return

    # ── Summary stats ────────────────────────────────────────────────────────
    total   = len(rows)
    counts  = Counter(r["state"] for r in rows)
    session_start = rows[0]["time"]
    session_end   = rows[-1]["time"]
    duration_min  = (session_end - session_start).total_seconds() / 60

    print("\n" + "="*50)
    print("       STUDY SESSION REPORT")
    print("="*50)
    print(f"  Start : {session_start.strftime('%H:%M:%S')}")
    print(f"  End   : {session_end.strftime('%H:%M:%S')}")
    print(f"  Duration : {duration_min:.1f} minutes")
    print("-"*50)
    for state in STATE_ORDER:
        n   = counts.get(state, 0)
        pct = 100 * n / total if total else 0
        bar = "█" * int(pct / 2)
        print(f"  {state:<12} {pct:5.1f}%  {bar}")
    print("="*50 + "\n")

    # ── Build timeline ────────────────────────────────────────────────────────
    times  = [(r["time"] - session_start).total_seconds() / 60 for r in rows]
    states = [r["state"] for r in rows]
    ears   = [r["ear"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(14, 7),
        gridspec_kw={"height_ratios": [3, 1]},
        facecolor="#1a1a2e"
    )
    fig.suptitle("Study Session Report", color="white", fontsize=16, fontweight="bold", y=0.98)

    # ── Top: State timeline ───────────────────────────────────────────────────
    ax1.set_facecolor("#16213e")
    ax1.set_title("Focus State Timeline", color="#aaaacc", fontsize=12, pad=8)

    for i in range(len(times) - 1):
        color = STATE_COLORS.get(states[i], "#888888")
        ax1.barh(
            0,
            times[i + 1] - times[i],
            left=times[i],
            height=0.6,
            color=color,
            alpha=0.85,
            linewidth=0
        )

    # Legend
    patches = [
        mpatches.Patch(color=STATE_COLORS[s], label=f"{s}  ({100*counts.get(s,0)/total:.0f}%)")
        for s in STATE_ORDER
    ]
    ax1.legend(
        handles=patches,
        loc="upper right",
        framealpha=0.3,
        facecolor="#0f3460",
        edgecolor="none",
        labelcolor="white",
        fontsize=9
    )

    ax1.set_xlim(0, max(times) + 0.1)
    ax1.set_ylim(-0.5, 0.5)
    ax1.set_xlabel("Time (minutes)", color="#aaaacc")
    ax1.set_yticks([])
    ax1.tick_params(colors="#aaaacc")
    ax1.spines[:].set_color("#334455")

    # ── Bottom: EAR over time ─────────────────────────────────────────────────
    ax2.set_facecolor("#16213e")
    ax2.set_title("Eye Aspect Ratio (EAR)", color="#aaaacc", fontsize=11, pad=6)

    valid_times = [t for t, e in zip(times, ears) if e > 0]
    valid_ears  = [e for e in ears if e > 0]

    if valid_times:
        ax2.plot(valid_times, valid_ears, color="#5bc8ff", linewidth=0.8, alpha=0.8)
        ax2.axhline(0.25, color="#ff6666", linewidth=1.2, linestyle="--", alpha=0.7, label="Drowsy threshold (0.25)")
        ax2.fill_between(valid_times, valid_ears, 0.25,
                         where=[e < 0.25 for e in valid_ears],
                         color="#ff3333", alpha=0.25, label="Below threshold")
        ax2.legend(fontsize=8, framealpha=0.3, facecolor="#0f3460",
                   edgecolor="none", labelcolor="white")

    ax2.set_xlim(0, max(times) + 0.1)
    ax2.set_ylim(0, 0.5)
    ax2.set_xlabel("Time (minutes)", color="#aaaacc")
    ax2.set_ylabel("EAR", color="#aaaacc")
    ax2.tick_params(colors="#aaaacc")
    ax2.spines[:].set_color("#334455")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(REPORT_FILE, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    print(f"Report chart saved → {REPORT_FILE}")


if __name__ == "__main__":
    rows = load_log()
    make_report(rows)
