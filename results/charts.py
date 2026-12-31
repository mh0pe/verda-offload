"""Rebuild README figures from CSVs in this directory using Python and Pillow."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
NAVY, MUTED, BLUE, TEAL, SLATE, AMBER, RED, GRID = (
    "#142e45",
    "#40596d",
    "#49789f",
    "#00766c",
    "#5d6f7e",
    "#a66322",
    "#a63a3a",
    "#ced9e1",
)
S = 3
W = 940


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Chart:
    def __init__(self, height, title, details):
        self.im = Image.new("RGB", (W * S, height * S), "#f6f8fa")
        self.draw = ImageDraw.Draw(self.im)
        self.text(25, 39, title, 24, bold=True)
        self.text(25, 70, details, 15, MUTED)

    def text(self, x, y, value, size=15, color=NAVY, bold=False, right=False):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        self.draw.text(
            (S * x, S * y),
            value,
            fill=color,
            font=ImageFont.truetype(face, size * S),
            anchor="rs" if right else "ls",
        )

    def bar(self, x, y, length, color, h=22):
        if length <= 0:
            return
        xx, yy = S * x, S * y
        width, height = max(1, round(S * length)), S * h
        self.draw.rectangle((xx, yy, xx + width - 1, yy + height - 1), fill=color)

    def vline(self, x, y0, y1, color, width=2):
        self.draw.line((S * x, S * y0, S * x, S * y1), fill=color, width=S * width)

    def save(self, name):
        self.im.save(ROOT / name, optimize=True)


def ram_profiles():
    data = rows("ram_profiles.csv")
    fig = Chart(
        470,
        "B200 memory budgets and co-scheduling profiles",
        "PHercMANB    /    3,075 windows (4,224 x 4,224)    /    94.6M grid pts    /    B200 179.06 GiB (163.06 GiB cap)",
    )
    for x, title, right in [
        (25, "Profile (mode)", False),
        (250, "Peak VRAM (GiB)", False),
        (615, "Peak host RAM (GiB)", False),
        (915, "Workers", True),
    ]:
        fig.text(x, 114, title, 15, bold=True, right=right)

    cap = 163.06
    bar_max_v = 205.0
    cap_x = 250 + bar_max_v
    fig.vline(cap_x, 126, 366, RED, 2)
    fig.text(cap_x, 384, "163.06 GiB cap", 12, RED, bold=True, right=True)

    for i, r in enumerate(data):
        y = 138 + i * 44
        label = f"{r['profile']} · {'cal' if r['mode']=='calibration' else 'prod'}"
        pv = float(r["pred_vram_gib"])
        av = float(r["actual_vram_gib"]) if r["actual_vram_gib"] else None
        ph = float(r["pred_host_gib"])
        ah = float(r["actual_host_gib"]) if r["actual_host_gib"] else None
        workers = int(r["max_workers_b200"])

        fig.text(25, y + 16, label, 15, bold=True)
        # Stacked per-worker preview bar for VRAM
        col = BLUE if r["mode"] == "calibration" else TEAL
        for w_idx in range(workers):
            x0 = 250 + (w_idx * pv) / cap * bar_max_v
            ww = pv / cap * bar_max_v - (2 if workers > 1 else 0)
            fig.bar(x0, y, ww, col if w_idx == 0 else "#6cb4aa", h=20)
        if av is not None:
            ax = 250 + av / cap * bar_max_v
            fig.vline(ax, y - 3, y + 23, NAVY, 2)
            fig.text(598, y + 16, f"{pv:.1f} / {av:.1f}", 13, bold=True, right=True)
        else:
            tot = pv * workers
            fig.text(598, y + 16, f"{pv:.1f} ({tot:.1f} tot)", 13, bold=True, right=True)

        # Host RAM bar (max scale 60 GiB)
        fig.bar(615, y, ph / 60.0 * 160.0, SLATE, h=20)
        if ah is not None:
            fig.vline(615 + ah / 60.0 * 160.0, y - 3, y + 23, NAVY, 2)
            fig.text(858, y + 16, f"{ph:.1f} / {ah:.1f}", 13, bold=True, right=True)
        else:
            fig.text(858, y + 16, f"{ph:.1f}", 13, bold=True, right=True)
        fig.text(915, y + 16, f"{workers}x", 15, bold=True, right=True)

    fig.bar(25, 400, 890, GRID, 1)
    fig.text(25, 424, "Solid bars show predicted single-worker memory; lighter segments stack co-scheduled workers on one B200.", 13, MUTED)
    fig.text(25, 447, "Black tick marks recorded calibration peak (VRAM +1.39% error, host +1.77% error). Effective cap reserves 16 GiB.", 13, MUTED)
    fig.save("ram-profiles.png")


def tracer_and_screen():
    tr = rows("wrap_clamped_tracer.csv")
    fig = Chart(
        485,
        "Wrap-clamped follower and Stage-2 tile screening",
        "Real-scroll follower parity (top) and 148-sheet Stage-2 replay screening (bottom)",
    )
    # Section 1: tracer w8 comparison
    fig.text(25, 112, "Follower median w8 (higher is better)", 15, bold=True)
    fig.text(650, 112, "Med dd (vx)", 15, bold=True, right=True)
    fig.text(915, 112, "Pass rate", 15, bold=True, right=True)

    order = [
        ("PHerc0343 j111", "wc_corr", TEAL),
        ("PHerc0343 j111", "held_v1", SLATE),
        ("PHerc1451 j14", "wc_corr", TEAL),
        ("PHerc1451 j14", "freshcut", AMBER),
        ("PHerc1451 j13", "wc_corr", TEAL),
        ("PHerc1451 j13", "freshcut", AMBER),
        ("PHercMAN5", "wc_corr", BLUE),
    ]
    lookup = {(r["scroll_and_join"], r["method"]): r for r in tr}
    for i, (sj, m, col) in enumerate(order):
        r = lookup[(sj, m)]
        y = 128 + i * 28
        w8 = float(r["med_w8"])
        fig.text(25, y + 15, f"{sj} · {m}", 13)
        fig.bar(270, y + 2, 230 * w8, col, h=15)
        fig.text(555, y + 15, f"{w8:.3f}", 13, bold=True, right=True)
        fig.text(650, y + 15, f"{float(r['med_dd_vox']):.3f}", 13, right=True)
        pr = f"{r['passed']}/{r['starts']} ({r['pass_rate_pct']}%)" if r["passed"] else "—"
        fig.text(915, y + 15, pr, 13, right=True)
    fig.text(25, 338, "PHerc0343 j111 FIFO baseline: 0/34 passed (0.0%).", 12, MUTED)

    fig.bar(25, 355, 890, GRID, 1)
    # Section 2: tile screening comparison
    fig.text(25, 383, "Stage-2 replay screening (148 public sheets, 257,912 tile-depths, 49.4M V5 px >= 0.35)", 15, bold=True)
    bars = [
        ("direct20 (exp.)", 2396, TEAL, "2,396 skipped  |  0 missed  |  1.06 s plan (6.17x)"),
        ("aggressive", 1300, RED, "1,300 skipped  |  594 missed  |  depth-scoped V3"),
    ]
    for i, (label, skipped, col, note) in enumerate(bars):
        y = 400 + i * 32
        fig.text(25, y + 16, label, 13, bold=True)
        fig.bar(200, y + 2, 250 * skipped / 2500.0, col, h=18)
        fig.text(465, y + 16, note, 13, MUTED)
    fig.text(25, 473, "Skipped coordinates are SCREENED-NEGATIVE (unknown, not dense-evaluated negative evidence). 289-sheet safe/balanced: 0 / 97.6M missed.", 12, MUTED)
    fig.save("tracer-and-screen.png")


if __name__ == "__main__":
    ram_profiles()
    tracer_and_screen()
    print("Generated ram-profiles.png and tracer-and-screen.png")
