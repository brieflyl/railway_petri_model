import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
_res = os.path.join(OUT, "results.json")
if not os.path.exists(_res):
    raise SystemExit("Немає out/results.json — спершу запустіть: python experiments.py")
R = json.load(open(_res, encoding="utf-8"))

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
     "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

TNR = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": TNR, "font.size": 12,
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)




PL_R = 0.42
TR_W, TR_H = 0.14, 0.9


class Diagram:

    def __init__(self, w, h):
        self.fig, self.ax = plt.subplots(figsize=(w, h))
        self.ax.set_aspect("equal"); self.ax.axis("off")
        self.nodes = {}

    def place(self, key, x, y, label, tokens=0, fill="#f4f4f2", r=PL_R, fs=10, lab_pos="below"):
        self.ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=INK, lw=1.2, zorder=3))
        for i in range(tokens):
            dx = (i - (tokens - 1) / 2) * 0.16
            self.ax.add_patch(Circle((x + dx, y), 0.06, color=INK, zorder=4))
        dy = -(r + 0.22) if lab_pos == "below" else r + 0.22
        self.ax.text(x, y + dy, label, ha="center", va="top" if lab_pos == "below" else "bottom", fontsize=fs, zorder=5)
        self.nodes[key] = ("c", x, y, r)

    def trans(self, key, x, y, label, color=INK, w=TR_W, h=TR_H, fs=10, lab_pos="above"):
        self.ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, edgecolor=color, zorder=3))
        dy = h / 2 + 0.12 if lab_pos == "above" else -(h / 2 + 0.12)
        self.ax.text(x, y + dy, label, ha="center", va="bottom" if lab_pos == "above" else "top", fontsize=fs, zorder=5)
        self.nodes[key] = ("r", x, y, (w, h))

    def box(self, key, x, y, w, h, label, shape="box", fill="white", fs=11):
        if shape == "box":
            self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                             facecolor=fill, edgecolor=INK, lw=1.2, zorder=3))
        elif shape == "diamond":
            self.ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)],
                                      closed=True, facecolor=fill, edgecolor=INK, lw=1.2, zorder=3))
        elif shape == "ellipse":
            from matplotlib.patches import Ellipse
            self.ax.add_patch(Ellipse((x, y), w, h, facecolor=fill, edgecolor=INK, lw=1.2, zorder=3))
        elif shape == "para":
            k = 0.25
            self.ax.add_patch(Polygon([(x - w / 2 + k, y + h / 2), (x + w / 2 + k, y + h / 2), (x + w / 2 - k, y - h / 2),
                                       (x - w / 2 - k, y - h / 2)], closed=True, facecolor=fill, edgecolor=INK, lw=1.2, zorder=3))
        self.ax.text(x, y, label, ha="center", va="center", fontsize=fs, zorder=5)
        self.nodes[key] = ("d" if shape == "diamond" else "b", x, y, (w, h))

    def _edge_point(self, key, tx, ty):
        kind, x, y, sz = self.nodes[key]
        dx, dy = tx - x, ty - y
        d = (dx * dx + dy * dy) ** 0.5 or 1.0
        if kind == "c":
            return x + dx / d * sz, y + dy / d * sz
        w, h = sz
        if kind == "d":
            t = 1.0 / (abs(dx) / (w / 2) + abs(dy) / (h / 2))
            return x + dx * t, y + dy * t
        sx = (w / 2) / abs(dx) if dx else 1e9
        sy = (h / 2) / abs(dy) if dy else 1e9
        t = min(sx, sy)
        return x + dx * t, y + dy * t

    def arc(self, a, b, rad=0.0, label=None, color=None, ls="-", fs=10, lw=1.1, arrow=True):
        ax_, ay = self.nodes[a][1:3]
        bx, by = self.nodes[b][1:3]
        p1 = self._edge_point(a, bx, by)
        p2 = self._edge_point(b, ax_, ay)
        style = "-|>" if arrow else "-"
        self.ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=11, lw=lw, ls=ls,
                                          color=color or INK2, connectionstyle=f"arc3,rad={rad}", zorder=2,
                                          shrinkA=0, shrinkB=0))
        if label:
            mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
            self.ax.text(mx, my + 0.12, label, ha="center", va="bottom", fontsize=fs,
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=6)

    def path(self, pts, color=None):
        xs, ys = zip(*pts)
        self.ax.plot(xs[:-1], ys[:-1], color=color or INK2, lw=1.1, zorder=2)
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=11, lw=1.1,
                                          color=color or INK2, shrinkA=0, shrinkB=0, zorder=2))

    def save(self, name, xlim, ylim):
        self.ax.set_xlim(*xlim); self.ax.set_ylim(*ylim)
        self.fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white", dpi=200)
        plt.close(self.fig)


d = Diagram(8, 6.2)
pos = {"A": (0, 0), "B": (6, 0), "C": (3, 4.6)}
for c, (x, y) in pos.items():
    d.box(c, x, y, 2.2, 0.95, f"Місто {c}\nстанція (3 колії)", fill="#cde2fb", fs=12)
for a_, b_ in (("A", "B"), ("B", "C"), ("C", "A")):
    d.arc(a_, b_, color=INK, lw=3.5, arrow=False)
d.ax.text(3, -0.7, "перегін A–B (одноколійний), 50±8 хв", ha="center", fontsize=11)
d.ax.text(5.35, 2.5, "перегін B–C\n(одноколійний)\n40±5 хв", ha="left", fontsize=11)
d.ax.text(0.65, 2.5, "перегін A–C\n(одноколійний)\n60±10 хв", ha="right", fontsize=11)
d.box("D", 3, 1.75, 2.9, 1.0, "Диспетчерський центр\n(дозвіл на відправлення,\nрозв'язання конфліктів)", fill="#fdeccb", fs=10)
for c in "ABC":
    d.arc("D", c, ls="--", arrow=False)
d.ax.text(3, -1.25, "поїзди cw: A→B→C→A", ha="center", fontsize=11, color=C[0])
d.ax.text(3, -1.65, "поїзди ccw: A→C→B→A", ha="center", fontsize=11, color=C[1])
d.save("fig2_1_concept.png", (-1.8, 7.8), (-1.9, 5.3))

d = Diagram(11, 4.2)
y0 = 0
d.place("Arr", 0, y0, "Arr_X_d")
d.trans("Tdw", 1.4, y0, "T_dwell_X_d\nt_ст")
d.place("Ready", 2.8, y0, "Ready_X_d")
d.trans("Tdep", 4.6, y0, "T_dep_X_d\n0")
d.place("Run", 6.4, y0, "Run_XY")
d.trans("Trun", 8.0, y0, "T_run_XY\nU(τ±h)")
d.place("ArrY", 9.6, y0, "Arr_Y_d")
d.place("Seg", 6.3, 2.0, "Seg_XY", tokens=1, fill="#fdeccb", lab_pos="above")
d.place("PlY", 3.6, -2.0, "Plat_Y")
d.place("PlX", 5.8, -2.0, "Plat_X")
for a_, b_ in (("Arr", "Tdw"), ("Tdw", "Ready"), ("Ready", "Tdep"), ("Tdep", "Run"), ("Run", "Trun"), ("Trun", "ArrY")):
    d.arc(a_, b_)
d.arc("Seg", "Tdep", rad=0.15); d.arc("Trun", "Seg", rad=0.15)
d.arc("PlY", "Tdep", rad=-0.1); d.arc("Tdep", "PlX", rad=-0.1)
d.save("fig3_1_petri_fragment.png", (-0.8, 10.4), (-3.0, 3.0))

d = Diagram(7.5, 11.5)
X0 = 0
steps = [
    ("s", 12.0, 2.2, 0.7, "Початок", "ellipse"),
    ("i", 10.8, 5.0, 0.9, "Ініціалізація: побудова мережі Петрі,\nпочаткове маркування, t = 0", "box"),
    ("f", 9.2, 5.0, 1.3, "Перевірка умов запуску всіх переходів;\nрозв'язання конфліктів (рівноймовірнісно);\nвхід маркерів, запам'ятовування\nмоментів виходу", "box"),
    ("m", 7.6, 5.0, 0.9, "t_next = min моментів виходу маркерів\nз усіх переходів", "box"),
    ("w", 6.0, 5.4, 1.5, "t_next ≥ T_warmup\nі статистика\nне скинута?", "diamond"),
    ("e", 3.9, 3.6, 1.1, "t_next > T_mod ?", "diamond"),
    ("a", 2.3, 5.0, 0.9, "Накопичення статистики на [t, t_next];\nt = t_next", "box"),
    ("o", 0.9, 5.0, 0.9, "Вихід маркерів з переходів,\nу яких момент виходу = t", "box"),
]
for k, y, w, h, lab, sh in steps:
    d.box(k, X0, y, w, h, lab, shape=sh, fs=10)
d.box("r", 4.9, 6.0, 2.8, 0.9, "Скидання статистики\n(відкидання\nперехідного періоду)", fs=10)
d.box("res", 4.9, 2.3, 3.4, 0.95, "Обчислення\nхарактеристик: затримка D,\nрейси, завантаження", shape="para", fs=10)
d.box("end", 4.9, 0.9, 1.8, 0.7, "Кінець", shape="ellipse", fs=10)
for a_, b_ in (("s", "i"), ("i", "f"), ("f", "m"), ("m", "w"), ("a", "o"), ("res", "end")):
    d.arc(a_, b_)
d.arc("w", "r", label="так"); d.arc("w", "e", label="ні")
d.path([(4.9, 5.55), (4.9, 3.9), (1.8, 3.9)])
d.arc("e", "res", label="так"); d.arc("e", "a", label="ні")
d.path([(-2.5, 0.9), (-3.3, 0.9), (-3.3, 9.2), (-2.5, 9.2)])
d.save("fig4_1_algorithm.png", (-3.6, 7.0), (0.2, 12.6))

d = Diagram(17, 7.2)
NEXT = {"cw": {"A": "B", "B": "C", "C": "A"}, "ccw": {"A": "C", "C": "B", "B": "A"}}
blk = {"A": 0, "B": 1, "C": 2}
DX = 1.05
YT, YB, YM = 3.0, -3.0, 0.0
for dirn, y, sgn in (("cw", YT, 1), ("ccw", YB, -1)):
    for c in "ABC":
        n = NEXT[dirn][c]; p = c + n
        base = blk[c] * 6 * DX
        cols = [0, 1, 2, 3, 4, 5] if dirn == "cw" else [5, 4, 3, 2, 1, 0]
        xs = [base + k * DX for k in cols]
        col = C[0] if dirn == "cw" else C[1]
        lp = "below" if dirn == "cw" else "above"
        tp = "above" if dirn == "cw" else "below"
        d.place(f"Arr_{c}_{dirn}", xs[0], y, f"Arr_{c}_{dirn}", r=0.3, fs=8, lab_pos=lp)
        d.trans(f"Tdw_{c}_{dirn}", xs[1], y, f"T_dwell\n{c}_{dirn}", w=0.1, h=0.6, fs=7, lab_pos=tp)
        d.place(f"Rdy_{c}_{dirn}", xs[2], y, f"Ready_{c}_{dirn}", r=0.3, fs=8, lab_pos=lp,
                tokens=1 if (c in "AB") else 0)
        d.trans(f"Tdep_{c}_{dirn}", xs[3], y, f"T_dep\n{c}_{dirn}", color=col, w=0.1, h=0.6, fs=7, lab_pos=tp)
        d.place(f"Run_{p}", xs[4], y, f"Run_{p}", r=0.3, fs=8, lab_pos=lp)
        d.trans(f"Trun_{p}", xs[5], y, f"T_run\n{p}", w=0.1, h=0.6, fs=7, lab_pos=tp)
segx = {"A-B": 5.5 * DX, "B-C": 11.5 * DX, "A-C": 17.6 * DX}
for s_, x in segx.items():
    d.place(f"Seg_{s_}", x, YM + 0.9, f"Seg_{s_}", tokens=1, fill="#fdeccb", r=0.33, fs=8, lab_pos="above")
platx = {"A": 2.5 * DX, "B": 8.5 * DX, "C": 14.5 * DX}
platm = {"A": 1, "B": 1, "C": 3}
for c, x in platx.items():
    d.place(f"Plat_{c}", x, YM - 0.9, f"Plat_{c}", tokens=platm[c], r=0.33, fs=8)
for dirn in ("cw", "ccw"):
    col = C[0] if dirn == "cw" else C[1]
    for c in "ABC":
        n = NEXT[dirn][c]; p = c + n; s_ = "-".join(sorted(c + n))
        d.arc(f"Arr_{c}_{dirn}", f"Tdw_{c}_{dirn}"); d.arc(f"Tdw_{c}_{dirn}", f"Rdy_{c}_{dirn}")
        d.arc(f"Rdy_{c}_{dirn}", f"Tdep_{c}_{dirn}"); d.arc(f"Tdep_{c}_{dirn}", f"Run_{p}")
        d.arc(f"Run_{p}", f"Trun_{p}")
        d.arc(f"Seg_{s_}", f"Tdep_{c}_{dirn}", color=col, lw=0.8)
        d.arc(f"Trun_{p}", f"Seg_{s_}", color=col, lw=0.8, rad=0.1)
        d.arc(f"Plat_{n}", f"Tdep_{c}_{dirn}", color="#9a9893", lw=0.7)
        d.arc(f"Tdep_{c}_{dirn}", f"Plat_{c}", color="#9a9893", lw=0.7)
        if not (dirn == "cw" and c == "C") and not (dirn == "ccw" and c == "A"):
            d.arc(f"Trun_{p}", f"Arr_{n}_{dirn}")
d.path([(17 * DX + 0.05, YT), (17 * DX + 0.8, YT), (17 * DX + 0.8, YT + 1.5), (0, YT + 1.5), (0, YT + 0.3)])
d.path([(-0.05, YB), (-0.7, YB), (-0.7, YB - 1.5), (17 * DX, YB - 1.5), (17 * DX, YB - 0.3)])
d.ax.text(8.5 * DX, YT + 1.75, "підмережа поїздів напрямку cw (A→B→C→A)", ha="center", fontsize=10, color=C[0])
d.ax.text(8.5 * DX, YB - 1.95, "підмережа поїздів напрямку ccw (A→C→B→A)", ha="center", fontsize=10, color=C[1])
d.save("figA_petri_full.png", (-1.0, 19.2), (-5.3, 5.1))

from matplotlib.patches import Patch
b = R["base"]

fig, ax = plt.subplots(figsize=(7.5, 3.6))
for i, (t, w) in enumerate(R["transient"]):
    t = np.array(t) / 1440; w = np.array(w); k = t > 0.05
    ax.plot(t[k], w[k], color=C[i], lw=1.6, label=f"прогін {i + 1}")
ax.axvline(1, color=INK2, ls="--", lw=1)
ax.text(1.05, ax.get_ylim()[1] * 0.95, "кінець перехідного\nперіоду (1 доба)", color=INK2, fontsize=9, va="top")
ax.set_xlabel("Модельний час, доби"); ax.set_ylabel("Накопичене середнє число\nпоїздів, що чекають дозволу")
ax.legend(ncol=5, loc="lower right", fontsize=8)
save(fig, "fig6_1_transient.png")

fig, ax = plt.subplots(figsize=(8, 3.2))
segs = {"A-B": 2, "B-C": 1, "A-C": 0}
t0 = 2 * 1440
for x, y, d, ts, te in R["base_moves"]:
    if ts < t0 or ts > t0 + 1440:
        continue
    ax.barh(segs["-".join(sorted(x + y))], (te - ts) / 60, left=(ts - t0) / 60, height=0.6,
            color=C[0] if d == "cw" else C[1], edgecolor="white", linewidth=1)
ax.set_yticks(list(segs.values())); ax.set_yticklabels([f"перегін {k}" for k in segs])
ax.set_xlabel("Час доби (третя доба моделювання), год"); ax.set_xlim(0, 24)
ax.grid(axis="y", visible=False)
ax.legend(handles=[Patch(color=C[0], label="напрямок cw (A→B→C→A)"),
                   Patch(color=C[1], label="напрямок ccw (A→C→B→A)")],
          loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2)
save(fig, "fig7_1_schedule.png")

fig, ax = plt.subplots(figsize=(7, 3.2))
dd = R["base"]["dispatch_delay"]
keys = ["A_cw", "B_cw", "C_cw", "A_ccw", "B_ccw", "C_ccw"]
ax.bar(range(6), [dd[k] for k in keys], color=[C[0]] * 3 + [C[1]] * 3, width=0.6)
for i, k in enumerate(keys):
    ax.text(i, dd[k] + 0.8, f"{dd[k]:.1f}", ha="center", fontsize=8, color=INK2)
ax.set_xticks(range(6)); ax.set_xticklabels(["A→B", "B→C", "C→A", "A→C", "B→A", "C→B"])
ax.set_ylabel("Затримка відправлення, хв")
ax.set_ylim(0, max(dd.values()) * 1.2)
ax.legend(handles=[Patch(color=C[0], label="напрямок cw"), Patch(color=C[1], label="напрямок ccw")],
          loc="upper right", ncol=1)
save(fig, "fig7_2_delays.png")

names = ["b1", "b2", "b3", "b12", "b13", "b23", "b123"]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, key, ttl in ((axs[0], "reg1", "y1 — затримка відправлення, хв"),
                     (axs[1], "reg2", "y2 — рейсів за добу")):
    g = R["pfe"][key]
    ax.bar(range(7), g["b"][1:], color=C[0], width=0.6)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(7)); ax.set_xticklabels(names, fontsize=9)
    ax.set_title(ttl, fontsize=10)
save(fig, "fig6_3_effects.png")

a = R["anova"]
fig, ax = plt.subplots(figsize=(7, 3.4))
Y = np.array(a["Y"])
for i in range(len(Y)):
    ax.scatter(np.full(Y.shape[1], i) + np.linspace(-0.08, 0.08, Y.shape[1]), Y[i], s=40, color=C[i], zorder=3)
    ax.hlines(Y[i].mean(), i - 0.25, i + 0.25, color=INK, lw=2)
ax.set_xticks(range(len(Y))); ax.set_xticklabels([f"друга колія:\n{l}" for l in a["levels"]])
ax.set_ylabel("Рейсів за добу"); ax.set_xlim(-0.6, len(Y) - 0.4)
save(fig, "fig6_4_anova.png")

sc = R["scenarios"]
x = np.arange(len(sc))
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
axs[0].bar(x, [s["D"] for s in sc], color=C[0], width=0.6); axs[0].set_title("Затримка відправлення, хв", fontsize=10)
axs[1].bar(x, [s["trips"] for s in sc], color=C[2], width=0.6); axs[1].set_title("Рейсів за добу", fontsize=10)
for ax, key in ((axs[0], "D"), (axs[1], "trips")):
    ax.set_xticks(x); ax.set_xticklabels([f"Сц. {i + 1}" for i in x])
    for xi, s in zip(x, sc):
        ax.text(xi, s[key] * 1.01, f"{s[key]:.1f}", ha="center", fontsize=8, color=INK2)
save(fig, "fig7_3_scenarios.png")

fig, ax = plt.subplots(figsize=(8, 3.4))
for j, s in enumerate(("A-B", "B-C", "A-C")):
    vals = [100 * q["util"][s] for q in sc]
    xs_ = x + (j - 1) * 0.26
    ax.bar(xs_, vals, 0.24, color=C[j], label=f"перегін {s}")
    for xi, v in zip(xs_, vals):
        ax.text(xi, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_xticks(x); ax.set_xticklabels([f"Сценарій {i + 1}" for i in x])
ax.set_ylabel("Завантаження, %"); ax.set_ylim(0, 112)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=8)
save(fig, "fig7_4_util.png")

vr = R["verification"]
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
yy = np.arange(len(vr))[::-1]
axs[0].barh(yy, [v["trips"] for v in vr], color=C[2], height=0.6); axs[0].set_title("Рейсів за добу", fontsize=10)
axs[1].barh(yy, [v["D"] for v in vr], color=C[0], height=0.6); axs[1].set_title("Затримка відправлення, хв", fontsize=10)
axs[0].set_yticks(yy); axs[0].set_yticklabels([v["name"] for v in vr], fontsize=8)
axs[1].set_yticks(yy); axs[1].set_yticklabels([str(i + 1) for i in range(len(vr))], fontsize=8)
for ax in axs:
    ax.grid(axis="y", visible=False)
save(fig, "fig5_1_verification.png")

sw = R["sweeps"]
fig, axs = plt.subplots(2, 3, figsize=(10, 5.4), sharey="row")
specs = (("n", "Поїздів у кожному напрямку"), ("dwell", "Тривалість стоянки, хв"), ("speed", "Множник часу руху"))
for j, (k, lab) in enumerate(specs):
    xs = [r["v"] for r in sw[k]]
    axs[0, j].plot(xs, [r["trips"] for r in sw[k]], marker="o", color=C[2])
    axs[1, j].plot(xs, [r["D"] for r in sw[k]], marker="o", color=C[0])
    axs[1, j].set_xlabel(lab)
    if k == "n":
        for a_ in axs[:, j]:
            a_.set_xticks(xs)
axs[0, 0].set_ylabel("Рейсів за добу")
axs[1, 0].set_ylabel("Затримка D, хв")
axs[0, 0].axhline(72, color=INK2, ls="--", lw=1)
axs[0, 0].text(1.05, 73.5, "межа 72 рейси/добу", fontsize=8, color=INK2)
save(fig, "fig6_2_sweeps.png")

print("figures OK")