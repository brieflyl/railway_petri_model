import itertools
import json
import os
import statistics as st
import sys
import numpy as np
from scipy import stats
from model import Config, RailwayModel, simulate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
R = {}


def avg(runs, key):
    return st.mean(r[key] for r in runs)


def base_run():
    m = RailwayModel(Config(seed=1, record=True))
    R["base"] = m.run()
    R["base_moves"] = m.moves


def tactical():
    curves = []
    for s in range(5):
        m = RailwayModel(Config(seed=100 + s, record=True, warmup=0.0))
        m.run()
        t = np.array(m.series[0]); w = np.array(m.series[1], dtype=float)
        dt = np.diff(np.append(t, m.cfg.t_mod))
        cum = np.cumsum(w * dt) / np.maximum(t + dt, 1e-9)
        curves.append((t.tolist(), cum.tolist()))
    R["transient"] = curves
    pilot = [simulate(seed=200 + s)["mean_delay"] for s in range(10)]
    sd = st.stdev(pilot)
    eps = 0.3
    R["pilot"] = {"values": pilot, "mean": st.mean(pilot), "sd": sd, "eps": eps,
                  "p_need": (1.96 * sd / eps) ** 2}


def protocol():
    m = RailwayModel(Config(seed=11))
    keep = ["Ready_A_cw", "Ready_B_ccw", "Seg_A-B", "Run_AB", "Run_BA", "Plat_A", "Plat_B"]
    rows = []

    def tr(net, ev, t):
        if len(rows) < 400 and any(k in t.name for k in ("_A_", "_B_", "_AB", "_BA")):
            rows.append((round(net.time, 2), ev, t.name, [net.places[k].mark for k in keep]))
    m.net.trace = tr
    m.net.run(200, 0)
    R["protocol"] = {"cols": keep, "rows": rows[:16]}


VER = [
    ("Базовий варіант", {}),
    ("Стоянка 5 хв", {"dwell": 5.0}),
    ("Стоянка 20 хв", {"dwell": 20.0}),
    ("Час руху ×0,8", {"speed_k": 0.8}),
    ("Час руху ×1,2", {"speed_k": 1.2}),
    ("1 поїзд у кожному напрямку", {"n_cw": 1, "n_ccw": 1}),
    ("2 поїзди cw, 1 поїзд ccw", {"n_cw": 2, "n_ccw": 1}),
    ("2 колії на станції", {"platforms": 2}),
    ("Друга колія на A–C", {"double_track": ("A-C",)}),
]


def verification():
    rows = []
    for name, kw in VER:
        runs = [simulate(seed=300 + s, **kw) for s in range(3)]
        rows.append({"name": name, "D": avg(runs, "mean_delay"),
                     "trips": avg(runs, "trips_per_day"), "cycle": avg(runs, "cycle"),
                     "util_AC": st.mean(r["seg_util"]["A-C"] for r in runs),
                     "util_AB": st.mean(r["seg_util"]["A-B"] for r in runs)})
    R["verification"] = rows
    cfg = Config()
    runs = [simulate(n_cw=1, n_ccw=0, seed=400 + s) for s in range(5)]
    H = sum(a for a, h in cfg.travel.values()) + 3 * cfg.dwell
    R["analytic"] = {
        "H": H, "H_sim": avg(runs, "cycle"),
        "trips_th": 3 * 1440 / H, "trips_sim": avg(runs, "trips_per_day"),
        "D_sim": avg(runs, "mean_delay"),
        "util_th": {s: a / H for s, (a, h) in cfg.travel.items()},
        "util_sim": {s: st.mean(r["seg_util"][s] for r in runs) for s in cfg.travel}}


def little():
    r = simulate(seed=1)
    R["little"] = {"little": r["dispatch_delay"], "direct": r["direct_delay"],
                   "mean_l": r["mean_delay"], "mean_d": r["mean_delay_direct"]}


def sweeps():
    out = {}
    for name, key, vals, extra in (("n", "n", [1, 2, 3], {"platforms": 4}),
                                   ("dwell", "dwell", [5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0], {}),
                                   ("speed", "speed_k", [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3], {})):
        rows = []
        for v in vals:
            kw = dict(extra)
            if key == "n":
                kw.update(n_cw=v, n_ccw=v)
            else:
                kw[key] = v
            runs = [simulate(seed=5000 + s, **kw) for s in range(5)]
            rows.append({"v": v, "D": avg(runs, "mean_delay"), "trips": avg(runs, "trips_per_day"),
                         "cycle": avg(runs, "cycle"),
                         "util_AC": st.mean(r["seg_util"]["A-C"] for r in runs)})
        out[name] = rows
    R["sweeps"] = out


FACT = [("n", "Кількість поїздів у кожному напрямку", 1, 2),
        ("dwell", "Тривалість стоянки, хв", 5.0, 15.0),
        ("speed_k", "Множник часу руху перегонами", 0.8, 1.2)]
P_REP = 5


def regression(Y, X, p):
    N = X.shape[0]
    ym = Y.mean(axis=1)
    Dj = Y.var(axis=1, ddof=1)
    b = X.T @ ym / N
    G = Dj.max() / Dj.sum()
    f = p - 1
    Fq = stats.f.ppf(1 - 0.05 / N, f, (N - 1) * f)
    G_cr = Fq / (Fq + N - 1)
    D = Dj.mean()
    t = np.abs(b) * np.sqrt(N * p / D)
    t_cr = stats.t.ppf(0.975, N * (p - 1))
    sig = t > t_cr
    L = int(sig.sum())
    yreg = X[:, sig] @ b[sig]
    D_ad = ((ym - yreg) ** 2).sum() / (N - L) if L < N else None
    F = D_ad / D if D_ad is not None else None
    F_cr = stats.f.ppf(0.95, N * (p - 1), N - 1)
    return dict(ym=ym.tolist(), Dj=Dj.tolist(), b=b.tolist(), G=G, G_cr=G_cr, D=D,
                t=t.tolist(), t_cr=t_cr, sig=sig.tolist(), L=L, yreg=yreg.tolist(),
                D_ad=D_ad, F=F, F_cr=F_cr)


def pfe():
    levels = [(a, b, c) for c, b, a in itertools.product([-1, 1], repeat=3)]
    rows, Y1, Y2 = [], [], []
    for k, xs in enumerate(levels):
        v = {key: (hi if x > 0 else lo) for (key, _, lo, hi), x in zip(FACT, xs)}
        runs = [simulate(n_cw=v["n"], n_ccw=v["n"], dwell=v["dwell"], speed_k=v["speed_k"],
                         seed=1000 + 10 * k + s) for s in range(P_REP)]
        Y1.append([r["mean_delay"] for r in runs])
        Y2.append([r["trips_per_day"] for r in runs])
        rows.append({"x": xs, "X": v})
    X = np.array([[1, a, b, c, a * b, a * c, b * c, a * b * c] for a, b, c in levels], float)
    R["pfe"] = {"factors": FACT, "p": P_REP, "rows": rows, "Y1": Y1, "Y2": Y2, "X": X.tolist(),
                "reg1": regression(np.array(Y1), X, P_REP),
                "reg2": regression(np.array(Y2), X, P_REP)}


LEVELS = [("немає", ()), ("A–B", ("A-B",)), ("B–C", ("B-C",)), ("A–C", ("A-C",))]


def anova():
    p = 5
    Y = np.array([[simulate(double_track=dt, seed=2000 + s)["trips_per_day"] for s in range(p)]
                  for _, dt in LEVELS])
    q = len(LEVELS)
    ym = Y.mean(axis=1); yall = Y.mean()
    S_f = p * ((ym - yall) ** 2).sum()
    S_r = ((Y - ym[:, None]) ** 2).sum()
    d_f, d_r = S_f / (q - 1), S_r / (q * (p - 1))
    R["anova"] = dict(levels=[l for l, _ in LEVELS], Y=Y.tolist(), ym=ym.tolist(), yall=yall,
                      S_f=S_f, S_r=S_r, d_f=d_f, d_r=d_r, F=d_f / d_r,
                      F_cr=stats.f.ppf(0.95, q - 1, q * (p - 1)), q=q, p=p)


SCEN = [("Базовий варіант", {}),
        ("Стоянка скорочена до 5 хв", {"dwell": 5.0}),
        ("Друга колія на перегоні A–C", {"double_track": ("A-C",)}),
        ("Друга колія на A–C + стоянка 5 хв", {"double_track": ("A-C",), "dwell": 5.0})]


def scenarios():
    rows = []
    for name, kw in SCEN:
        runs = [simulate(seed=3000 + s, **kw) for s in range(5)]
        rows.append({"name": name, "D": avg(runs, "mean_delay"), "trips": avg(runs, "trips_per_day"),
                     "cycle": avg(runs, "cycle"),
                     "util": {s: st.mean(r["seg_util"][s] for r in runs) for s in ("A-B", "B-C", "A-C")}})
    R["scenarios"] = rows


def write_summary():
    L = []
    w = L.append
    f2 = lambda x, d=2: f"{x:.{d}f}"
    b = R.get("base")
    if b:
        w("=== БАЗОВИЙ ВАРІАНТ (2+2 поїзди, стоянка 10 хв) ===")
        w(f"Рейсів за добу: {f2(b['trips_per_day'], 1)}   Оборот: {f2(b['cycle'], 1)} хв   Затримка D: {f2(b['mean_delay'])} хв")
        w("Затримка за станціями, хв: " + ", ".join(f"{k} {f2(v, 1)}" for k, v in b["dispatch_delay"].items()))
        w("Завантаження перегонів, %: " + ", ".join(f"{k} {100 * v:.1f}" for k, v in b["seg_util"].items()))
        w("")
    if "pilot" in R:
        p = R["pilot"]
        w("=== ТАКТИЧНЕ ПЛАНУВАННЯ (табл. 6.1) ===")
        w("Пробні прогони D, хв: " + ", ".join(f2(v) for v in p["values"]))
        w(f"Середнє {f2(p['mean'])}, sigma {f2(p['sd'], 3)}, eps {p['eps']}, p = {f2(p['p_need'])} -> прийнято 5")
        w("")
    if "analytic" in R:
        a = R["analytic"]
        w("=== АНАЛІТИЧНА ПЕРЕВІРКА (табл. 5.2) ===")
        w(f"Оборот H: теорія {f2(a['H'])}, модель {f2(a['H_sim'])}")
        w(f"Рейсів за добу: теорія {f2(a['trips_th'])}, модель {f2(a['trips_sim'])}")
        w("")
    if "verification" in R:
        w("=== ВЕРИФІКАЦІЯ (табл. 5.3) ===")
        w(f"{'Зміна параметра':<32}{'D, хв':>8}{'Рейсів':>9}{'Оборот':>9}{'A-B,%':>8}{'A-C,%':>8}")
        for v in R["verification"]:
            w(f"{v['name']:<32}{v['D']:>8.1f}{v['trips']:>9.1f}{v['cycle']:>9.0f}{100 * v['util_AB']:>8.1f}{100 * v['util_AC']:>8.1f}")
        w("")
    if "little" in R:
        l = R["little"]
        w("=== ФОРМУЛА ЛІТТЛА (табл. 5.4), хв ===")
        for k in l["little"]:
            w(f"{k:<8} Літтл {l['little'][k]:7.2f}   безпосередньо {l['direct'][k]:7.2f}")
        w("")
    if "sweeps" in R:
        w("=== ОДНОФАКТОРНІ ЕКСПЕРИМЕНТИ (табл. 6.2) ===")
        for k, rows in R["sweeps"].items():
            for r in rows:
                w(f"{k:<7}{r['v']:>6}   рейсів {r['trips']:6.1f}   D {r['D']:6.1f} хв   оборот {r['cycle']:5.0f} хв")
        w("")
    if "pfe" in R:
        pf = R["pfe"]
        names = ["b0", "b1", "b2", "b3", "b12", "b13", "b23", "b123"]
        for key, ttl in (("reg1", "y1 = затримка D, хв"), ("reg2", "y2 = рейсів за добу")):
            g = pf[key]
            w(f"=== ПФЕ 2^3: {ttl} (табл. 6.4-6.6) ===")
            w("Середні в точках плану: " + ", ".join(f2(v) for v in g["ym"]))
            w("D_j: " + ", ".join(f2(v, 3) for v in g["Dj"]))
            w("Коефіцієнти: " + ", ".join(f"{n}={v:.3f}" for n, v in zip(names, g["b"])))
            w("t-критерій: " + ", ".join(f"{n}={v:.1f}" for n, v in zip(names, g["t"])))
            w(f"Кохрен G={g['G']:.3f} < Gкр={g['G_cr']:.3f};  tкр={g['t_cr']:.3f};  значущих {g['L']} з 8")
            w("")
    if "anova" in R:
        a = R["anova"]
        w("=== ДИСПЕРСІЙНИЙ АНАЛІЗ: друга колія (табл. 6.7) ===")
        for lv, row, m in zip(a["levels"], a["Y"], a["ym"]):
            w(f"{lv:<8}" + " ".join(f"{v:6.1f}" for v in row) + f"   середнє {m:.2f}")
        w(f"Sфакт={a['S_f']:.2f}, Sзалиш={a['S_r']:.3f}, F={a['F']:.1f} > Fкр={a['F_cr']:.3f}")
        w("")
    if "scenarios" in R:
        w("=== СЦЕНАРІЇ (табл. 7.2) ===")
        for i, s in enumerate(R["scenarios"], 1):
            w(f"{i}. {s['name']:<40} D {s['D']:5.1f} хв   рейсів {s['trips']:5.1f}   оборот {s['cycle']:4.0f} хв   A-C {100 * s['util']['A-C']:.1f}%")
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    only = sys.argv[1:]
    path = os.path.join(OUT, "results.json")
    if only and os.path.exists(path):
        R.update(json.load(open(path, encoding="utf-8")))
    for fn in (base_run, tactical, protocol, verification, little, sweeps, pfe, anova, scenarios):
        if only and fn.__name__ not in only:
            continue
        print("...", fn.__name__, flush=True)
        fn()
    json.dump(R, open(path, "w", encoding="utf-8"), ensure_ascii=False, default=float, indent=1)
    write_summary()
    print("OK ->", OUT)
    print("Звіт у текстовому вигляді: out/summary.txt")