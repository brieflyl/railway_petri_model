import random
from dataclasses import dataclass, field
from petri import PetriNet

CITIES = ("A", "B", "C")
NEXT = {"cw": {"A": "B", "B": "C", "C": "A"},
        "ccw": {"A": "C", "C": "B", "B": "A"}}


def seg_name(x, y):
    return "-".join(sorted((x, y)))


@dataclass
class Config:
    n_cw: int = 2
    n_ccw: int = 2
    platforms: int = 3
    travel: dict = field(default_factory=lambda: {
        "A-B": (50.0, 8.0), "B-C": (40.0, 5.0), "A-C": (60.0, 10.0)})
    speed_k: float = 1.0
    dwell: float = 10.0
    double_track: tuple = ()
    t_mod: float = 8 * 1440.0
    warmup: float = 1440.0
    seed: int = None
    record: bool = False


class RailwayModel:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.net = PetriNet("railway", seed=cfg.seed)
        self.rng = random.Random(None if cfg.seed is None else cfg.seed + 7)
        self.moves = []
        self._open = {}
        self.ready_q = {}
        self.waits = {}
        self._build()
        if cfg.record:
            self.series = ([], [])
            self.net.trace = self._trace

    def _build(self):
        cfg, net, rng = self.cfg, self.net, self.rng
        start, at = {}, {c: 0 for c in CITIES}
        for d, n in (("cw", cfg.n_cw), ("ccw", cfg.n_ccw)):
            for i in range(n):
                c = CITIES[i % 3]
                start[(c, d)] = start.get((c, d), 0) + 1
                at[c] += 1
        for c in CITIES:
            if at[c] > cfg.platforms:
                raise ValueError(f"на станції {c} більше поїздів, ніж колій")
            net.place(f"Plat_{c}", cfg.platforms - at[c])
            for d in ("cw", "ccw"):
                net.place(f"Arr_{c}_{d}")
                net.place(f"Ready_{c}_{d}", start.get((c, d), 0))
        for s in cfg.travel:
            if s in cfg.double_track:
                net.place(f"Seg_{s}_cw", 1)
                net.place(f"Seg_{s}_ccw", 1)
            else:
                net.place(f"Seg_{s}", 1)

        for c in CITIES:
            for d in ("cw", "ccw"):
                y = NEXT[d][c]
                s = seg_name(c, y)
                sp = f"Seg_{s}_{d}" if s in cfg.double_track else f"Seg_{s}"
                run = net.place(f"Run_{c}{y}")
                tw = net.transition(f"T_dwell_{c}_{d}", delay=(lambda: cfg.dwell))
                tw.add_input(net.places[f"Arr_{c}_{d}"]).add_output(net.places[f"Ready_{c}_{d}"])
                key = f"{c}_{d}"
                self.ready_q[key] = [0.0] * start.get((c, d), 0)
                self.waits[key] = []
                tw.on_exit = (lambda n, pl, key=key: self.ready_q[key].append(n.time))
                td = net.transition(f"T_dep_{c}_{d}")
                td.add_input(net.places[f"Ready_{c}_{d}"])
                td.add_input(net.places[sp])
                td.add_input(net.places[f"Plat_{y}"])
                td.add_output(net.places[f"Plat_{c}"]).add_output(run)
                td.on_enter = (lambda n, pl, s=s, d=d, c=c, y=y: self._dep(n, s, d, c, y))
                a, h = cfg.travel[s]
                a, h = a * cfg.speed_k, h * cfg.speed_k
                tr = net.transition(f"T_run_{c}{y}",
                                    delay=(lambda a=a, h=h: rng.uniform(a - h, a + h)))
                tr.add_input(run)
                tr.add_output(net.places[f"Arr_{y}_{d}"]).add_output(net.places[sp])
                tr.on_exit = (lambda n, pl, c=c, y=y: self._arr(n, c, y))

    def _dep(self, net, s, d, c, y):
        t0 = self.ready_q[f"{c}_{d}"].pop(0)
        if net.time >= self.cfg.warmup:
            self.waits[f"{c}_{d}"].append(net.time - t0)
        if self.cfg.record:
            self._open[(c, y)] = (net.time, d)

    def _arr(self, net, c, y):
        if self.cfg.record:
            t0, d = self._open.pop((c, y))
            self.moves.append((c, y, d, t0, net.time))

    def _trace(self, net, event, tr):
        if tr.name.startswith(("T_dep", "T_dwell")):
            w = sum(p.mark for n, p in net.places.items() if n.startswith("Ready_"))
            t, v = self.series
            if t and t[-1] == net.time:
                v[-1] = w
            else:
                t.append(net.time); v.append(w)

    def run(self):
        self.net.run(self.cfg.t_mod, self.cfg.warmup)
        return self.results()

    def results(self):
        net, cfg = self.net, self.cfg
        T = net.observed
        r = {"observed": T}
        trips = sum(t.exited for n, t in net.transitions.items() if n.startswith("T_run_"))
        r["trips_per_day"] = trips / (T / 1440)
        delay, n_dep, wait_area = {}, 0, 0.0
        for c in CITIES:
            for d in ("cw", "ccw"):
                L = net.mean_mark(f"Ready_{c}_{d}")
                n = net.transitions[f"T_dep_{c}_{d}"].entered
                delay[f"{c}_{d}"] = L / (n / T) if n else 0.0
                n_dep += n
                wait_area += L * T
        r["dispatch_delay"] = delay
        r["direct_delay"] = {k: (sum(v) / len(v) if v else 0.0) for k, v in self.waits.items()}
        allw = [w for v in self.waits.values() for w in v]
        r["mean_delay_direct"] = sum(allw) / len(allw) if allw else 0.0
        r["max_delay"] = max(allw) if allw else 0.0
        r["mean_delay"] = wait_area / n_dep if n_dep else 0.0
        r["mean_waiting_trains"] = wait_area / T
        r["seg_util"] = {}
        for s in cfg.travel:
            if s in cfg.double_track:
                r["seg_util"][s] = 1 - (net.mean_mark(f"Seg_{s}_cw") + net.mean_mark(f"Seg_{s}_ccw")) / 2
            else:
                r["seg_util"][s] = 1 - net.mean_mark(f"Seg_{s}")
        r["plat_busy"] = {c: cfg.platforms - net.mean_mark(f"Plat_{c}") for c in CITIES}
        n_tr = cfg.n_cw + cfg.n_ccw
        r["cycle"] = 3 * n_tr * 1440 / r["trips_per_day"] if trips else 0.0
        return r


def simulate(**kw):
    return RailwayModel(Config(**kw)).run()


if __name__ == "__main__":
    r = simulate(seed=1)
    for k, v in r.items():
        print(k, v)