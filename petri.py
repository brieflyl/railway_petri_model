import math
import random

class Place:

    def __init__(self, name, mark=0):
        self.name = name
        self.mark = mark
        self.init_mark = mark
        self.reset_stats()

    def reset_stats(self):
        self.area = 0.0
        self.max_mark = self.mark
        self.min_mark = self.mark

    def accumulate(self, dt):
        self.area += self.mark * dt

    def touch(self):
        if self.mark > self.max_mark:
            self.max_mark = self.mark
        if self.mark < self.min_mark:
            self.min_mark = self.mark


class Arc:

    def __init__(self, place, weight=1, inhibitor=False):
        self.place = place
        self.weight = weight
        self.inhibitor = inhibitor


class Transition:

    def __init__(self, name, delay=None, priority=0, channels=math.inf):
        self.name = name
        self.inputs = []
        self.outputs = []
        self.delay = delay if delay is not None else (lambda: 0.0)
        self.priority = priority
        self.channels = channels
        self.buffer = []
        self.on_enter = None
        self.on_exit = None
        self.reset_stats()

    def reset_stats(self):
        self.entered = 0
        self.exited = 0
        self.busy_area = 0.0

    def add_input(self, place, weight=1, inhibitor=False):
        self.inputs.append(Arc(place, weight, inhibitor))
        return self

    def add_output(self, place, weight=1):
        self.outputs.append(Arc(place, weight))
        return self

    def get_priority(self, net):
        return self.priority(net) if callable(self.priority) else self.priority

    @staticmethod
    def _w(arc, arg):
        return arc.weight(arg) if callable(arc.weight) else arc.weight

    def is_enabled(self, net):
        if len(self.buffer) >= self.channels:
            return False
        for arc in self.inputs:
            w = self._w(arc, net)
            if arc.inhibitor:
                if arc.place.mark >= w:
                    return False
            elif arc.place.mark < w:
                return False
        return True

    def enter(self, net):
        payload = {}
        for arc in self.inputs:
            if arc.inhibitor:
                continue
            w = self._w(arc, net)
            arc.place.mark -= w
            arc.place.touch()
            payload[arc.place.name] = payload.get(arc.place.name, 0) + w
        if self.on_enter:
            self.on_enter(net, payload)
        t_out = net.time + float(self.delay())
        self.buffer.append((t_out, payload))
        self.entered += 1

    def next_exit_time(self):
        return min(t for t, _ in self.buffer) if self.buffer else math.inf

    def exit(self, net, t):
        rest = []
        for t_out, payload in self.buffer:
            if abs(t_out - t) < 1e-9:
                for arc in self.outputs:
                    w = self._w(arc, payload)
                    arc.place.mark += w
                    arc.place.touch()
                if self.on_exit:
                    self.on_exit(net, payload)
                self.exited += 1
            else:
                rest.append((t_out, payload))
        self.buffer = rest


class PetriNet:

    def __init__(self, name="net", seed=None):
        self.name = name
        self.places = {}
        self.transitions = {}
        self.time = 0.0
        self.rng = random.Random(seed)
        self.warmup_hooks = []
        self.trace = None

    def place(self, name, mark=0):
        p = Place(name, mark)
        self.places[name] = p
        return p

    def transition(self, name, **kw):
        t = Transition(name, **kw)
        self.transitions[name] = t
        return t

    def marking(self):
        return {n: p.mark for n, p in self.places.items()}

    def _fire_enabled(self):
        trs = list(self.transitions.values())
        while True:
            enabled = [t for t in trs if t.is_enabled(self)]
            if not enabled:
                return
            pr = [t.get_priority(self) for t in enabled]
            best = max(pr)
            cand = [t for t, p in zip(enabled, pr) if p == best]
            t = cand[0] if len(cand) == 1 else self.rng.choice(cand)
            t.enter(self)
            if self.trace:
                self.trace(self, "enter", t)

    def _accumulate(self, dt):
        if dt <= 0:
            return
        for p in self.places.values():
            p.accumulate(dt)
        for t in self.transitions.values():
            t.busy_area += len(t.buffer) * dt

    def reset_stats(self):
        for p in self.places.values():
            p.reset_stats()
        for t in self.transitions.values():
            t.reset_stats()
        for h in self.warmup_hooks:
            h(self)

    def run(self, t_mod, warmup=0.0):
        self.t_mod = t_mod
        self.warmup = warmup
        stats_started = warmup <= 0
        if stats_started:
            self.reset_stats()
        while True:
            self._fire_enabled()
            t_next = min(t.next_exit_time() for t in self.transitions.values())
            if not stats_started and t_next >= warmup:
                self._accumulate(warmup - self.time)
                self.time = warmup
                self.reset_stats()
                stats_started = True
            if t_next > t_mod:
                self._accumulate(t_mod - self.time)
                self.time = t_mod
                break
            self._accumulate(t_next - self.time)
            self.time = t_next
            for t in self.transitions.values():
                if t.buffer and abs(t.next_exit_time() - t_next) < 1e-9:
                    t.exit(self, t_next)
                    if self.trace:
                        self.trace(self, "exit", t)
        return self

    @property
    def observed(self):
        return self.t_mod - self.warmup

    def mean_mark(self, name):
        return self.places[name].area / self.observed

    def mean_busy(self, name):
        return self.transitions[name].busy_area / self.observed
