import argparse
from model import Config, RailwayModel

def main():
    ap = argparse.ArgumentParser(description="Модель залізничного сполучення A-B-C")
    ap.add_argument("--n", type=int, default=2, help="поїздів у кожному напрямку")
    ap.add_argument("--dwell", type=float, default=10.0, help="стоянка, хв")
    ap.add_argument("--speed", type=float, default=1.0, help="множник часу руху")
    ap.add_argument("--double", nargs="*", default=[], help="перегони з другою колією")
    ap.add_argument("--days", type=float, default=7, help="тривалість спостереження, доби")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plot", action="store_true", help="показати графік руху")
    a = ap.parse_args()

    cfg = Config(n_cw=a.n, n_ccw=a.n, dwell=a.dwell, speed_k=a.speed,
                 double_track=tuple(a.double), t_mod=(a.days + 1) * 1440,
                 seed=a.seed, record=a.plot)
    m = RailwayModel(cfg)
    r = m.run()

    print("=" * 60)
    print(" МОДЕЛЬ ЗАЛІЗНИЧНОГО СПОЛУЧЕННЯ МІЖ МІСТАМИ A, B, C")
    print("=" * 60)
    print(f" Поїздів: {a.n} cw + {a.n} ccw, стоянка {a.dwell} хв, час руху ×{a.speed}")
    print(f" Двоколійні перегони: {a.double or '—'}")
    print(f" Спостереження: {r['observed'] / 1440:.0f} діб (після 1 доби розгону)")
    print("-" * 60)
    print(f" Рейсів за добу:                       {r['trips_per_day']:.1f}")
    print(f" Середній час обороту поїзда:          {r['cycle']:.1f} хв")
    print(f" Середня затримка відправлення:        {r['mean_delay']:.2f} хв")
    for k, v in r["dispatch_delay"].items():
        print(f"    станція {k:<6} {v:6.2f} хв")
    print(" Завантаження перегонів: " +
          ", ".join(f"{s}: {100 * u:.1f}%" for s, u in r["seg_util"].items()))
    print("=" * 60)

    if a.plot:
        import matplotlib.pyplot as plt
        rows = {"A-B": 2, "B-C": 1, "A-C": 0}
        fig, ax = plt.subplots(figsize=(11, 3.5))
        for x, y, d, ts, te in m.moves:
            ax.barh(rows["-".join(sorted(x + y))], (te - ts) / 60, left=ts / 60,
                    color="#2a78d6" if d == "cw" else "#eb6834")
        ax.set_yticks(list(rows.values())); ax.set_yticklabels(list(rows))
        ax.set_xlabel("год"); ax.set_title("Зайнятість перегонів (синій — cw, помаранчевий — ccw)")
        plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()