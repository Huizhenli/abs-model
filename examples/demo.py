"""Base vs stressed vs turbo comparison on the same pool and seed.

Run:  python examples/demo.py [--plot] [--placeholder]   (--placeholder ignores data/calibration.json)
"""
import sys

import pandas as pd

from pathlib import Path

from absmodel import PaydownMode, ScenarioConfig, default_deal, generate_loan_tape, run_simulation


def main(plot: bool = False, placeholder: bool = False) -> None:
    from dataclasses import replace

    from absmodel.calibration import load_config
    cal = Path("data/calibration.json")
    if placeholder:
        cal = Path("/nonexistent")
    base_cfg = load_config(cal) if cal.exists() else ScenarioConfig()
    print("config:", "calibrated (data/calibration.json)" if cal.exists() else "placeholder defaults")
    pool = generate_loan_tape(500, seed=11)
    cases = {
        "base": (base_cfg, default_deal(pool.balance)),
        "stress (defaults x4)": (replace(base_cfg, default_scale=4.0), default_deal(pool.balance)),
        "severe (x4, values -30%)": (replace(base_cfg, default_scale=4.0, value_shock=0.30),
                                     default_deal(pool.balance)),
        "severe + turbo": (replace(base_cfg, default_scale=4.0, value_shock=0.30),
                           default_deal(pool.balance, turbo=True)),
        "severe + pro rata": (replace(base_cfg, default_scale=4.0, value_shock=0.30),
                              default_deal(pool.balance, mode=PaydownMode.PRO_RATA)),
    }
    pd.set_option("display.width", 200, "display.max_columns", 20)
    frames, results = [], {}
    for name, (cfg, deal) in cases.items():
        res = run_simulation(pool, deal, cfg, n_sims=2000, seed=42, workers=4)
        results[name] = res
        s = res.summary()[["tranche", "coupon", "mean_irr", "mean_dirr_bps", "rating", "avg_life_yrs", "p_loss"]]
        s.insert(0, "case", name)
        frames.append(s)
        print(f"{name:24s} pool net loss mean {res.pool_summary()['mean_cum_net_loss']:.2%}, "
              f"p99 {res.pool_summary()['p99_cum_net_loss']:.2%}")
    print()
    print(pd.concat(frames).round(4).to_string(index=False))

    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        base = results["base"]
        ax[0].hist(base.pool_cum_net_loss * 100, bins=40, color="#4c78a8")
        ax[0].set(title="Pool cumulative net loss, base case", xlabel="% of initial balance", ylabel="scenarios")
        for t in ["A", "B", "C"]:
            vals = [results[c].tranches[t].dirr_bps.mean() for c in cases]
            ax[1].plot(range(len(cases)), vals, marker="o", label=f"Tranche {t}")
        ax[1].set_xticks(range(len(cases)), [c.replace(" (", "\n(").replace(" +", "\n+") for c in cases], fontsize=7)
        ax[1].set(title="Expected DIRR by case", ylabel="bps")
        ax[1].set_yscale("symlog", linthresh=1)
        ax[1].set_ylim(0, 2000)
        ax[1].legend()
        fig.tight_layout()
        fig.savefig("docs/results.png", dpi=130)
        print("saved docs/results.png")


if __name__ == "__main__":
    main("--plot" in sys.argv, "--placeholder" in sys.argv)
