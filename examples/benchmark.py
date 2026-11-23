"""Serial vs parallel timing. Parallel gains flatten (and can reverse) once process start-up
and result transfer outweigh the compute, so measure on your own machine."""
from absmodel import Timer, default_deal, generate_loan_tape, run_simulation


def main() -> None:
    pool = generate_loan_tape(500, seed=11)
    deal = default_deal(pool.balance)
    base = None
    for w in (1, 2, 4, 8):
        with Timer(f"{w} workers") as t:
            run_simulation(pool, deal, n_sims=4000, seed=1, workers=w, batch_size=250)
        base = base or t.elapsed
        print(f"workers={w}: {t.elapsed:6.1f}s  speed-up x{base / t.elapsed:.2f}")


if __name__ == "__main__":
    main()
