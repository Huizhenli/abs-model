import pytest

from absmodel import Asset, AssetKind, Car, FixedMortgage, Loan, LoanKind, LoanPool, level_payment
from absmodel import generate_loan_tape


def test_level_payment_amortises():
    bal, r, n = 10_000.0, 0.06, 36
    p = level_payment(bal, r, n)
    for _ in range(n):
        bal = bal * (1 + r / 12) - p
    assert abs(bal) < 1e-6


def test_zero_rate_payment():
    assert level_payment(1200, 0.0, 12) == 100


def test_validation():
    with pytest.raises(ValueError):
        Asset(-1)
    with pytest.raises(ValueError):
        Loan(1, LoanKind.AUTO, 100, 0.05, 12, 12, Car(100))  # age == term
    with pytest.raises(ValueError):
        LoanPool([])


def test_car_depreciates_home_appreciates():
    assert Car(10_000).expected_value(24) < 10_000
    assert Asset(10_000, AssetKind.PRIMARY_HOME).expected_value(24) > 10_000


def test_csv_round_trip(tmp_path):
    pool = generate_loan_tape(40, seed=1)
    pool.to_csv(tmp_path / "t.csv")
    back = LoanPool.from_csv(tmp_path / "t.csv")
    assert len(back) == len(pool)
    assert back.balance == pytest.approx(pool.balance)
    assert [l.variable for l in back] == [l.variable for l in pool]


def test_missing_column_rejected(tmp_path):
    df = generate_loan_tape(5).to_dataframe().drop(columns=["spread"])
    with pytest.raises(ValueError, match="missing columns"):
        LoanPool.from_dataframe(df)


def test_generator_deterministic_and_valid():
    a, b = generate_loan_tape(30, seed=9), generate_loan_tape(30, seed=9)
    assert a.to_dataframe().equals(b.to_dataframe())
    assert all(l.remaining_term > 0 and l.balance > 0 for l in a)
