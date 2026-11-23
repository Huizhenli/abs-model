"""Download the public FRED series used for calibration into data/fred/ (git-ignored).

No API key needed (uses FRED's public CSV endpoint). Underlying series come from third
parties (Federal Reserve, S&P/Case-Shiller, Freddie Mac); check their terms before
redistributing the raw files.
"""
import sys
import urllib.request
from pathlib import Path

SERIES = {
    "TB3MS": "3-month Treasury bill, secondary market rate (monthly, %)",
    "MORTGAGE30US": "30-year fixed mortgage rate, Freddie Mac PMMS (weekly, %)",
    "TERMCBAUTO48NS": "Finance rate on 48-month new-auto loans, commercial banks (%)",
    "CSUSHPINSA": "S&P/Case-Shiller US National Home Price Index, NSA",
    "CORSFRMACBS": "Charge-off rate, single-family residential mortgages, all banks (annualised %, quarterly)",
    "DRSFRMACBS": "Delinquency rate, single-family residential mortgages, all banks (%, quarterly)",
    "CORCACBS": "Charge-off rate, consumer loans, all banks (annualised %, quarterly)",
}


def main(out: Path = Path("data/fred")) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for sid in SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        with urllib.request.urlopen(url, timeout=60) as r:
            (out / f"{sid}.csv").write_bytes(r.read())
        print("downloaded", sid)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/fred"))
