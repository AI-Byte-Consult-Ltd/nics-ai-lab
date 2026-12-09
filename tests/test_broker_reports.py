"""Broker reports -> own_trades_<label>.csv, symbol matching, price rebasing and duplicates.

  python tests/test_broker_reports.py
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.market import data as market  # noqa: E402

MT4 = """<html><head><title>Statement: 1 - X</title></head><body>
<div><b>Example Broker Limited</b></div><table>
<tr><td>Account: 1</td><td>Name: X</td></tr>
<tr><td colspan=13><b>Closed Transactions:</b></td></tr>
<tr><td>Ticket</td><td>Open Time</td><td>Type</td><td>Size</td><td>Item</td><td>Price</td><td>S / L</td><td>T / P</td>
<td>Close Time</td><td>Price</td><td>Commission</td><td>Taxes</td><td>Swap</td><td>Profit</td></tr>
<tr><td>11</td><td>2026.12.04 02:40:19</td><td>sell</td><td>0.01</td><td>btcusdt</td><td>53023.50</td><td>51260.71</td>
<td>49585.70</td><td>2026.12.04 12:00:20</td><td>50515.30</td><td>-1.59</td><td>0.00</td><td>0.00</td><td>25.08</td></tr>
<tr><td>12</td><td>2026.07.01 10:00:00</td><td>buy</td><td>1.00</td><td>xauusd</td><td>3000.00</td><td>2990.00</td>
<td>3020.00</td><td>2026.07.01 11:00:00</td><td>3020.00</td><td>-0.10</td><td>0.00</td><td>0.00</td><td>20.00</td></tr>
<tr><td>13</td><td>2026.12.05 20:31:26</td><td>sell limit</td><td>0.01</td><td>btcusdt</td><td>45500</td><td>46150</td>
<td>45000</td><td>2026.12.05 21:00:00</td><td>45117</td><td>0</td><td>0</td><td>0</td><td>0</td></tr>
<tr><td>14</td><td>2026.12.04 23:04:00</td><td>sell</td><td>0.20</td><td>us2000</td><td>2767.98</td><td>2791.43</td>
<td>2716.81</td><td></td><td>2772.49</td><td>-0.02</td><td>0.00</td><td>0.07</td><td>-0.90</td></tr>
<tr><td colspan=13><b>Working Orders:</b></td></tr>
</table></body></html>"""


def check_import() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        rep = Path(tmp) / "DetailedStatement.htm"
        rep.write_text(MT4)
        out = Path(tmp) / "own"
        for _ in range(2):  # the second import of the same report adds nothing
            subprocess.run([sys.executable, str(ROOT / "scripts/import_broker_report.py"), "--report", str(rep),
                            "--label", "contest", "--out", str(out)], check=True)
        rows = list(csv.DictReader(open(out / "own_trades_contest.csv")))
        assert [r["position_id"] for r in rows] == ["12", "11"], rows  # closed buy/sell only, by open time
        winter, summer = rows[1], rows[0]
        assert winter["open_time"] == "2026-12-04T00:40:19+00:00" and winter["server_utc"] == "2"
        assert summer["open_time"] == "2026-07-01T07:00:00+00:00" and summer["server_utc"] == "3"
        assert winter["direction"] == "SHORT" and winter["price_basis"] == "foreign"
        assert abs(float(winter["net"]) - 23.49) < 1e-9
        prov = json.loads((out / "provenance.json").read_text())["contest"]
        assert prov["positions"] == 2 and [i["added"] for i in prov["imports"]] == [2, 0]
        assert prov["imports"][0]["broker"] == "Example Broker Limited"
        assert "1" not in json.dumps(prov["imports"][0]["account_terms"])  # no account number written


def check_russian_mt5() -> None:
    import openpyxl
    with tempfile.TemporaryDirectory() as tmp:
        wb = openpyxl.Workbook(); ws = wb.active
        for r in (["Отчет торговой истории"], ["Имя:", "X"], ["Торговый счет:", "1 (EUR, Broker-Live, real, Hedge)"],
                  ["Компания:", "Broker Ltd"], ["Дата:", "2026.12.08 16:47"], ["Позиции"],
                  ["Время", "Позиция", "Символ", "Тип", "Объем", "Цена", "S / L", "T / P", "Время", "Цена", "Комиссия", "Своп", "Прибыль"],
                  ["2026.11.05 20:41:30", 7, "BTCUSD", "sell", "0.01", 76109.08, 76200.0, 75546.47, "2026.11.05 20:51:08", 76101.3, 0, 0, 0.07],
                  ["Ордера"], ["Время открытия", "Ордер", "Символ", "Тип", "Объем", "Цена", "S / L", "T / P", "Время", "Состояние", "Комментарий"],
                  ["2026.11.05 20:41:30", 7, "BTCUSD", "sell", "0.01", 76109.08, 76851.33, 75546.47, "2026.11.05 20:41:30", "filled", ""],
                  ["Сделки"]):
            ws.append(r)
        rep = Path(tmp) / "ReportHistory.xlsx"; wb.save(rep)
        out = Path(tmp) / "own"
        subprocess.run([sys.executable, str(ROOT / "scripts/import_broker_report.py"), "--report", str(rep),
                        "--label", "ru", "--out", str(out)], check=True)
        rows = list(csv.DictReader(open(out / "own_trades_ru.csv")))
        assert len(rows) == 1 and rows[0]["stop_loss"] == "76851.33", rows  # SL from the opening order
        assert json.loads((out / "provenance.json").read_text())["ru"]["imports"][0]["broker"] == "Broker Ltd"


def check_symbols() -> None:
    known = {"US500", "BTC/USD", "ETH/USD", "US2000.r", "FRA40.r", "NVIDIA", "SPCX", "USOUSD", "GER40", "US100",
             "CAD/JPY", "XAU/USD"}
    for raw, want in (("btcusdt", "BTC/USD"), ("ETHUSDt", "ETH/USD"), ("DOGEUSDt", None), ("us2000", "US2000.r"),
                      ("ger_40", "GER40"), ("FRA_40", "FRA40.r"), ("spx500", "US500"), ("ustec", "US100"),
                      ("SPCX.us", "SPCX"), ("NVDA.us", "NVIDIA"), ("USOIL", "USOUSD"), ("CADJPY", "CAD/JPY"),
                      ("PG.us", None)):
        got = market.canonical_symbol(raw, known)
        assert got == want, (raw, got, want)


def series(price: float, n: int = 200) -> market.Series:
    t = np.arange(n, dtype=float) * 900 + 1_800_000_000
    c = np.full(n, price)
    return market.Series("XAU/USD", "15min", False, t, c, c + 1, c - 1, c, np.ones(n), np.zeros(n))


def check_rebase_and_duplicates() -> None:
    s = series(3000.0)
    t = float(s.t[50]) + 100
    base = {"kind": "own_trade", "symbol": "XAU/USD", "direction": 1, "sl": 2995.0, "tp1": 3015.0}
    setups = [
        {**base, "id": "a", "t": t, "entry": 3005.0, "sl": 3000.0, "tp1": 3020.0, "label": "rep", "price_basis": "foreign"},
        {**base, "id": "b", "t": t + 900, "entry": 3006.0, "sl": 3001.0, "tp1": 3021.0, "label": "rep", "price_basis": "foreign"},
        {**base, "id": "c", "t": t, "entry": 3000.0, "label": "own", "price_basis": ""},
    ]
    out, counts = market.rebase_foreign(setups, {"XAU/USD": s})
    a = next(x for x in out if x["id"] == "a")
    assert counts["shifted"] == 2 and abs(a["price_gap"] - 5.5) < 1e-9, (counts, a)  # median of 5 and 6
    assert abs((a["entry"] - a["sl"]) - 5.0) < 1e-9 and abs((a["tp1"] - a["entry"]) - 15.0) < 1e-9  # distances kept
    assert next(x for x in out if x["id"] == "c")["entry"] == 3000.0  # our own broker's trade untouched
    far = [{**setups[0], "entry": 4000.0, "sl": 3990.0, "tp1": 4020.0}]
    assert market.rebase_foreign(far, {"XAU/USD": s})[1]["gap_too_big"] == 1
    assert market.rebase_foreign(far, {})[1]["no_bars"] == 1

    idea = {"id": "sig", "kind": "scanner_scheduled", "symbol": "XAU/USD", "direction": 1, "t": t - 300, "entry": 1, "sl": 0, "tp1": 2}
    rows = [idea,
            {**base, "id": "own-x-1", "t": t, "entry": 3000.0, "label": "x"},              # executes the idea
            {**base, "id": "own-x-2", "t": t + 5 * 3600, "entry": 3000.0, "label": "x"},   # later, kept
            {**base, "id": "own-y-9", "t": t + 3 * 3600, "entry": 3000.0, "label": "y"},   # same position, other file
            {**base, "id": "own-x-3", "t": t + 5 * 3600 + 60, "entry": 3000.0, "label": "x"}]  # grid re-entry, kept
    skipped: dict = {}
    kept = [x["id"] for x in market.dedupe_own_trades(rows, skipped)]
    assert kept == ["sig", "own-x-2", "own-x-3"], kept
    assert skipped == {"own_trade:same_as_our_idea": 1, "own_trade:duplicate_position": 1}, skipped


def main() -> None:
    check_import()
    check_russian_mt5()
    check_symbols()
    check_rebase_and_duplicates()
    print("BROKER REPORT TESTS PASSED")


if __name__ == "__main__":
    main()
