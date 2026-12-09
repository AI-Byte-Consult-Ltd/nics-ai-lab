"""Turn a broker trade report (file saved from the MT5 / MT4 terminal) into own_trades_<label>.csv.

For accounts whose terminal is not on the laptop (prop challenge, MT4 contest) or trades
someone shared with us as a report. Same columns as scripts/fetch_mt5_history.py, plus:
  price_basis  "foreign": prices are the report broker's, not our feed's; training shifts
               entry / SL / TP by the median price gap to our candles (data.rebase_foreign)
  server_utc   hours the report's server clock was ahead of UTC (times below are UTC)

Accepted reports:
  MT5 "Trade History Report" / "Отчет торговой истории" (.xlsx, English or Russian terminal; History tab -> Report -> Open XML): Positions; SL/TP are
      taken from the order that opened the position (the Positions table shows the LAST SL/TP,
      often moved to breakeven), else from the Positions table.
  MT5 "Trade Account Report" (.xlsx, Trade tab): only open positions and pending orders, so
      nothing closed to import; reported and skipped.
  MT4 "Detailed Statement" (.htm): Closed Transactions (SL/TP there are the last ones).

Server clock: brokers on "New York close" time run UTC+3 while the US is on summer time and
UTC+2 otherwise; that is the default (--server-utc auto). Check one trade against a public
price (see docs) and pass --server-utc 2 / 3 if the broker differs.

The account number and the account holder's name are NOT written; only --label.

  python scripts/import_broker_report.py --report ReportHistory-123.xlsx --label prop --out data/own_trades
  python scripts/import_broker_report.py --report DetailedStatement.htm --label contest-mt4 --out data/own_trades

Rows already in an existing own_trades_<label>.csv (same position id) are kept once, so
importing a newer report of the same account only adds the new positions.
"""
import argparse
import csv
import hashlib
import html
import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

COLS = ["label", "position_id", "symbol", "direction", "volume", "open_time", "open_price", "stop_loss",
        "take_profit", "close_time", "close_price", "profit", "commission", "swap", "net", "magic", "source",
        "price_basis", "server_utc"]


def _us_dst(day: date) -> bool:
    """US summer time: second Sunday of March .. first Sunday of November."""
    def nth_sunday(y, m, n):
        d = date(y, m, 1)
        d += timedelta(days=(6 - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    return nth_sunday(day.year, 3, 2) <= day < nth_sunday(day.year, 11, 1)


def server_offset(local: datetime, fixed: str) -> int:
    if fixed != "auto":
        return int(fixed)
    return 3 if _us_dst(local.date()) else 2


def to_utc(text: str, fixed: str) -> tuple[str, int]:
    local = datetime.strptime(text.strip(), "%Y.%m.%d %H:%M:%S")
    off = server_offset(local, fixed)
    return (local - timedelta(hours=off)).replace(tzinfo=timezone.utc).isoformat(), off


def num(x) -> float | None:
    if x is None:
        return None
    s = str(x).replace("\xa0", "").replace(" ", "").strip()
    if not s:
        return None
    if s[-1:].upper() == "K":  # MT5 writes 1000 units of crypto as "1K"
        return float(s[:-1]) * 1000
    try:
        return float(s)
    except ValueError:
        return None


def level(x) -> float | str:
    v = num(x)
    return v if v else ""  # 0 / empty = no level


HISTORY_TITLES = ("Trade History Report", "Отчет торговой истории", "Отчёт торговой истории")


def read_mt5_xlsx(path: Path) -> tuple[list[dict], dict]:
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).active
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    title = str(rows[0][0] or "") if rows else ""
    info = {"report": title}
    for r in rows[:6]:
        if r and r[0] in ("Account:", "Торговый счет:"):
            m = re.search(r"\((.*)\)", str(r[3] if len(r) > 3 and r[3] else next((c for c in r[1:] if c), "")))
            info["account_terms"] = m.group(1) if m else ""
        if r and r[0] in ("Company:", "Компания:"):
            info["broker"] = next((c for c in r[1:] if c), "")
    if title not in HISTORY_TITLES:
        return [], info

    def section(*names):
        for i, r in enumerate(rows):
            if r and r[0] in names:
                return i
        return None

    p0, o0, d0 = section("Positions", "Позиции"), section("Orders", "Ордера"), section("Deals", "Сделки")
    order_sltp = {}
    if o0 is not None:
        for r in rows[o0 + 2:(d0 or len(rows))]:
            if not r or not isinstance(r[1], (int, float)):
                continue
            state = str(r[9] if len(r) > 9 else "").lower()  # column "State" / "Состояние"
            if "filled" in state or "исполн" in state:
                order_sltp[int(r[1])] = (level(r[6]), level(r[7]))
    out = []
    for r in rows[p0 + 2:(o0 or len(rows))]:
        if not r or not isinstance(r[1], (int, float)) or not r[8]:
            continue
        pid = int(r[1])
        sl, tp = order_sltp.get(pid, ("", ""))
        if sl == "" and tp == "":
            sl, tp = level(r[6]), level(r[7])
        out.append({"position_id": pid, "symbol": r[2], "type": r[3], "volume": num(r[4]), "open": r[0],
                    "open_price": num(r[5]), "sl": sl, "tp": tp, "close": r[8], "close_price": num(r[9]),
                    "commission": num(r[10]) or 0.0, "swap": num(r[11]) or 0.0, "profit": num(r[12]) or 0.0,
                    "sltp_from": "opening order" if pid in order_sltp else "positions table"})
    return out, info


def read_mt4_htm(path: Path) -> tuple[list[dict], dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    info = {"report": "MT4 Detailed Statement"}
    m = re.search(r"<b>([^<]*(?:Limited|Ltd|LLC|Inc)[^<]*)</b>", text)
    if m:
        info["broker"] = html.unescape(m.group(1)).strip()
    out, section = [], None
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S | re.I):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]
        if cells and cells[0].endswith(":") and len(cells) == 1:
            section = cells[0]
            continue
        if section != "Closed Transactions:" or len(cells) < 14 or not cells[0].isdigit():
            continue
        if cells[2] not in ("buy", "sell") or not cells[8]:
            continue  # balance rows, cancelled orders, still open
        out.append({"position_id": int(cells[0]), "symbol": cells[4], "type": cells[2], "volume": num(cells[3]),
                    "open": cells[1], "open_price": num(cells[5]), "sl": level(cells[6]), "tp": level(cells[7]),
                    "close": cells[8], "close_price": num(cells[9]), "commission": num(cells[10]) or 0.0,
                    "swap": (num(cells[12]) or 0.0) + (num(cells[11]) or 0.0), "profit": num(cells[13]) or 0.0,
                    "sltp_from": "statement (last SL/TP)"})
    return out, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--label", required=True, help="short label, e.g. prop, contest-mt4; never an account number or a name")
    ap.add_argument("--out", required=True, help="folder for own_trades_<label>.csv, e.g. data/own_trades")
    ap.add_argument("--server-utc", default="auto", help="hours the server clock is ahead of UTC, or auto (2/3 by US DST)")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,30}", args.label):
        sys.exit("label: lowercase letters, digits, dashes")
    path = Path(args.report)
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    trades, info = read_mt4_htm(path) if raw[:2000].lower().find(b"<html") >= 0 or path.suffix.lower() in (".htm", ".html") \
        else read_mt5_xlsx(path)
    rows = []
    for t in trades:
        ot, off = to_utc(str(t["open"]), args.server_utc)
        ct, _ = to_utc(str(t["close"]), args.server_utc)
        net = round(t["profit"] + t["commission"] + t["swap"], 2)
        rows.append({"label": args.label, "position_id": t["position_id"], "symbol": t["symbol"],
                     "direction": "LONG" if t["type"] == "buy" else "SHORT", "volume": t["volume"],
                     "open_time": ot, "open_price": t["open_price"], "stop_loss": t["sl"], "take_profit": t["tp"],
                     "close_time": ct, "close_price": t["close_price"], "profit": round(t["profit"], 2),
                     "commission": round(t["commission"], 2), "swap": round(t["swap"], 2), "net": net, "magic": "",
                     "source": f"report:{sha[:12]}", "price_basis": "foreign", "server_utc": off})
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"own_trades_{args.label}.csv"
    old = list(csv.DictReader(open(dest, encoding="utf-8"))) if dest.exists() else []
    have = {str(r["position_id"]) for r in old}
    new = [r for r in rows if str(r["position_id"]) not in have]
    allrows = sorted(old + new, key=lambda r: r["open_time"])
    with open(dest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    times = [r["open_time"] for r in allrows]
    prov = out_dir / "provenance.json"
    p = json.loads(prov.read_text(encoding="utf-8")) if prov.exists() else {}
    entry = p.setdefault(args.label, {"imports": []})
    entry["imports"].append({
        "report_file": path.name, "report_sha256": sha, "report_kind": info.get("report", ""),
        "broker": info.get("broker", ""), "account_terms": info.get("account_terms", ""),
        "server_utc": args.server_utc, "closed_positions_in_report": len(rows), "added": len(new),
        "duplicates_skipped": len(rows) - len(new),
        "with_sl_tp": sum(1 for r in new if r["stop_loss"] and r["take_profit"]),
        "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    entry.update(positions=len(allrows), first_open=times[0] if times else None, last_open=times[-1] if times else None)
    prov.write_text(json.dumps(p, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{info.get('report', '?')}: {len(rows)} closed positions, {len(new)} new -> {dest}"
          f" ({len(allrows)} total, {times[0][:10] if times else '-'} .. {times[-1][:10] if times else '-'})")


if __name__ == "__main__":
    main()
