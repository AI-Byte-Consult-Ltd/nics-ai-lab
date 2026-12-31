"""NICS Language task "card": the short "why" and "risk" lines of a scanner signal card.

Today these lines in the Telegram signal card are written by a third-party model in
[01 CORE]. This task teaches our own model to write them from the signal's facts.
Everything here is written by us; no output of any other model is used.

Rules built into the format:
  * The facts line holds only closed-vocabulary fields computed by the scanner code, so
    no free text (news, a user's message) ever reaches the model.
  * The model writes no numbers, tickers or prices; the card shows those from the
    scanner's own fields.
  * Every line the model writes must be one of OUR sentences for a fact that is TRUE for
    this signal (checked by code in check()). So the model can only choose and phrase
    among true statements: it cannot claim "the daily trend agrees" when it does not.
  * A card whose lines fail the check is shown with the template lines instead.

Record layout (one line of the token stream):
  <|in|><|task:card|><|lang:ru|> dir=long setup=breakout htf=agree d1=against level=near stage=late event=yes<|out|>
  + why line
  + why line
  ! risk line
  ! risk line<|end|>
"""
from __future__ import annotations

import itertools
import random
import re
from typing import Iterator

CARD_LANGUAGES: tuple[str, ...] = ("ru", "en", "es")  # the languages of the signal card

FIELDS: dict[str, tuple[str, ...]] = {
    "dir": ("long", "short"),
    "setup": ("breakout", "pullback", "range", "other"),
    "htf": ("agree", "partial", "against"),
    "d1": ("with", "flat", "against"),
    "level": ("near", "clear"),
    "stage": ("early", "mid", "late"),
    "event": ("yes", "no"),
}
FIELD_ORDER = tuple(FIELDS)
WHY_LINES = 2
MAX_RISKS = 2

# Sentence key -> variants per language. {a|b} is expanded per direction as long|short.
BANK: dict[str, dict[str, list[str]]] = {
    "ru": {
        "setup_breakout": [
            "Цена пробила локальный уровень и удержалась за ним, сетап на продолжение {вверх|вниз}.",
            "Пробой уровня подтверждён закрытиями свечей, движение {вверх|вниз} продолжается.",
            "Сканер видит принятый пробой: цена закрепилась {выше|ниже} уровня.",
        ],
        "setup_pullback": [
            "После отката цена вернулась в направлении тренда, вход {в покупку|в продажу} по откату.",
            "Коррекция завершилась у зоны поддержки тренда, сетап на продолжение {вверх|вниз}.",
            "Вход по откату: цена снова идёт {вверх|вниз} после паузы.",
        ],
        "setup_range": [
            "Цена у границы диапазона, сетап на возврат {вверх|вниз} внутрь коридора.",
            "Работа от края коридора: ожидается движение {вверх|вниз} к его середине.",
        ],
        "setup_other": [
            "Сканер нашёл техническую конструкцию в сторону {покупки|продажи}.",
            "Технический сетап NICS указывает на движение {вверх|вниз}.",
        ],
        "why_htf": [
            "Старшие таймфреймы смотрят в ту же сторону.",
            "Тренд на пятнадцатиминутках и часе совпадает с направлением сделки.",
            "Часовой тренд поддерживает {покупку|продажу}.",
        ],
        "why_d1": [
            "Дневной тренд на стороне сделки.",
            "Дневной и недельный фон {растущий|падающий}, сделка по тренду.",
        ],
        "why_early": [
            "Вход ранний, движение ещё не растрачено.",
            "Цена прошла только малую часть дневного хода.",
        ],
        "why_engine": [
            "Вход, стоп и цели рассчитаны движком NICS по структуре рынка.",
            "Стоп стоит за структурным уровнем, цели по ступеням риска.",
        ],
        "risk_event": [
            "Скоро важное событие календаря, возможен резкий ход.",
            "Впереди событие из экономического календаря, волатильность может вырасти.",
        ],
        "risk_d1": [
            "Сделка против дневного тренда, движение может быть коротким.",
            "Дневной фон {падающий|растущий}, это контртрендовая идея.",
        ],
        "risk_level": [
            "Рядом сильный уровень, цена может от него отскочить.",
            "Близко дневной уровень на пути к целям.",
        ],
        "risk_late": [
            "Вход поздний, большая часть хода уже пройдена.",
            "Движение уже растянуто, возможен откат до целей.",
        ],
        "risk_htf": [
            "Старшие таймфреймы не подтверждают направление полностью.",
            "Часовой тренд не на стороне сделки.",
        ],
        "risk_base": [
            "Рынок может развернуться, стоп обязателен.",
            "Риск на сделку держите в своих пределах, стоп не переносите.",
        ],
    },
    "en": {
        "setup_breakout": [
            "Price broke a local level and held beyond it, a continuation setup {up|down}.",
            "The level break is confirmed by candle closes, the move {up|down} continues.",
            "The scanner sees an accepted breakout: price settled {above|below} the level.",
        ],
        "setup_pullback": [
            "After a pullback price turned back with the trend, a {buy|sell} entry on the dip.",
            "The correction ended near trend support, a continuation setup {up|down}.",
            "Pullback entry: price moves {up|down} again after a pause.",
        ],
        "setup_range": [
            "Price is at the edge of a range, a setup for a move {up|down} back inside.",
            "Trading from the edge of the corridor: a move {up|down} toward its middle is expected.",
        ],
        "setup_other": [
            "The scanner found a technical pattern on the {buy|sell} side.",
            "The NICS technical setup points to a move {up|down}.",
        ],
        "why_htf": [
            "Higher timeframes point the same way.",
            "The fifteen minute and hourly trend agree with the trade.",
            "The hourly trend supports the {buy|sell}.",
        ],
        "why_d1": [
            "The daily trend is on the side of the trade.",
            "The daily and weekly backdrop is {rising|falling}, a trade with the trend.",
        ],
        "why_early": [
            "The entry is early, the move is not spent yet.",
            "Price has covered only a small part of its daily range.",
        ],
        "why_engine": [
            "Entry, stop and targets are set by the NICS engine from market structure.",
            "The stop sits beyond a structural level, targets follow risk steps.",
        ],
        "risk_event": [
            "An important calendar event is near, a sharp move is possible.",
            "An economic calendar event is ahead, volatility may rise.",
        ],
        "risk_d1": [
            "The trade goes against the daily trend, the move may be short.",
            "The daily backdrop is {falling|rising}, this is a counter trend idea.",
        ],
        "risk_level": [
            "A strong level is close, price may bounce from it.",
            "A daily level stands in the way of the targets.",
        ],
        "risk_late": [
            "The entry is late, most of the move is already done.",
            "The move is already stretched, a pullback before the targets is possible.",
        ],
        "risk_htf": [
            "Higher timeframes do not fully confirm the direction.",
            "The hourly trend is not on the side of the trade.",
        ],
        "risk_base": [
            "The market can turn, a stop is a must.",
            "Keep the risk per trade within your limits and do not move the stop.",
        ],
    },
    "es": {
        "setup_breakout": [
            "El precio rompió un nivel local y se mantuvo más allá, configuración de continuación al {alza|baja}.",
            "La ruptura del nivel está confirmada por cierres de velas, el movimiento al {alza|baja} continúa.",
            "El escáner ve una ruptura aceptada: el precio se asentó por {encima|debajo} del nivel.",
        ],
        "setup_pullback": [
            "Tras un retroceso el precio volvió a la tendencia, entrada en {compra|venta} en el retroceso.",
            "La corrección terminó cerca del soporte de la tendencia, configuración de continuación al {alza|baja}.",
            "Entrada en retroceso: el precio vuelve a moverse al {alza|baja} tras una pausa.",
        ],
        "setup_range": [
            "El precio está en el borde de un rango, configuración para volver al {alza|baja} hacia dentro.",
            "Operación desde el borde del canal: se espera un movimiento al {alza|baja} hacia su centro.",
        ],
        "setup_other": [
            "El escáner encontró una figura técnica del lado de la {compra|venta}.",
            "La configuración técnica de NICS apunta a un movimiento al {alza|baja}.",
        ],
        "why_htf": [
            "Los marcos temporales mayores apuntan en la misma dirección.",
            "La tendencia de quince minutos y de una hora coincide con la operación.",
            "La tendencia horaria apoya la {compra|venta}.",
        ],
        "why_d1": [
            "La tendencia diaria está del lado de la operación.",
            "El fondo diario y semanal es {alcista|bajista}, operación a favor de la tendencia.",
        ],
        "why_early": [
            "La entrada es temprana, el movimiento aún no se ha agotado.",
            "El precio solo ha recorrido una pequeña parte de su rango diario.",
        ],
        "why_engine": [
            "Entrada, stop y objetivos los fija el motor de NICS según la estructura del mercado.",
            "El stop está más allá de un nivel estructural, los objetivos siguen escalones de riesgo.",
        ],
        "risk_event": [
            "Se acerca un evento importante del calendario, es posible un movimiento brusco.",
            "Hay un evento del calendario económico por delante, la volatilidad puede subir.",
        ],
        "risk_d1": [
            "La operación va contra la tendencia diaria, el movimiento puede ser corto.",
            "El fondo diario es {bajista|alcista}, es una idea contra la tendencia.",
        ],
        "risk_level": [
            "Hay un nivel fuerte cerca, el precio puede rebotar en él.",
            "Un nivel diario se interpone en el camino a los objetivos.",
        ],
        "risk_late": [
            "La entrada es tardía, la mayor parte del movimiento ya se hizo.",
            "El movimiento ya está extendido, es posible un retroceso antes de los objetivos.",
        ],
        "risk_htf": [
            "Los marcos temporales mayores no confirman del todo la dirección.",
            "La tendencia horaria no está del lado de la operación.",
        ],
        "risk_base": [
            "El mercado puede girar, el stop es obligatorio.",
            "Mantén el riesgo por operación dentro de tus límites y no muevas el stop.",
        ],
    },
}

_DIR = re.compile(r"\{([^{}|]*)\|([^{}|]*)\}")
WHY_MARK, RISK_MARK = "+ ", "! "


def _render(variant: str, direction: str) -> str:
    return _DIR.sub(lambda m: m.group(1) if direction == "long" else m.group(2), variant)


def _validate(facts: dict[str, str]) -> None:
    for name, allowed in FIELDS.items():
        if facts.get(name) not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {facts.get(name)!r}")
    extra = set(facts) - set(FIELDS)
    if extra:
        raise ValueError(f"unknown fields {sorted(extra)}")


def facts_line(facts: dict[str, str]) -> str:
    _validate(facts)
    return "".join(f" {name}={facts[name]}" for name in FIELD_ORDER)


def prompt(lang: str, facts: dict[str, str]) -> str:
    if lang not in BANK:
        raise ValueError(f"no card phrases for language {lang!r}")
    return f"<|in|><|task:card|><|lang:{lang}|>{facts_line(facts)}<|out|>"


def why_keys(facts: dict[str, str]) -> list[str]:
    """True supporting statements, best first. The first one is always the setup itself."""
    keys = [f"setup_{facts['setup']}"]
    if facts["htf"] == "agree":
        keys.append("why_htf")
    if facts["d1"] == "with":
        keys.append("why_d1")
    if facts["stage"] == "early":
        keys.append("why_early")
    keys.append("why_engine")  # always true: the levels come from the engine
    return keys


def risk_keys(facts: dict[str, str]) -> list[str]:
    """True risks, most important first; the general risk line when there is none."""
    keys = []
    if facts["event"] == "yes":
        keys.append("risk_event")
    if facts["d1"] == "against":
        keys.append("risk_d1")
    if facts["level"] == "near":
        keys.append("risk_level")
    if facts["stage"] == "late":
        keys.append("risk_late")
    if facts["htf"] != "agree":
        keys.append("risk_htf")
    return keys or ["risk_base"]


def expected_risks(facts: dict[str, str]) -> int:
    return min(MAX_RISKS, len(risk_keys(facts)))


def compose(lang: str, facts: dict[str, str], rng: random.Random) -> str:
    """The template answer: the setup line plus the next true reason, then the top risks."""
    _validate(facts)
    bank, direction = BANK[lang], facts["dir"]
    whys = why_keys(facts)
    chosen_why = [whys[0], whys[1] if rng.random() < 0.75 else rng.choice(whys[1:])]
    chosen_risk = risk_keys(facts)[:expected_risks(facts)]
    lines = [WHY_MARK + _render(rng.choice(bank[k]), direction) for k in chosen_why]
    lines += [RISK_MARK + _render(rng.choice(bank[k]), direction) for k in chosen_risk]
    return "\n".join(lines)


def record(lang: str, facts: dict[str, str], rng: random.Random) -> str:
    return prompt(lang, facts) + compose(lang, facts, rng) + "<|end|>"


def all_facts() -> list[dict[str, str]]:
    return [dict(zip(FIELD_ORDER, values)) for values in itertools.product(*FIELDS.values())]


def stream(seed: int, languages: tuple[str, ...] = CARD_LANGUAGES) -> Iterator[str]:
    """Endless stream of records over all fact combinations and card languages."""
    rng = random.Random(seed)
    combos = all_facts()
    while True:
        yield record(rng.choice(languages), rng.choice(combos), rng)


def sentences(lang: str, key: str, direction: str) -> frozenset[str]:
    return frozenset(_render(v, direction) for v in BANK[lang][key])


def check(text: str, lang: str, facts: dict[str, str]) -> list[str]:
    """Why generated card lines must not be shown; an empty list means they may.

    Every line must be, word for word, one of our sentences for a statement that is true
    for these facts and this direction: exactly two reasons (the first about the setup),
    the expected number of risks, no statement twice. So a wrong direction, an invented
    reason, a missing risk, a number or another language are all refused."""
    _validate(facts)
    problems: list[str] = []
    direction = facts["dir"]
    lines = [line for line in text.strip().split("\n") if line.strip()]
    whys = [line[len(WHY_MARK):].strip() for line in lines if line.startswith(WHY_MARK)]
    risks = [line[len(RISK_MARK):].strip() for line in lines if line.startswith(RISK_MARK)]
    if len(whys) + len(risks) != len(lines):
        problems.append("a line without a + or ! mark")
    if lines and not lines[0].startswith(WHY_MARK):
        problems.append("the card must start with a reason")
    if len(whys) != WHY_LINES:
        problems.append(f"reasons: expected {WHY_LINES}, got {len(whys)}")
    if len(risks) != expected_risks(facts):
        problems.append(f"risks: expected {expected_risks(facts)}, got {len(risks)}")

    def keys_for(line: str, allowed: list[str]) -> str | None:
        for key in allowed:
            if line in sentences(lang, key, direction):
                return key
        return None

    used: list[str] = []
    allowed_why = why_keys(facts)
    for i, line in enumerate(whys):
        key = keys_for(line, allowed_why)
        if key is None:
            problems.append(f"reason not true or not ours: {line[:80]}")
        elif i == 0 and key != allowed_why[0]:
            problems.append("the first reason must describe the setup")
        else:
            used.append(key)
    top_risks = risk_keys(facts)[:expected_risks(facts)]
    for line in risks:
        key = keys_for(line, top_risks)
        if key is None:
            problems.append(f"risk not true, not among the top ones or not ours: {line[:80]}")
        else:
            used.append(key)
    if len(used) != len(set(used)):
        problems.append("the same statement twice")
    if re.search(r"\d", text):
        problems.append("a number was written by the model")
    return problems


def split(text: str) -> dict[str, list[str]]:
    """The checked answer as the card fields: {"why": [...], "riskFlags": [...]}."""
    lines = [line for line in text.strip().split("\n") if line.strip()]
    return {"why": [line[len(WHY_MARK):].strip() for line in lines if line.startswith(WHY_MARK)],
            "riskFlags": [line[len(RISK_MARK):].strip() for line in lines if line.startswith(RISK_MARK)]}


# --- mapping from the scanner's signal object ([01 CORE] selectedSignal) --------------

def facts_from_signal(signal: dict, calendar_events: int = 0) -> dict[str, str]:
    """Closed-vocabulary facts from the scanner's own fields. Unknown values fall back to
    the most cautious choice, so a missing field never adds a reason."""
    direction = "long" if str(signal.get("direction", "")).upper() == "LONG" else "short"
    setup_type = str(signal.get("setupType") or "").upper()
    if "BREAKOUT" in setup_type:
        setup = "breakout"
    elif "PULLBACK" in setup_type or "RETEST" in setup_type:
        setup = "pullback"
    elif "RANGE" in setup_type or "REVERSION" in setup_type:
        setup = "range"
    else:
        setup = "other"
    trend = str(signal.get("htfTrend") or "").upper()
    source = str(signal.get("htfTrendSource") or "").upper()
    with_trend = (trend == "UP") == (direction == "long") and trend in ("UP", "DOWN")
    if with_trend and "AGREE" in source:
        htf = "agree"
    elif trend in ("UP", "DOWN") and not with_trend:
        htf = "against"
    else:
        htf = "partial"
    d1w1 = signal.get("d1w1") or {}
    alignment = str(d1w1.get("alignment") or "").upper()
    d1 = {"WITH": "with", "ALIGNED": "with", "AGAINST": "against"}.get(alignment, "flat")
    if not signal.get("d1w1"):
        # [01 CORE] signals carry no d1w1 tag when the card is written: the daily trend of mtfShadow may
        # only claim a counter-trend risk ("with the trend" would also claim the weekly trend).
        daily = str((signal.get("mtfShadow") or {}).get("d1") or "").upper()
        d1 = "against" if daily in ("UP", "DOWN") and (daily == "UP") != (direction == "long") else "flat"
    level = "near" if d1w1.get("intoLevel") else "clear"
    stage = {"EARLY": "early", "LATE": "late"}.get(str(signal.get("entryStage") or "").upper(), "mid")
    event = "yes" if calendar_events > 0 else "no"
    return {"dir": direction, "setup": setup, "htf": htf, "d1": d1, "level": level, "stage": stage, "event": event}
