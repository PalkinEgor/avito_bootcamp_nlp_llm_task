"""Генерация кандидатов: все ценоподобные спаны в сообщении (~98% таргетов
среди кандидатов); границы спана выбирает модель, ответ - текст спана."""

from __future__ import annotations

import re
from dataclasses import dataclass

# --- шаблоны чисел ---
# Группы тысяч: "1 000 000", "4.000.000", "70. 000", "500:000"; "450, 500" и
# "2. 250" остаются двумя числами (запятая/точка + пробел = пунктуация).
_GRPO = r"(?:(?:[.:](?![ \u00a0])|,(?![ \u00a0])|[ ]|\u00a0)\d{3}|[ ]?\.[ ]?0\d{2})"
DIG = (
    rf"\d+(?:{_GRPO})+(?:[.,]\d{{1,2}})?(?!\d)"
    rf"|\d+\.\d{{4,6}}(?!\d)"
    rf"|\d+[.,]\d{{1,2}}(?!\d)"
    rf"|\d+"
)

# --- суффиксные слова (могут входить в спан) ---

_SCALE_WORDS = (
    r"тысяч[аиуеёйя]*|тыс(?:яч[аиуеёй]*)?|тис(?:яч[аиу]*)?|тисич|тч|тысч|тыч|тсч|тсщ|тыщ|тр|рт|тым|ты|"
    r"м[ие]л+[иь]*он(?:а|у|е|ов|ами)?|млн|мл|мил|"
    r"лям(?:а|ы|у|ов|ами)?|лямон|лур"
)
_CURRENCY_WORDS = (
    r"руб(?:ль|ля|лей|ей|лям|ли|ле)?|рэ|р|rub|доллар(?:а|ов)?|usd|евро|"
    r"тенге|сом(?:а|ов)?|дирхам(?:ов)?|манат(?:ов)?|"
    r"штук[уаи]?|штука|штуку|штуки|"
    r"десятк(?:а|у|и|ов)?"
)
_SHORT_WORDS = r"т|кк|к|м|л"  # однобуквенные сокращения
_SYMBOL_WORDS = r"₽|\$|€"      # могут склеиваться со следующим словом ("350₽цена")

SUFWORD = (
    rf"(?:(?:{_SCALE_WORDS}|{_CURRENCY_WORDS}|{_SHORT_WORDS})(?![а-яёa-z])"
    rf"|{_SYMBOL_WORDS})"
)

# --- хвостовые слова после цены (могут входить в спан) ---
# "60 максимум", "2 нал", "20.000/мес", "1000 рублей за квадрат"

_EXT_PHRASE = (
    r"за[ ]?(?:\d[ ]?)?кв\.?[ ]?м|за[ ]?(?:квадрат|куб|метр|штуку)"
    r"|за[ ]?\d{1,3}"
    r"|в[ ]?(?:месяц|сутки)"
    r"|с[ ]?ндс"
)
_EXT_CORE = (
    r"максимум|макс|нал(?:ичк[аи]|ичными|ь)?|коммуналк[аи]|счетчик(?:и|ов|ам)?|"
    r"квадрат|куб|метр|"
    r"мес(?:яц[ауе]?|\.|)|"
    r"ежемесячн(?:ый|ая|ое|ых)|"
    r"камн(?:ей|я|ь|ень)?|час|"
    r"ку"
)
EXT_TOKEN = (
    rf"(?:{_EXT_PHRASE})"
    rf"|(?:[+/ \u00a0.-]{{0,2}}(?:{_EXT_CORE})(?![а-яё]))"
)

# --- числа словами и сленг ---

_UNITS = (
    r"девятьсот|восемьсот|семьсот|шестьсот|пятьсот|четыреста|триста|двести|сто|"
    r"девятисот|восьмисот|семисот|шестисот|пятисот|четырёхсот|трёхсот|двухсот"
)
_TENS = (
    r"девяносто|восемьдесят|семьдесят|шестьдесят|пятьдесят|сорок|тридцать|"
    r"двадцать|девятнадцать|восемнадцать|семнадцать|шестнадцать|пятнадцать|"
    r"четырнадцать|тринадцать|двенадцать|одиннадцать|десять"
)
_ONES = r"девять|восемь|семь|шесть|пять|четыре|три|две|два|одна|один"
NUMWORD = rf"(?:{_UNITS}|{_TENS}|{_ONES})"

_SLANG = (
    r"полтора|полтысяч[аиу]|полмиллион[ау]|полтинник(?:а)?|"
    r"сотк[ауи]|сотен|сотню|десятк[ауи]|десятку|"
    r"штук[уаи]|штуку|единичк[уаи]|"
    r"пар[ауы]|двестиписят"
)

WORDNUM_CORE = rf"(?:{_SLANG}|{NUMWORD})"

# числительные с масштабами и валютой: "пятьдесят тысяч рублей", "пару т"
WORDPAT = re.compile(
    rf"(?<![\wа-яёА-ЯЁ-]){WORDNUM_CORE}"
    rf"(?:[ \u00a0]?{NUMWORD}){{0,3}}"
    rf"(?:[ \u00a0]?(?:{_SCALE_WORDS}|{_SHORT_WORDS})(?![а-яёa-z])"
    rf"(?:[ \u00a0]?{NUMWORD}){{0,3}}){{0,2}}"
    rf"(?:[ \u00a0]?(?:{_CURRENCY_WORDS}|{_SYMBOL_WORDS})){{0,2}}"
    rf"(?![а-яё])",
    re.IGNORECASE,
)

# масштаб перед числом: "мил 5", "тысячи две"
SCALE_FIRST = re.compile(
    rf"(?<![\wа-яёА-ЯЁ-])(?P<scale>{_SCALE_WORDS})(?![а-яёa-z])"
    rf"(?:[ .\u00a0]{{1,2}})"
    rf"(?:(?P<num>{DIG})(?![\d])|(?P<wnum>{NUMWORD})(?![а-яё]))",
    re.IGNORECASE,
)

# --- число + цепочка суффиксов; голое число продолжает цепочку ("1 миллион 600 тысяч") ---

_CHAIN_EL = (
    rf"(?:"
    rf"[ .,\u00a0/]{{0,2}}(?:{SUFWORD})\.?"                # suffix token
    rf"|[ .\u00a0]{{0,2}}(?:{DIG})(?![\d])"               # bare number...
    rf"(?=[ .\u00a0]{{0,2}}(?:{SUFWORD})|$)"               # ...if suffix or EoT follows
    rf")"
)
NUMPAT = re.compile(
    rf"(?<!\d)(?P<num>{DIG})(?![\d]){_CHAIN_EL}*",
    re.IGNORECASE,
)

# диапазон "60-80 к": цена — верхняя граница
RANGEPAT = re.compile(
    rf"(?<![\d.,])(?P<lo>{DIG})(?:[ \u00a0]?[-–—][ \u00a0]?)(?P<hi>{DIG})(?![\d])",
    re.IGNORECASE,
)

# токены внутри цепочки (для вариантов спана)
_INNER_TOK = re.compile(
    rf"({DIG})|({SUFWORD})|(\.)", re.IGNORECASE
)

# --- модель данных ---


@dataclass
class Candidate:
    msg_idx: int          # индекс сообщения в диалоге
    side: bool            # False = покупатель, True = продавец
    start: int            # смещение в тексте сообщения
    end: int
    text: str             # точный текст спана
    value: float          # разобранное значение (приблизительно)
    kind: str             # num / word / range / scale_first

    @property
    def key(self) -> tuple:
        return (self.msg_idx, self.start, self.end)


# --- разбор значения ---

_NUM2VAL = {
    "ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8,
    "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
    "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200,
    "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600,
    "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
    "двухсот": 200, "трёхсот": 300, "четырёхсот": 400, "пятисот": 500,
    "шестисот": 600, "семисот": 700, "восьмисот": 800, "девятисот": 900,
}
_SLANG2VAL = {
    "сотка": 100, "сотку": 100, "сотки": 100, "сотен": 100, "сотню": 100,
    "десятка": 10, "десятку": 10, "десятки": 10,
    "полтинник": 50, "полтинника": 50,
    "штука": 1, "штуку": 1, "штуки": 1,
    "единичка": 1, "единичку": 1,
    "полтора": 1.5, "полтысячи": 500, "полмиллиона": 500000,
    "пара": 2, "пару": 2, "пары": 2, "двестиписят": 250,
}

_THOUS_RE = re.compile(
    rf"^(?:тысяч|тыс|тисяч|тч|тыч|тсщ|тыщ|т|кк|к|тр)", re.IGNORECASE
)
_MILL_RE = re.compile(
    rf"^(?:м[ие]л+[иь]*он|млн|мл|мил|лям|лямон|лур|м)$",
    re.IGNORECASE,
)


def parse_number(txt: str) -> float | None:
    """Разбор числа с RU/EN разделителями тысяч."""
    s = txt.replace("\u00a0", " ").strip().rstrip(".")
    # разделители перед 3 цифрами: "1 000", "4.000.000", "500:000"
    s = re.sub(r"(?<=\d)[ .,:]{1,2}(?=\d{3}(\D|$))", "", s)
    s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        # запасной вариант: убрать все точки между цифрами ("1.20000")
        s2 = re.sub(r"(?<=\d)\.(?=\d)", "", s)
        try:
            return float(s2)
        except ValueError:
            return None


def word_mult(word: str) -> float:
    """Множитель одного суффиксного слова."""
    w = word.lower().lstrip(".")
    if _MILL_RE.match(w):
        return 1_000_000.0
    if re.fullmatch(r"десятк(?:а|у|и|ов)?", w):
        return 10.0
    if _THOUS_RE.match(w):
        return 1000.0
    return 1.0


def parse_word_value(txt: str) -> float | None:
    """Разбор числительного: 'миллион пятьдесят', 'пятьсот тысяч'."""
    toks = re.findall(r"[а-яё]+", txt.lower())
    total, compound = 0.0, 0.0
    pending_scale = 1.0
    for t in toks:
        if t in _NUM2VAL:
            compound += _NUM2VAL[t]
        elif t in _SLANG2VAL:
            compound += _SLANG2VAL[t]
        else:
            mult = word_mult(t)
            total += (compound or 1) * mult
            pending_scale = mult
            compound = 0.0
    return total + compound


def scale_first_value(scale_txt: str, num: float) -> float:
    """'мил 5' -> 5 млн (умножаем), 'Миллион 700' -> 1.7 млн (складываем)."""
    smult = word_mult(scale_txt)
    return num * smult if num <= 10 else smult + num


def parse_value(text: str, kind: str) -> float:
    """Разбор спана в приблизительное числовое значение."""
    if kind == "scale_first":
        m = re.search(DIG, text)
        scale = re.match(rf"({_SCALE_WORDS})", text, re.IGNORECASE)
        if m and scale:
            return scale_first_value(scale.group(1), parse_number(m.group(0)) or 0)
        return parse_word_value(text) or 0

    if kind == "word":
        return parse_word_value(text) or 0

    if kind == "range":
        nums = re.findall(DIG, text)
        vals = [parse_number(n) for n in nums]
        vals = [v for v in vals if v is not None]
        hi = vals[-1] if vals else 0
        return hi * suffix_mult(text)

    # буква "о" как ноль ("5о", "5 О")
    text = re.sub(r"(?<=\d)[ ]?[оО](?![а-яёА-ЯЁ])", "0", text)

    # цепочка: пары (число × произведение суффиксов) суммируются
    total = 0.0
    last_scale = 1.0
    toks = list(_INNER_TOK.finditer(text))
    i = 0
    while i < len(toks):
        m = toks[i]
        if m.group(1):  # число
            num = parse_number(m.group(1)) or 0
            # собираем суффиксы до следующего числа
            mult = 1.0
            j = i + 1
            while j < len(toks) and toks[j].group(2):  # суффикс
                mult *= word_mult(toks[j].group(2))
                j += 1
            if mult == 1.0 and j > i + 1:
                mult = 1.0
            if mult == 1.0 and last_scale > 1.0:
                # голое число после масштаба: "1 миллион 600" -> 1.6 млн
                mult = 1000.0 if last_scale >= 1_000_000 else 1.0
            total += num * mult
            if mult > 1.0:
                last_scale = mult
            i = j
        else:
            if m.group(2):
                last_scale = max(last_scale, word_mult(m.group(2)))
            i += 1
    # сленговый суффикс "ку" ("20-ку") = x1000
    if re.search(r"ку(?![а-яё])", text.lower()) and not re.search(
        r"[а-яё]ку", text.lower()
    ):
        total *= 1000
    return total


def suffix_mult(text: str) -> float:
    """Множитель всех суффиксов спана (для диапазонов)."""
    mult = 1.0
    for m in re.finditer(rf"({SUFWORD})", text, re.IGNORECASE):
        mult *= word_mult(m.group(1))
    return mult


# --- варианты границ спана ---


def _cum_variants(
    text: str, start: int, seg_ends: list[int], add_fn, kind: str
) -> None:
    """Кумулятивные варианты спана до каждой границы + вариант без точки."""
    for e in seg_ends:
        add_fn(start, e, kind)
        if e - 1 > start and text[e - 1] == ".":
            add_fn(start, e - 1, kind)


def extract_candidates(text: str, msg_idx: int = 0, side: bool = False) -> list[Candidate]:
    """Все ценоподобные кандидаты сообщения с вариантами границ."""
    # эмодзи хранятся как "\uXXXX": hex-цифры дают фейковые числа; маскируем
    # бланками той же длины, чтобы не съехали смещения
    text = re.sub(r"\\u[0-9A-Fa-f]{4}", "      ", text)
    cands: list[Candidate] = []
    seen: set[tuple[int, int]] = set()

    def add(start: int, end: int, kind: str):
        if end <= start or (start, end) in seen:
            return
        span = text[start:end]
        if not span.strip():
            return
        seen.add((start, end))
        cands.append(
            Candidate(
                msg_idx=msg_idx,
                side=side,
                start=start,
                end=end,
                text=span,
                value=float(parse_value(span, kind)),
                kind=kind,
            )
        )

    # --- 1. числа с цепочками суффиксов ---
    for m in NUMPAT.finditer(text):
        # токенизация: числа / суффиксы / точки (сливаются вперёд)
        toks: list[tuple[str, int, int]] = []
        for tm in _INNER_TOK.finditer(m.group(0)):
            if tm.group(1):
                toks.append(("num", m.start() + tm.start(), m.start() + tm.end()))
            elif tm.group(2):
                toks.append(("w", m.start() + tm.start(), m.start() + tm.end()))
            elif tm.group(3) and toks:
                toks[-1] = (toks[-1][0], toks[-1][1], m.start() + tm.end())
        # каждое число цепочки даёт свои кумулятивные варианты
        # ("800 900 т р" -> "800", "800 900", "800 900 т р", "900", "900 т", ...)
        num_idx = [i for i, t in enumerate(toks) if t[0] == "num"]
        for idx in num_idx:
            s, e_own = toks[idx][1], toks[idx][2]
            add(s, e_own, "num")
            ends = []
            for k2, _s2, e2 in toks[idx + 1:]:
                ends.append(e2)
                if text[e2 - 1] == ".":
                    ends.append(e2 - 1)
            for e in ends:
                add(s, e, "num")
        # хвостовые слова после цепочки (от головного числа)
        n_start, n_end = m.start("num"), m.end("num")
        base = toks[-1][2] if toks else n_end
        ext_ends = []
        pos = base
        for _ in range(2):
            em = re.match(rf"[ ]?{EXT_TOKEN}", text[pos:], re.IGNORECASE)
            if not em:
                break
            ext_ends.append(pos + em.end())
            pos += em.end()
        _cum_variants(text, n_start, ext_ends, add, "num")

    # --- 2. диапазоны ---
    for m in RANGEPAT.finditer(text):
        add(m.start(), m.end(), "range")
        add(m.start("lo"), m.end("lo"), "num")
        add(m.start("hi"), m.end("hi"), "num")
        # диапазон + суффикс ("60-80 к")
        sm = re.match(rf"[ \u00a0]?({SUFWORD})", text[m.end():], re.IGNORECASE)
        if sm and m.end() + sm.end() - m.start() > m.end() - m.start():
            add(m.start(), m.end() + sm.end(), "range")

    # --- 3. числа словами ---
    for m in WORDPAT.finditer(text):
        add(m.start(), m.end(), "word")
        # вариант без хвостового масштаба/валюты: "тысячу рублей" -> "тысячу"
        head = re.match(
            rf"{WORDNUM_CORE}(?:[ \u00a0]?{NUMWORD}){{0,3}}",
            m.group(0),
            re.IGNORECASE,
        )
        if head and head.end() < len(m.group(0)):
            add(m.start(), m.start() + head.end(), "word")

    # --- 4. отдельные слова масштаба: "миллион", "тысячу рублей" ---
    for m in re.finditer(
        rf"(?<![\wа-яёА-ЯЁ-])(?:{_SCALE_WORDS})(?![а-яёa-z])", text, re.IGNORECASE
    ):
        # пропускаем, если перед ним число (уже часть цепочки: "1 миллион")
        pre = text[: m.start()].rstrip()
        if pre and pre[-1].isdigit():
            continue
        add(m.start(), m.end(), "word")
        # суффиксы после слова масштаба: "тысячу рублей"
        pos, ext_seg_ends = m.end(), []
        for _ in range(2):
            sm = re.match(
                rf"[ .\u00a0]?({SUFWORD})", text[pos:], re.IGNORECASE
            )
            if not sm:
                break
            pos += sm.end()
            ext_seg_ends.append(pos)
        _cum_variants(text, m.start(), ext_seg_ends, add, "word")

    # --- 5. масштаб перед числом: "мил 5", "тысячи две" ---
    for m in SCALE_FIRST.finditer(text):
        add(m.start(), m.end(), "scale_first")

    # --- 6. цифра + "о" как ноль ("5о", "5 О") ---
    for m in re.finditer(r"(?<!\d)(\d+)[ ]?([оО])(?![а-яёА-ЯЁ])", text):
        add(m.start(), m.end(), "num")

    cands.sort(key=lambda c: (c.start, c.end))
    return cands


def extract_dialogue(
    messages: list[dict], side_filter: bool | None = None
) -> list[Candidate]:
    """Кандидаты всех сообщений; side_filter=False -> покупатель, True -> продавец."""
    out: list[Candidate] = []
    for i, msg in enumerate(messages):
        side = bool(msg.get("side", False))
        if side_filter is not None and side != side_filter:
            continue
        out.extend(extract_candidates(msg.get("text", ""), msg_idx=i, side=side))
    return out
