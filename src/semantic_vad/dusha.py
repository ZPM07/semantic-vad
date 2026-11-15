"""Логика подготовки DUSHa к обучению end-of-turn (по контрактам agent-kit).

Здесь только чистые функции: id записей, текст сегмента по word-таймстампам,
сборка сниппетов для LLM, разбор ответа разметчика, манифест и отчёт.
Оркестрация с вводом-выводом — в scripts/dusha_*.py.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

CLASSES = ("complete", "incomplete", "backchannel", "wait")

# Индексы классов для 3-классовой головы; wait сливается с incomplete (решение кита).
LABEL_INDEX = {"complete": 0, "incomplete": 1, "backchannel": 2, "wait": 1}

# Бинарная голова complete-vs-rest: complete против всех прочих меток.
BINARY_LABEL_INDEX = {"complete": 0, "incomplete": 1, "backchannel": 1, "wait": 1}

_TARGET_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*")


def label_to_index(label: str) -> int:
    """Метка манифеста → индекс класса головы (4 метки → 3 класса)."""
    try:
        return LABEL_INDEX[label]
    except KeyError:
        raise ValueError(f"неизвестная метка: {label}") from None


def binary_label_to_index(label: str) -> int:
    """Метка манифеста → индекс бинарной головы (complete против остального)."""
    try:
        return BINARY_LABEL_INDEX[label]
    except KeyError:
        raise ValueError(f"неизвестная метка: {label}") from None


# 4-классовая голова: wait отдельным классом (валидация цены его слияния).
FOUR_LABEL_INDEX = {"complete": 0, "incomplete": 1, "backchannel": 2, "wait": 3}


def four_label_to_index(label: str) -> int:
    """Метка манифеста → индекс 4-классовой головы (все метки своими классами)."""
    try:
        return FOUR_LABEL_INDEX[label]
    except KeyError:
        raise ValueError(f"неизвестная метка: {label}") from None


# Схемы головы: метка манифеста → индекс класса, и арность каждой схемы.
LABEL_SCHEMES = {
    "3class": label_to_index,
    "complete_vs_rest": binary_label_to_index,
    "4class": four_label_to_index,
}
LABEL_ARITY = {"3class": 3, "complete_vs_rest": 2, "4class": 4}

# Названия классов головы по схемам — для подписей confusion matrix.
LABEL_SCHEME_CLASSES = {
    "3class": ("complete", "incomplete", "backchannel"),
    "complete_vs_rest": ("complete", "not_complete"),
    "4class": CLASSES,
}


def target_plain_text(target: str) -> str:
    """Снимает префикс «[роль, X.X с] » со строки target сниппета/манифеста."""
    return _TARGET_PREFIX_RE.sub("", target).strip()


# Копия SYSTEM_PROMPT из agent-kit (scripts/labeling/label_eot.py) без правок.
SYSTEM_PROMPT = """# Роль
Ты — агент-разметчик для задачи end-of-turn (семантический VAD) в телефонных диалогах.
Тебе дают диалог (клиент и оператор), а размечаешь ты ЦЕЛЕВУЮ реплику КЛИЕНТА: можно ли клиенту прервать ответом в момент окончания этой реплики, или клиент ещё не закончил ход.

# Вход
- ДИАЛОГ ДО — ВЕСЬ предыдущий диалог (спикер, длительность, текст); может быть длинным.
- ЦЕЛЕВАЯ РЕПЛИКА — размечаемая реплика клиента (помечена «ЦЕЛЕВАЯ») + пауза до неё (отрицательная = началась в перебивании).
- ПОСЛЕ — ВЕСЬ последующий диалог + тишина после цели (отрицательная = перебивание). Это главный сигнал: чем клиент и оператор ответили дальше.

# Классы
- complete — мысль клиента закончена, оператору можно отвечать.
- incomplete — клиент продолжит ту же мысль после паузы (незаконченный номер, обрыв фразы, поиск слов, «я хотел ещё…»).
- backchannel — короткое поддакивание или реакция («угу», «ага», «понятно», обрывок без содержания), это НЕ новый ход.
- wait — вся суть реплики — явная просьба подождать («секундочку», «щас посмотрю»).

# Правила
1. Главный сигнал — что произошло ПОСЛЕ реплики. Связное продолжение ТОЙ ЖЕ мысли клиентом вскоре после паузы → incomplete. Содержательный ответ оператора на законченную реплику → complete.
2. «Та же роль продолжила» — недостаточный сигнал: если реплика синтаксически закончена, а дальше клиент начинает НОВУЮ мысль — это complete. Продолжение должно быть семантически связано с целью.
3. Оборванная реплика (висит без завершения: «…вы выполняли», «а, ну это») остаётся incomplete, даже если оператор перебил — ответ перебившего не подтверждает завершённость хода.
4. Незавершённая диктовка НОМЕРА или ДАТЫ по частям («490…», «872») — incomplete, пока диктовка не окончена. НО: если после паузы оператор перешёл к следующему шагу (просит другие данные, подтверждает, сам продолжает диктовку) — часть принята, это complete. Это правило НЕ про обычные ответы: односложный ответ на вопрос («Апельсин», «да», «десять») — это complete по правилу 8, даже если оператор потом уточняет.
5. Маркеры завершения («всё назвал», «вот такой номер», законченная оценка «ну, это совсем мало, да») — complete.
6. Поддакивание — backchannel, даже если после него пауза. Слова-паразиты в начале мысли («ну», «так», «э») — не backchannel, если клиент продолжил ту же мысль.
7. «Секунду/минуточку/сейчас» в начале или внутри фразы, за которой следует законченная мысль, — это complete, не wait. wait — только когда после просьбы подождать ничего существенного не добавлено.
8. Короткий содержательный ответ на вопрос оператора («да», «десять», «спасибо») — complete, не backchannel.
9. Обрывок фразы без содержания (фрагмент слова, «добры» от «добрый день»), который оператор проигнорировал и переспросил свой вопрос, — backchannel.
10. Законченный переспрос-вопрос («Под мой номер телефона?», «Вот как это?») — complete: вопрос задан, оператор отвечает.

# Примеры
1. ЦЕЛЬ: «Секунду, я запишу.» После: тишина, затем клиент: «Угу, готово.» → wait (вся реплика — просьба подождать).
2. ЦЕЛЬ: «А сейчас с оператором увидела. Секунду.» После: оператор отвечает инструкцией. → complete («секунду» — не вся суть, мысль закончена).
3. ЦЕЛЬ: «Если вы такую рекомендацию вам давали, вы выполняли» После: оператор влез: «Нет, не-не давай…» → incomplete (фраза оборвана на полуслове, перебивание не делает её законченной).
4. ЦЕЛЬ: «Хорошо.» После: конец звонка. Контекст: оператор попрощался. → backchannel (реакция на прощание, не новый ход).
5. ЦЕЛЬ: «872» (диктовка номера по частям, до: «490») После: оператор: «Подскажите фамилию и дату рождения.» → complete (диктовка принята, оператор перешёл к следующему шагу).
6. ЦЕЛЬ: «Минуточку, я зарегистрирую, и вам придёт SMS.» После: оператор начинает новую тему. → complete (законченная фраза, «минуточку» — не просьба подождать).

# Формат вывода
Верни СТРОГО один JSON-объект без пояснений:
{"class": "complete|incomplete|backchannel|wait", "confidence": 0.0-1.0, "reason": "кратко по-русски"}"""


def recording_id(split: str, shard_idx: int, row_idx: int) -> str:
    """Детерминированный id записи DUSHa: сплит, шард parquet, номер строки."""
    return f"{split}-s{shard_idx:02d}-r{row_idx:06d}"


def segment_text(words: list[dict], start: float, end: float) -> tuple[str, int]:
    """Слова, чья середина попадает в границы сегмента (правило из кита)."""
    mid = [(w["start"] + w["end"]) / 2 for w in words]
    inside = [w for w, m in zip(words, mid) if start <= m <= end]
    return " ".join(w["word"] for w in inside), len(inside)


def build_dialogs(rows: list[dict]) -> dict[str, list[dict]]:
    """call_id -> сегменты записи в хронологическом порядке."""
    dialogs: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        dialogs[r["call_id"]].append(r)
    for d in dialogs.values():
        d.sort(key=lambda r: r["start"])
    return dialogs


def fmt(r: dict) -> str:
    return f"[{r['role']}, {r['duration']:.1f} с] {r['text']}"


def make_snippet(dialog: list[dict], i: int) -> dict:
    """Сниппет для LLM-разметки: контекст до, цель, всё после (формат кита)."""
    target = dialog[i]
    prev = dialog[:i]
    nxt = dialog[i + 1 :]
    pause_before = round(target["start"] - dialog[i - 1]["end"], 2) if i > 0 else None
    return {
        "id": target["seg_id"],
        "call_id": target["call_id"],
        "set": target["set"],
        "role": target["role"],
        "wav": target["wav"],
        "context": [fmt(p) for p in prev],
        "pause_before": pause_before,
        "target": fmt(target),
        "target_n_words": target["n_words"],
        "after": [fmt(n) for n in nxt],
        "gap_after": round(nxt[0]["start"] - target["end"], 2) if nxt else None,
        "next_role": nxt[0]["role"] if nxt else None,
    }


def build_user_message(snippet: dict) -> str:
    """Сборка user-сообщения разметки (копия логики кита label_eot.py)."""
    lines = []
    if snippet.get("context"):
        lines.append("ДИАЛОГ ДО:")
        lines.extend(snippet["context"])
    pb = snippet.get("pause_before")
    lines.append(f"ЦЕЛЕВАЯ РЕПЛИКА (её размечаем): {snippet['target']}")
    if pb is not None:
        lines.append(f"пауза до целевой реплики: {pb} с")
    after = snippet.get("after") or []
    if after:
        lines.append("ПОСЛЕ целевой реплики:")
        lines.extend(after)
        gap = snippet.get("gap_after")
        if gap is not None:
            note = (
                "ПЕРЕБИВАНИЕ — следующая реплика началась до конца целевой"
                if gap < 0
                else f"тишина после целевой реплики: {gap} с"
            )
            lines.append(note)
    else:
        lines.append("ПОСЛЕ целевой реплики: звонок в этой дорожке закончился")
    return "\n".join(lines)


_LABEL_OBJ_RE = re.compile(r"\{[^{}]*\}")


def parse_label_response(raw: str) -> tuple[str, float | None, str | None]:
    """Достаёт метку из ответа LLM: JSON ищется как плоский объект с ключом class.

    Устойчиво к обрамлению ```code fences``` и рассуждению модели ДО/ПОСЛЕ JSON
    (у thinking-моделей в тексте могут встречаться вложенные фигурные скобки).
    ValueError — если валидного объекта с известным классом нет.
    """
    candidates = [raw.strip()]
    candidates += [
        b.strip() for b in re.findall(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    ]
    candidates += [m.group(0) for m in _LABEL_OBJ_RE.finditer(raw)]
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except (ValueError, TypeError):
            continue
        if not isinstance(parsed, dict) or "class" not in parsed:
            continue
        cls = parsed.get("class")
        if cls not in CLASSES:
            raise ValueError(f"неизвестный класс: {cls}")
        conf = parsed.get("confidence")
        return cls, float(conf) if conf is not None else None, parsed.get("reason")
    raise ValueError(f"JSON не найден в ответе: {raw[:120]}")


def split_from_set(set_name: str) -> str:
    """train HF → train; test HF → val (сплиты DUSHa непересекающиеся по дикторам)."""
    return "train" if set_name == "train" else "val"


def manifest_row(snippet: dict, label: dict, segment: dict | None) -> dict:
    """Строка манифеста end-of-turn (поля кита) из сниппета, метки и сегмента."""
    return {
        "seg_id": snippet["id"],
        "call_id": snippet["call_id"],
        "set": snippet["set"],
        "role": snippet["role"],
        "wav": snippet["wav"],
        "start": segment["start"] if segment else None,
        "end": segment["end"] if segment else None,
        "duration": segment["duration"] if segment else None,
        "context": snippet["context"],
        "pause_before": snippet["pause_before"],
        "target": snippet["target"],
        "after": snippet["after"],
        "gap_after": snippet["gap_after"],
        "next_role": snippet["next_role"],
        "label": label["class"],
        "confidence": label.get("confidence"),
        "reason": label.get("reason"),
        "split": split_from_set(snippet["set"]),
    }


def build_report(rows: list[dict]) -> dict:
    """Сводка манифеста (формат report.json из кита, recordings вместо звонков)."""
    classes: dict[str, int] = defaultdict(int)
    per_split: dict[str, dict[str, int]] = {
        "train": dict.fromkeys(CLASSES, 0),
        "val": dict.fromkeys(CLASSES, 0),
    }
    conf = [r["confidence"] or 0 for r in rows]
    for r in rows:
        classes[r["label"]] += 1
        per_split[r["split"]][r["label"]] += 1
    total = len(rows)
    return {
        "total": total,
        "classes": dict(classes),
        "wait_share": classes["wait"] / total if total else 0.0,
        "confidence_mean": sum(conf) / total if total else 0.0,
        "confidence_lt_070": sum(1 for c in conf if c < 0.7),
        "recordings": len({r["call_id"] for r in rows}),
        "recordings_train": len({r["call_id"] for r in rows if r["split"] == "train"}),
        "per_split": per_split,
    }
