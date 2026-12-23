"""Логика подготовки доменных звонков (DataHive, InfoBayAI) к end-of-turn.

Двухканальная запись: каждый канал — отдельный спикер, сегменты каналов
перемешиваются в хронологическом порядке звонка, и очередь хода даёт
структурные сигналы, которых нет в DUSHa: перебивание, короткие вставки
(backchannel), короткие реплики-ожидания перед длинным ответом собеседника.
Здесь чистые функции: границы чанков ASR, сдвиг слов, разметка границ хода
правилами. Оркестрация с вводом-выводом — в scripts/domain_*.py.
"""

from __future__ import annotations


BACKCHANNEL_MAX_S = 1.5
WAIT_MAX_S = 1.5
WAIT_MIN_OTHER_S = 3.0
RESUME_MAX_GAP_S = 1.0


def chunk_bounds(
    duration: float,
    loudness: list[tuple[float, float]] | None = None,
    max_s: float = 60.0,
    min_s: float = 15.0,
) -> list[tuple[float, float]]:
    """Границы чанков ASR [начало, конец): каждый не длиннее max_s, резы по минимуму громкости.

    loudness — пары (время, среднее |сигнала| в окне) с равномерным шагом; без неё
    резы ставятся ровно каждые max_s. Хвост короче min_s приклеивается к предыдущему.
    """
    if duration <= max_s:
        return [(0.0, duration)]
    cuts: list[float] = []
    while duration - (cuts[-1] if cuts else 0.0) > max_s:
        target = (cuts[-1] if cuts else 0.0) + max_s
        quiet = _quietest_point(loudness, target, max_s) if loudness else target
        last = cuts[-1] if cuts else 0.0
        cuts.append(min(quiet, last + max_s))
    edges = [0.0, *sorted(cuts), duration]
    bounds = list(zip(edges, edges[1:]))
    if bounds[-1][1] - bounds[-1][0] < min_s and len(bounds) > 1:
        merged_len = bounds[-1][1] - bounds[-2][0]
        if merged_len <= max_s:
            bounds[-2] = (bounds[-2][0], bounds[-1][1])
            bounds.pop()
    return bounds


def _quietest_point(
    loudness: list[tuple[float, float]], around: float, max_s: float
) -> float:
    """Время самого тихого кадра в окне around ± max_s/6 — туда безопаснее резать чанк."""
    win = max_s / 6
    window = [(v, abs(t - around), t) for t, v in loudness if abs(t - around) <= win]
    if not window:
        return round(around, 3)
    return round(min(window)[2], 3)


def shift_words(words: list[dict], offset: float) -> list[dict]:
    """Сдвиг word-таймстампов чанка на время его начала в записи; записи без времён отбрасываются."""
    out = []
    for w in words:
        if not isinstance(w, dict) or "start" not in w or "end" not in w:
            continue
        fixed = dict(w)
        fixed["start"] = round(w["start"] + offset, 3)
        fixed["end"] = round(w["end"] + offset, 3)
        out.append(fixed)
    return out


def split_for_call(call: dict) -> list[dict]:
    """Сегменты звонка (уже хронологические, поля как в ките) с признаками границ хода.

    Добавляет каждому: prev_dur, gap_prev_s, ended_by (trailing_silence | overlap |
    floor_handover), next_start, next_role, resumes (тот же спикер вернулся сразу),
    split (backchannel | wait | incomplete | complete | other по структурным правилам).
    """
    segs = sorted(call["segments"], key=lambda s: s["start"])
    n = len(segs)
    for i, s in enumerate(segs):
        s["gap_prev_s"] = round(s["start"] - segs[i - 1]["end"], 3) if i else None
        s["prev_dur"] = round(segs[i - 1]["duration"], 3) if i else None
        nxt = segs[i + 1] if i + 1 < n else None
        if nxt is None:
            s["ended_by"] = "trailing_silence"
            s["next_start"] = None
            s["next_role"] = None
            s["resumes"] = False
        else:
            s["next_start"] = round(nxt["start"], 3)
            s["next_role"] = nxt["role"]
            s["resumes"] = nxt["role"] == s["role"]
            s["ended_by"] = "overlap" if nxt["start"] < s["end"] else "floor_handover"
            if s["ended_by"] == "overlap":
                nxt2 = segs[i + 2] if i + 2 < n else None
                s["resumes"] = bool(
                    nxt2 is not None
                    and nxt2["role"] == s["role"]
                    and nxt2["start"] - nxt["end"] <= RESUME_MAX_GAP_S
                )
        s["split"] = _structural_split(s)
    return segs


def _structural_split(s: dict) -> str:
    """Правило-кандидат для одного сегмента; семантику текста судит LLM-разметчик."""
    if (
        s["prev_dur"] is not None
        and s["duration"] <= BACKCHANNEL_MAX_S
        and s["prev_dur"] > s["duration"]
        and s["gap_prev_s"] <= 0.4
    ):
        return "backchannel"
    if s["duration"] <= WAIT_MAX_S and s["next_role"] and s["next_role"] != s["role"]:
        if (
            s["next_start"] is not None
            and s["next_start"] - s["end"] >= WAIT_MIN_OTHER_S
        ):
            return "wait"
    if s["ended_by"] == "overlap" and s["resumes"]:
        return "incomplete"
    if s["resumes"] and s["next_start"] is not None:
        if s["next_start"] - s["end"] < WAIT_MIN_OTHER_S:
            return "incomplete"
    if s["ended_by"] in ("floor_handover", "trailing_silence"):
        return "complete"
    return "other"


def behavior_label(row: dict) -> int | None:
    """Метка по поведению: 1 — следующим заговорил собеседник, 0 — тот же человек.

    None — последняя реплика звонка или перебивание (gap_after < 0).
    """
    if row["next_role"] is None or row["gap_after"] is None or row["gap_after"] < 0:
        return None
    return int(row["next_role"] != row["role"])
