"""Текстовый каскад end-of-turn: классификатор по транскрипту без доступа к будущему.

Промпт разметки опирался на реплики ПОСЛЕ цели; каскаду в бою продолжение
неизвестно, поэтому сообщение для него собирается без блока «ПОСЛЕ» с явной
оговоркой. Метку каскада сравниваем с LLM-меткой манифеста — та построена по
будущему, поэтому это верхняя граница достижимого для текстового решения.
"""

DEFAULT_CONFIDENCE = 0.5

# Добавка к системному промпту разметки: продолжение скрыто, сигнал только в цели и контексте.
DEPLOY_SYSTEM_NOTE = (
    "\n# Ограничение\nПродолжение диалога после целевой реплики НЕ известно: размечай, "
    "закончил ли клиент мысль НА МОМЕНТ окончания целевой реплики, по смыслу и синтаксису "
    "самой реплики и предыдущего контекста."
)


def deploy_user_message(row: dict) -> str:
    """User-сообщение каскада по строке манифеста: контекст до + цель, без будущего."""
    lines = []
    if row.get("context"):
        lines.append("ДИАЛОГ ДО:")
        lines.extend(row["context"])
    lines.append(f"ЦЕЛЕВАЯ РЕПЛИКА (её размечаем): {row['target']}")
    pause = row.get("pause_before")
    if pause is not None:
        lines.append(f"пауза до целевой реплики: {pause} с")
    return "\n".join(lines)


def complete_score(label: str, confidence: float | None) -> float:
    """Вероятность complete для AUC: уверенность в own-классе, для прочих — 1 минус она."""
    if confidence is None:
        confidence = DEFAULT_CONFIDENCE
    return confidence if label == "complete" else 1.0 - confidence
