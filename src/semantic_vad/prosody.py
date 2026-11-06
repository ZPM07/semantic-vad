"""Просодические признаки уровня высказывания для классификатора конца реплики.

Признаки считаются только внутри самого сниппета (без внешних статистик) —
иначе невозможна/causal-некорректна работа в потоке и утечка в нормализации.
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
HOP_S = 0.01
FEATURE_NAMES = (
    "voiced_ratio",        # доля озвончённых кадров
    "f0_mean_log",         # средний log F0 по озвончённым
    "f0_std_log",
    "f0_slope",            # наклон log F0 (Гц-октав/с), OLS по озвончённым
    "f0_terminal_drop",    # mean log F0 за последние 250 мс минус общий
    "f0_range_log",        # p95-p5 log F0
    "rms_mean_log",        # средняя log-энергия
    "rms_tail_diff",       # log-энергия последних 500 мс минус средняя
    "trailing_silence_log",  # log1p длительности конечной тишины, с
    "pause_count_per_s",   # паузы ≥150 мс на секунду озвученного
    "longest_pause_log",   # log1p длиннейшей паузы, с
    "activity_ratio",      # доля активной речи
    "burst_rate",          # число активных сегментов в секунду
    "duration_s",          # длительность сниппета
)
FEATURE_DIM = len(FEATURE_NAMES)

_EPS = 1e-8
_ACTIVE_FLOOR = 1e-4
_ACTIVE_REL = 0.05
_PAUSE_FRAMES = 15  # 150 мс


def _frame_rms(wav: np.ndarray) -> np.ndarray:
    hop = int(SAMPLE_RATE * HOP_S)
    n_frames = max(len(wav) // hop, 1)
    padded = np.zeros(n_frames * hop, dtype=np.float64)
    padded[:min(len(wav), n_frames * hop)] = wav[:n_frames * hop]
    return np.sqrt((padded.reshape(n_frames, hop) ** 2).mean(axis=1))


def _run_stats(mask: np.ndarray) -> tuple[int, float]:
    """Число серий True и длина длиннейшей серии (в кадрах)."""
    if not mask.any():
        return 0, 0.0
    changed = np.diff(mask.astype(np.int8))
    starts = np.flatnonzero(changed == 1) + 1
    ends = np.flatnonzero(changed == -1) + 1
    if mask[0]:
        starts = np.r_[0, starts]
    if mask[-1]:
        ends = np.r_[ends, len(mask)]
    lengths = ends - starts
    return int(len(lengths)), float(lengths.max())


def compute_features(wav: np.ndarray) -> np.ndarray:
    """Волна 16 кГц float32 → вектор FEATURE_DIM, всегда конечный."""
    import parselmouth

    duration = len(wav) / SAMPLE_RATE
    rms = _frame_rms(wav)
    n_frames = len(rms)
    active = rms > max(_ACTIVE_FLOOR, _ACTIVE_REL * rms.max())

    sound = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=SAMPLE_RATE)
    pitch = sound.to_pitch(time_step=HOP_S, pitch_floor=60.0, pitch_ceiling=500.0)
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    voiced_full = np.zeros(n_frames, dtype=bool)
    voiced_full[:min(len(f0), n_frames)] = f0[:min(len(f0), n_frames)] > 0
    voiced_ratio = float(voiced_full.mean())

    log_f0 = np.log(f0[f0 > 0]) if (f0 > 0).any() else np.array([np.log(60.0)])
    times = np.arange(len(f0)) * HOP_S
    voiced_times = times[:min(len(f0), n_frames)][f0[:min(len(f0), n_frames)] > 0]
    if len(log_f0) >= 5 and len(voiced_times) and voiced_times[-1] - voiced_times[0] > 0.2:
        slope = float(np.polyfit(voiced_times, np.log(f0[f0 > 0]), 1)[0])
    else:
        slope = 0.0
    tail_voiced = log_f0[voiced_times >= duration - 0.25] if len(voiced_times) else np.array([])
    terminal_drop = float(tail_voiced.mean() - log_f0.mean()) if len(tail_voiced) else 0.0

    inactive = ~active
    trailing_frames = 0
    while trailing_frames < n_frames and inactive[n_frames - 1 - trailing_frames]:
        trailing_frames += 1
    inactive_run = inactive.astype(np.int8)
    changed = np.diff(inactive_run)
    starts = np.flatnonzero(changed == 1) + 1
    ends = np.flatnonzero(changed == -1) + 1
    if inactive[0]:
        starts = np.r_[0, starts]
    if inactive[-1]:
        ends = np.r_[ends, n_frames]
    pause_lengths = np.array([e - s for s, e in zip(starts, ends)
                              if e - s >= _PAUSE_FRAMES], dtype=float)
    active_time = max(active.mean() * duration, _EPS)

    burst_count, _ = _run_stats(active)
    rms_log = np.log(rms + _EPS)
    tail_frames = rms_log[-max(int(0.5 / HOP_S), 1):]

    feats = [
        voiced_ratio,
        float(log_f0.mean()),
        float(log_f0.std()),
        slope,
        terminal_drop,
        float(np.percentile(log_f0, 95) - np.percentile(log_f0, 5)),
        float(rms_log.mean()),
        float(tail_frames.mean() - rms_log.mean()),
        float(np.log1p(trailing_frames * HOP_S)),
        len(pause_lengths) / active_time,
        float(np.log1p(pause_lengths.max() * HOP_S)) if len(pause_lengths) else 0.0,
        float(active.mean()),
        burst_count / max(duration, _EPS),
        duration,
    ]
    return np.nan_to_num(np.asarray(feats, dtype=np.float64), nan=0.0,
                         posinf=30.0, neginf=-30.0).clip(-30.0, 30.0)


class ProsodyNormalizer:
    """z-норма по статистикам обучающей выборки (иначе утечка/не-causal)."""

    def fit(self, feats: np.ndarray) -> "ProsodyNormalizer":
        self.mean = feats.mean(axis=0)
        self.std = feats.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        return self

    def transform(self, feats: np.ndarray) -> np.ndarray:
        return (feats - self.mean) / self.std

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, state: dict) -> "ProsodyNormalizer":
        norm = cls()
        norm.mean = np.asarray(state["mean"])
        norm.std = np.asarray(state["std"])
        return norm
