"""Фальсификация TTS-артефакта: деградирует ли модель с просодией сильнее,
если на тесте рандомизировать конечную тишину.

Гипотеза: просодические тайминг-признаки (trailing_silence, паузы) могут читать
артефакт склейки TTS, а не реальную интонацию конца реплики.

Запуск: uv run python scripts/eval_prosody_falsify.py
Выход: data/eval_results/falsify_trailing_silence.json
"""

import json

import numpy as np
import torch

from semantic_vad import data, metrics, prosody
from semantic_vad.gigaam_classifier import (
    EotClassifier, load_backbone, setup_lora,
)
from semantic_vad.paths import (
    EVAL_RESULTS_DIR, SMART_TURN_TEST_RUS_DIR, WEIGHTS_DIR,
)
from torch import nn
from torch.utils.data import DataLoader

MODELS = {
    "no_prosody": WEIGHTS_DIR / "gigaam_eot_lora_best",
    "prosody": WEIGHTS_DIR / "gigaam_eot_lora_best_prosody_s42",
}
SR = 16000


def collate(items):
    wavs, feats, labels = zip(*items)
    lengths = torch.tensor([w.numel() for w in wavs])
    batch = nn.utils.rnn.pad_sequence(wavs, batch_first=True)
    feat_batch = torch.stack(feats) if feats[0].numel() else None
    return batch, lengths, feat_batch, torch.tensor(labels)


def autocast_context(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda")


def build_classifier(weights_dir, device):
    state = torch.load(weights_dir / "model.pt", weights_only=False)
    backbone = load_backbone(device=str(device))
    clf = EotClassifier(backbone, freeze_backbone=True,
                        extra_dim=state.get("extra_dim", 0))
    setup_lora(clf, r=state.get("lora_r", 16), alpha=state.get("lora_alpha", 32),
               dropout=0.0)
    clf.head.load_state_dict(state["head_state"])
    clf.norm.load_state_dict(state["norm_state"])
    clf.load_state_dict(state["lora_state"], strict=False)
    return clf.to(device).eval()


def perturb_tail(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Сдвигаем границу речи/тишины: обрезаем до 400 мс хвоста и/или добавляем
    до 1.2 с тишины — конечная тишина перестаёт быть артефактом склейки."""
    cut = rng.uniform(0.0, 0.4) * SR
    tail = rng.uniform(0.0, 1.2) * SR
    wav = wav[:max(int(len(wav) - cut), SR)]
    return np.concatenate([wav, np.zeros(int(tail), dtype=np.float32)])


@torch.no_grad()
def probs_for(clf, wavs, feats, device, batch_size=32) -> np.ndarray:
    class _Ds(torch.utils.data.Dataset):
        def __len__(self):
            return len(wavs)

        def __getitem__(self, i):
            f = (torch.from_numpy(feats[i]) if feats is not None
                 else torch.zeros(0))
            return torch.from_numpy(wavs[i]), f, 0.0

    loader = DataLoader(_Ds(), batch_size=batch_size, collate_fn=collate,
                        num_workers=4)
    out = []
    for wav, lengths, feat_batch, _ in loader:
        wav, lengths = wav.to(device), lengths.to(device)
        extra = None if feat_batch is None else feat_batch.to(device)
        with autocast_context(device):
            out.append(clf(wav, lengths, extra).sigmoid().reshape(-1).float().cpu())
    return torch.cat(out).numpy()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = data.load_rus_split(SMART_TURN_TEST_RUS_DIR)
    y = np.array([r.label for r in rows])
    mid = np.array([r.midfiller for r in rows])
    end = np.array([r.endfiller for r in rows])
    wavs_orig = [data.decode_wav(r.audio) for r in rows]

    rng = np.random.default_rng(7)
    wavs_pert = [perturb_tail(w, rng) for w in wavs_orig]

    feats = {"orig": prosody_array_for(rows, wavs_orig),
             "pert": prosody_array_for(rows, wavs_pert)}

    result = {}
    for name, weights_dir in MODELS.items():
        clf = build_classifier(weights_dir, device)
        scores = {}
        for variant, wavs in (("orig", wavs_orig), ("pert", wavs_pert)):
            use_feats = feats[variant] if name == "prosody" else None
            probs = probs_for(clf, wavs, use_feats, device)
            m = metrics.binary_metrics(probs, y)
            s = metrics.strata_metrics(probs, y, mid, end)
            scores[variant] = {"global": m, "strata": s,
                               "probs": {r.id: float(p) for r, p in zip(rows, probs)}}
        degradation = {k: scores["pert"]["global"][k] - scores["orig"]["global"][k]
                       for k in ("accuracy", "f1_complete", "roc_auc")}
        result[name] = {"scores": scores, "degradation_pert_minus_orig": degradation}
        print(name, "деградация (pert-orig):",
              {k: round(v, 4) for k, v in degradation.items()})
        del clf
        torch.cuda.empty_cache()

    # Δ просодия−контроль на пертурбированном тесте (парный бутстреп)
    a = np.array([result["prosody"]["scores"]["pert"]["probs"][r.id] for r in rows])
    b = np.array([result["no_prosody"]["scores"]["pert"]["probs"][r.id] for r in rows])
    result["prosody_vs_control_on_pert"] = metrics.paired_bootstrap(a, b, y,
                                                                    n_boot=2000, seed=42)
    out = EVAL_RESULTS_DIR / "falsify_trailing_silence.json"
    out.write_text(json.dumps(result, ensure_ascii=False))
    for key, d in result["prosody_vs_control_on_pert"].items():
        print(f"pert {key}: {d['point']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
    print("сохранено:", out)


def prosody_array_for(rows, wavs) -> np.ndarray:
    cache = np.load(EVAL_RESULTS_DIR / "prosody_feats.npz")
    normalizer = prosody.ProsodyNormalizer.from_dict(
        {"mean": cache["mean"], "std": cache["std"]})
    raw = np.stack([prosody.compute_features(w) for w in wavs])
    return normalizer.transform(raw).astype(np.float32)


if __name__ == "__main__":
    main()
