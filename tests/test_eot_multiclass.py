"""Тесты голов (3 класса + CTC-ветка и бинарная complete-vs-rest) на DUSHa-манифесте."""

import pytest
import torch

pytest.importorskip("torch")

from semantic_vad.dusha import (  # noqa: E402
    CLASSES,
    LABEL_ARITY,
    LABEL_SCHEMES,
    LABEL_SCHEME_CLASSES,
    binary_label_to_index,
    four_label_to_index,
    label_to_index,
)
from semantic_vad.gigaam_classifier import (  # noqa: E402
    EotClassifier,
    ctc_aux_loss,
    ctc_frames_loss,
    ctc_vocab,
    encode_frames,
    n_trainable,
    text_to_ids,
)
from semantic_vad.metrics import multiclass_metrics  # noqa: E402

from conftest import NEED_CTC_WEIGHTS, ctc_weights_ready  # noqa: E402

VOCAB = [" ", "а", "б", "в", "ь", "э", "ю", "я"]


class TestMulticlassHead:
    def test_forward_shape(self, backbone):
        clf = EotClassifier(backbone, freeze_backbone=True, n_classes=3).eval()
        logits = clf(torch.randn(1, 24000), torch.tensor([24000]))
        assert logits.shape == (1, 3)
        assert torch.isfinite(logits).all()

    def test_binary_head_unchanged(self, backbone):
        clf = EotClassifier(backbone, freeze_backbone=True).eval()
        logits = clf(torch.randn(1, 24000), torch.tensor([24000]))
        assert logits.shape == (1, 1)
        assert n_trainable(clf) == 4609

    def test_mlp_head_param_layout(self, backbone):
        clf = EotClassifier(backbone, freeze_backbone=True, n_classes=3)
        shapes = [tuple(p.shape) for p in clf.mlp.parameters()]
        # LayerNorm(1536) → Linear(1536,256) → Linear(256,3)
        assert (1536,) in shapes
        assert (256, 1536) in shapes
        assert (3, 256) in shapes

    def test_batch_padding_invariance_multiclass(self, backbone):
        clf = EotClassifier(backbone, freeze_backbone=True, n_classes=3).eval()
        torch.manual_seed(0)
        wav_a, wav_b = torch.randn(16000 * 2) * 0.05, torch.randn(16000 * 3) * 0.05
        with torch.no_grad():
            solo_a = clf(wav_a.unsqueeze(0), torch.tensor([wav_a.shape[-1]]))
            solo_b = clf(wav_b.unsqueeze(0), torch.tensor([wav_b.shape[-1]]))
            n = max(wav_a.shape[-1], wav_b.shape[-1])
            pad = lambda w: torch.cat([w, torch.zeros(n - w.shape[-1])])  # noqa: E731
            both = clf(
                torch.stack([pad(wav_a), pad(wav_b)]),
                torch.tensor([wav_a.shape[-1], wav_b.shape[-1]]),
            )
        assert (both[0] - solo_a).abs().max() < 1e-4
        assert (both[1] - solo_b).abs().max() < 1e-4


class TestCtcBranch:
    def test_encode_frames_length(self, backbone):
        clf = EotClassifier(backbone, freeze_backbone=True, n_classes=3).eval()
        with torch.no_grad():
            frames_1s, len_1s = encode_frames(
                clf, torch.randn(1, 16000), torch.tensor([16000])
            )
            frames_2s, len_2s = encode_frames(
                clf, torch.randn(1, 32000), torch.tensor([32000])
            )
        assert frames_1s.shape[0] == 1 and frames_2s.shape[-1] == 768
        assert len_2s > len_1s
        assert int(len_1s) <= frames_1s.shape[1]

    def test_text_to_ids(self):
        # регистр приводится к нижнему, пробел сохраняется, отсутствующие символы отбрасываются
        ids = text_to_ids("Б Ь-", VOCAB)
        assert ids == [VOCAB.index("б"), VOCAB.index(" "), VOCAB.index("ь")]

    @pytest.mark.skipif(not ctc_weights_ready(), reason=NEED_CTC_WEIGHTS)
    def test_vocab_from_checkpoint(self):
        vocab, blank = ctc_vocab()
        assert len(vocab) == 33 and blank == 33
        assert "а" in vocab and " " in vocab

    def test_ctc_loss_finite_and_grad(self, backbone):
        # градиент проверяем на незамороженном backbone (в тренировке путь идёт через LoRA);
        # требует явной разморозки: модульный fixture уже мог быть заморожен другим тестом
        clf = EotClassifier(backbone, freeze_backbone=False, n_classes=3)
        clf.backbone.requires_grad_(True)
        vocab, _ = ctc_vocab()
        wav = torch.randn(2, 16000 * 2) * 0.05
        lens = torch.tensor([32000, 24000])
        text_ids = [text_to_ids("бяка бяка", vocab), text_to_ids("в я", vocab)]
        from torch.nn.utils.rnn import pad_sequence

        targets = pad_sequence([torch.tensor(t) for t in text_ids], batch_first=True)
        target_lens = torch.tensor([len(t) for t in text_ids])
        loss = ctc_aux_loss(clf, wav, lens, targets, target_lens)
        assert loss.dim() == 0 and torch.isfinite(loss)
        loss.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in clf.backbone.head.parameters()
        )

    def test_empty_targets_excluded(self, backbone):
        clf = EotClassifier(backbone, freeze_backbone=True, n_classes=3)
        vocab, _ = ctc_vocab()
        wav = torch.randn(2, 16000 * 2) * 0.05
        lens = torch.tensor([32000, 32000])
        targets = torch.tensor([[0], [0]])
        target_lens = torch.tensor([1, 0])
        loss = ctc_aux_loss(clf, wav, lens, targets, target_lens)
        assert torch.isfinite(loss)


class TestFramesApi:
    def test_head_from_frames_matches_forward(self, backbone):
        clf = EotClassifier(backbone, freeze_backbone=True, n_classes=3).eval()
        wav, lens = torch.randn(1, 24000) * 0.05, torch.tensor([24000])
        with torch.no_grad():
            enc, enc_len = encode_frames(clf, wav, lens)
            by_frames = clf.head_from_frames(enc, enc_len)
            full = clf(wav, lens)
        assert (by_frames - full).abs().max() < 1e-6

    def test_ctc_frames_loss_matches_aux(self, backbone):
        clf = EotClassifier(backbone, freeze_backbone=True, n_classes=3).eval()
        vocab, _ = ctc_vocab()
        wav, lens = torch.randn(1, 32000) * 0.05, torch.tensor([32000])
        ids = text_to_ids("бяка", vocab)
        targets, tlen = torch.tensor([ids]), torch.tensor([len(ids)])
        with torch.no_grad():
            enc, enc_len = encode_frames(clf, wav, lens)
            a = ctc_frames_loss(clf, enc, enc_len, targets, tlen)
            b = ctc_aux_loss(clf, wav, lens, targets, tlen)
        assert torch.allclose(a, b)


class TestLabelMapping:
    def test_four_to_three(self):
        assert label_to_index("complete") == 0
        assert label_to_index("incomplete") == 1
        assert label_to_index("backchannel") == 2
        assert label_to_index("wait") == 1  # wait сливается с incomplete при загрузке

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            label_to_index("partial")


class TestBinaryLabelMapping:
    def test_four_to_two(self):
        assert binary_label_to_index("complete") == 0
        assert binary_label_to_index("incomplete") == 1
        assert binary_label_to_index("backchannel") == 1
        assert binary_label_to_index("wait") == 1

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            binary_label_to_index("partial")


class TestFourClassLabelMapping:
    def test_wait_is_its_own_class(self):
        assert four_label_to_index("complete") == 0
        assert four_label_to_index("incomplete") == 1
        assert four_label_to_index("backchannel") == 2
        assert four_label_to_index("wait") == 3

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            four_label_to_index("partial")


class TestLabelSchemes:
    def test_every_scheme_fits_its_arity(self):
        for scheme, label_of in LABEL_SCHEMES.items():
            arity = LABEL_ARITY[scheme]
            indices = {label_of(label) for label in CLASSES}
            assert indices == set(range(arity)), (scheme, indices)
            assert len(LABEL_SCHEME_CLASSES[scheme]) == arity

    def test_3class_merges_wait_with_incomplete(self):
        assert LABEL_SCHEMES["3class"]("wait") == LABEL_SCHEMES["3class"]("incomplete")

    def test_target_plain_text_strips_prefix(self):
        from semantic_vad.dusha import target_plain_text

        assert (
            target_plain_text("[client, 2.0 с] могу уточнить номер")
            == "могу уточнить номер"
        )
        assert target_plain_text("без префикса") == "без префикса"


class TestMulticlassMetrics:
    def test_macro_f1_and_confusion(self):
        probs = [
            [0.9, 0.05, 0.05],  # complete ✓
            [0.1, 0.8, 0.1],  # incomplete ✓
            [0.6, 0.3, 0.1],  # предсказан complete, фактически incomplete ✗
            [0.1, 0.1, 0.8],  # backchannel ✓
        ]
        y = [0, 1, 1, 2]
        m = multiclass_metrics(probs, y, n_classes=3)
        assert m["accuracy"] == pytest.approx(0.75)
        # complete: P=1/2 R=1 F1=2/3; incomplete: P=1 R=1/2 F1=2/3; backchannel: 1.0
        assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1.0) / 3)
        assert m["confusion"] == [[1, 0, 0], [1, 1, 0], [0, 0, 1]]
