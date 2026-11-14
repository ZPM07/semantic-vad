"""Тесты доменной подготовки (DataHive/InfoBayAI): границы чанков, сдвиг слов, сплит, правила."""

from semantic_vad import domain


class TestChunkBounds:
    def test_short_file_single_chunk(self):
        assert domain.chunk_bounds(40.0) == [(0.0, 40.0)]

    def test_cuts_at_loudness_minimum(self):
        # тишина 55-65 с: единственная граница должна попасть в неё
        loudness = [(t, 0.0 if 55 <= t < 65 else 0.5) for t in range(0, 121)]
        bounds = domain.chunk_bounds(120.0, loudness, max_s=60.0, min_s=15.0)
        assert len(bounds) == 2
        assert bounds[0][1] == bounds[1][0]
        assert 55 <= bounds[0][1] <= 65
        assert bounds[-1][1] == 120.0
        assert all(b - a <= 60.0 + 1e-9 for a, b in bounds)

    def test_chunks_cover_without_gaps(self):
        loudness = [(t, 0.5) for t in range(0, 201)]
        bounds = domain.chunk_bounds(200.0, loudness, max_s=60.0, min_s=15.0)
        assert bounds[0][0] == 0.0 and bounds[-1][1] == 200.0
        for (_, a), (b, _) in zip(bounds, bounds[1:]):
            assert a == b
        assert all(b - a <= 60.0 + 1e-9 for a, b in bounds)

    def test_cut_never_exceeds_max(self):
        # провал громкости ПОСЛЕ целевой точки: рез не имеет права выйти за max_s
        loudness = [(t_, 0.0 if 66 <= t_ < 70 else 0.5) for t_ in range(0, 131)]
        bounds = domain.chunk_bounds(130.0, loudness, max_s=60.0, min_s=15.0)
        assert all(b - a <= 60.0 + 1e-9 for a, b in bounds)

    def test_trailing_tiny_tail_merged(self):
        loudness = [(t, 0.5) for t in range(0, 181)]
        bounds = domain.chunk_bounds(172.0, loudness, max_s=60.0, min_s=15.0)
        assert bounds[-1][1] == 172.0
        assert all(b - a >= 15.0 for a, b in bounds)


class TestShiftWords:
    def test_offsets_applied(self):
        words = [{"word": "да", "start": 1.0, "end": 1.4}]
        out = domain.shift_words(words, 60.0)
        assert out == [{"word": "да", "start": 61.0, "end": 61.4}]

    def test_skips_entries_without_times(self):
        out = domain.shift_words(
            [{"word": "х"}, {"word": "а", "start": 0.0, "end": 0.2}], 5.0
        )
        assert out == [{"word": "а", "start": 5.0, "end": 5.2}]


def seg(start, end, role="spk0"):
    return {
        "start": start,
        "end": end,
        "duration": round(end - start, 3),
        "role": role,
        "text": "слово",
        "n_words": 2,
    }


def call(*segments):
    return {
        "call_id": "c1",
        "source": "datahive",
        "duration": 100.0,
        "sample_rate": 8000,
        "segments": list(segments),
    }


class TestSplitForCall:
    def test_backchannel_short_insert(self):
        # короткая вставка spk1 во время реплики spk0: тот же говорящий продолжается
        c = call(seg(0, 2.0), seg(2.1, 2.5, role="spk1"), seg(2.65, 7.0))
        assert domain.split_for_call(c)[1]["split"] == "backchannel"

    def test_backchannel_rejects_long_pause(self):
        c = call(seg(0, 2.0), seg(4.0, 4.4, role="spk1"), seg(5.2, 8.0))
        assert domain.split_for_call(c)[1]["split"] != "backchannel"

    def test_wait_short_other_role(self):
        c = call(seg(0, 2.0), seg(4.0, 4.3, role="spk1"), seg(7.5, 9.0))
        assert domain.split_for_call(c)[1]["split"] == "wait"

    def test_same_role_gap_is_not_wait(self):
        c = call(seg(0, 2.0), seg(4.0, 4.3, role="spk0"), seg(7.0, 9.0))
        assert domain.split_for_call(c)[1]["split"] == "incomplete"

    def test_incomplete_by_overlap_then_resume(self):
        # spk0 (0-2) перебит spk1 (1.5-4.5); spk0 возвращается через 0.1 с — «не закончил»
        c = call(seg(0, 2.0), seg(1.5, 4.5, role="spk1"), seg(4.6, 8.0))
        s = domain.split_for_call(c)[0]
        assert (
            s["ended_by"] == "overlap" and s["resumes"] and s["split"] == "incomplete"
        )

    def test_incomplete_by_short_gap_resume(self):
        # пауза меньше wait_min_other_s, но тот же спикер вернулся = продолжение
        c = call(seg(0, 2.0), seg(2.4, 4.0), seg(4.3, 7.0))
        assert domain.split_for_call(c)[1]["split"] == "incomplete"

    def test_complete_by_handover(self):
        c = call(seg(0, 2.0), seg(4.0, 7.0, role="spk1"), seg(9.0, 11.0))
        assert domain.split_for_call(c)[1]["split"] == "complete"

    def test_last_segment_uses_trailing_silence(self):
        c = call(seg(0, 2.0), seg(4.0, 7.0, role="spk1"))
        c["duration"] = 12.0
        s = domain.split_for_call(c)[1]
        assert s["split"] == "complete" and s["ended_by"] == "trailing_silence"
