import pytest

from pixel import drafting


SETTINGS = {"max_candidates": 32, "pixel_weight": 0.5}


@pytest.mark.parametrize(("prefix", "expected"), [
    ("給湯装置の調整完了。\n他の装置の再検査です。\n給湯装置の", "調整完了。"),
    ("作業内容は清掃です。\n作業内容は点検です。\n今日は作業内容は", "点検です。"),
    ("同じ見出し東西南北春夏秋冬天文\n同じ見出し", "東西南北春夏秋冬"),
    ("会議の記録確定\n次の議題。\n会議の記録", "確定"),
])
def test_reuses_only_observed_continuation(prefix, expected, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A usable document match should skip model generation")

    monkeypatch.setattr(drafting, "generate_prose", unexpected)
    assert drafting.draft_suggestion(None, None, SETTINGS, prefix) == expected


def test_copy_ends_before_current_occurrence_and_skips_an_immediate_loop(monkeypatch):
    prefix = "繰返し語句保留繰返し語句"
    assert drafting._previous_continuation(prefix) == "保留"
    monkeypatch.setattr(drafting, "generate_prose", lambda *a, **k: prefix + "別案")
    assert drafting.draft_suggestion(None, None, SETTINGS, prefix) == "別案"


def test_history_off_uses_identical_model_settings_as_a_miss(monkeypatch):
    calls = []

    def generate(model, ngram, prefix, **kwargs):
        calls.append((model, ngram, prefix, kwargs))
        return prefix + "新案だと思います"

    monkeypatch.setattr(drafting, "generate_prose", generate)
    match = "同じ見出し古案。同じ見出し"
    too_old = "同じ見出し古案。" + "文" * 8192 + "同じ見出し"
    only_three = "見出し古案。見出し"
    no_observed_continuation = "東京電力東京電力"
    for prefix in (match, too_old, only_three, no_observed_continuation):
        assert drafting.draft_suggestion("model", "ngram", SETTINGS, prefix, use_history=prefix != match) == "新案だ"
        assert calls[-1] == ("model", "ngram", prefix[-8192:], {**SETTINGS, "max_chars": 3, "temperature": 0.0})


@pytest.mark.parametrize(("prefix", "generated", "expected"), [
    ("こんにちは", "猫。犬", "猫。"), ("こんにちは", "開始\n", "開始"),
    ("こんにちは", "改★案", ""), ("こんにちは", "「案」", ""),
    ("確認します", "ます。", ""), ("こんにちは", "あああ", ""),
    ("こんにちは", "確認", "確認"), ("こんにちは", "一", ""),
])
def test_short_complete_units_only(prefix, generated, expected, monkeypatch):
    monkeypatch.setattr(drafting, "generate_prose", lambda *a, **k: prefix + generated)
    assert drafting.draft_suggestion(None, None, SETTINGS, prefix) == expected


@pytest.mark.parametrize("prefix", ["", "日", "前日\n明", "文末。", "売上 ", "終了\n"])
def test_abstains_at_empty_or_finished_text(prefix):
    assert drafting.draft_suggestion(None, None, {}, prefix) == ""


def test_mismatched_model_response_is_not_inserted(monkeypatch):
    monkeypatch.setattr(drafting, "generate_prose", lambda *a, **k: "別の文")
    assert drafting.draft_suggestion(None, None, SETTINGS, "入力済み") == ""
