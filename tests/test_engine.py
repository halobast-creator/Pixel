from io import BytesIO
import json

import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM
from pixel.engine import PixelEngine, run_worker
from pixel.prose import CharNGram


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("worker")
    config = PixelConfig(hidden_size=12, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=24, max_position_embeddings=5)
    PixelForCausalLM(config).save_pretrained(root / "pixel")
    CharNGram.train(["日本語の文章です。", "日本語で作る。"]).save(root / "ngram.json.gz")
    (root / "settings.json").write_text('{"pixel_weight":0.5,"max_candidates":8}', encoding="utf-8")
    return root


def test_worker_resumes_after_bad_line_and_keeps_response_order(bundle):
    engine = PixelEngine(bundle)
    source = BytesIO(b'{not JSON}\n' + b"\n".join(json.dumps(req).encode() for req in [
        {"id": "a", "prompt": "日本", "max_chars": 4},
        {"id": 2, "mode": "pixels", "pixel_values": [[[256, 0, 0]]]},
        {"id": 3, "mode": "pixels", "pixel_values": [[[1, 2, 3]], [[4, 5, 6]]], "max_new_pixels": 2},
        {"mode": "prose", "bad_field": True},
        {"mode": "text", "prompt": "AB日", "max_new_pixels": 1},
        {"mode": "text_batch", "prompts": ["AB日", "ABC", "AB日"], "max_new_pixels": 1},
    ]))
    sink = BytesIO()
    run_worker(engine, source, sink)
    rows = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert [r["ok"] for r in rows] == [False, True, False, True, False, True, True]
    assert [r["id"] for r in rows] == [None, "a", 2, 3, None, None, None]
    assert rows[1]["suffix"] == engine.complete("日本", max_chars=4)
    assert torch.tensor(rows[3]["pixels"]).shape == (2, 2, 3)
    assert rows[-1]["suffixes"][0] == rows[-1]["suffixes"][2] == rows[-2]["suffix"]


def test_stream_emits_real_unicode_characters_and_stops_on_callback_error(bundle):
    engine = PixelEngine(bundle)
    emitted = []
    suffix = engine.complete("日本", max_chars=9, on_char=emitted.append)
    assert len(emitted) == 9 and all(len(char) == 1 for char in emitted)
    assert "".join(emitted) == suffix == engine.complete("日本", max_chars=9)

    def cancel(char):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        engine.complete("日本", on_char=cancel)
    assert engine.complete("日本", max_chars=9) == suffix


def test_custom_raw_checkpoint_matches_reference_for_batched_long_inputs(bundle):
    engine = PixelEngine(bundle / "pixel")
    pixels = torch.arange(2 * 9 * 3).reshape(2, 9, 3)
    actual = engine.generate_pixels(pixels, max_new_pixels=3)
    expected = engine.model.generate_pixels(pixels, 3, greedy=True, backend="reference")[:, -3:]
    torch.testing.assert_close(actual, expected.to(torch.uint8))
    assert engine.generate_pixels(pixels, max_new_pixels=0).shape == (2, 0, 3)
    with pytest.raises(ValueError, match="bundle"):
        engine.complete("日本")
    for malformed in ([1, 2, 3], [[[1.1, 2.0, 3.0]]], [[[-1, 0, 0]]]):
        with pytest.raises(ValueError):
            engine.generate_pixels(malformed)


def test_cuda_graphs_option_on_cpu_keeps_eager_prose_and_raw_text(bundle):
    default = PixelEngine(bundle)
    enabled = PixelEngine(bundle, cuda_graphs=True)
    assert enabled.complete("日本語", max_chars=4) == default.complete("日本語", max_chars=4)
    assert enabled.generate_text("日本語", max_new_pixels=2) == default.generate_text("日本語", max_new_pixels=2)
    assert enabled._graph_decoder is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_cuda_graph_worker_is_lazy_and_respects_hooks_stream_and_weights(bundle):
    engine = PixelEngine(bundle, device="cuda", cuda_graphs=True)
    reference = PixelEngine(bundle, device="cuda", backend="reference")
    assert engine.complete("日", max_chars=1) == reference.complete("日", max_chars=1)
    assert engine._graph_decoder._graph is None
    for prompt in ("日本語の文章です。", "あした世界はA", "六月の日本語é"):
        for temperature in (0, 0.7):
            settings = dict(max_chars=5, temperature=temperature, seed=42)
            assert engine.complete(prompt, **settings) == reference.complete(prompt, **settings)
    decoder = engine._graph_decoder
    assert decoder._graph is not None
    seen = []
    hook = engine.model.register_forward_hook(lambda *args: seen.append(1))
    try:
        assert engine.complete(prompt, max_chars=2) == reference.complete(prompt, max_chars=2)
        assert seen
    finally:
        hook.remove()
    with torch.cuda.stream(torch.cuda.Stream()):
        assert type(engine._decoder_for_request(engine.model)) is not type(decoder)
    with torch.no_grad():
        engine.model.channel_heads[0].bias.fill_(0)
        reference.model.load_state_dict(engine.model.state_dict())
    assert engine.complete(prompt, max_chars=2) == reference.complete(prompt, max_chars=2)
    assert engine._graph_decoder is not decoder


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_cuda_graph_states_survive_next_prefill_and_branch(bundle):
    from pixel.inference_cache import PixelDecoder

    engine = PixelEngine(bundle, device="cuda", cuda_graphs=True)
    graph = engine._decoder_for_request(engine.model)
    eager = PixelDecoder(engine.model)
    pixels = torch.arange(18, device="cuda", dtype=torch.uint8).reshape(1, 6, 3)
    parents = [graph.prefill(pixels + i) for i in (0, 1)]
    for i, parent in enumerate(parents):
        expected = eager.prefill(pixels + i)
        for width in (1, 3):
            tails = pixels[:, -width:].reshape(width, 1, 3)
            child = graph.advance(parent, tails)
            torch.testing.assert_close(child.logits, eager.advance(expected, tails).logits)
        torch.testing.assert_close(parent.logits, expected.logits)
        torch.testing.assert_close(parent.pixels, expected.pixels)
        for (k, v), (ek, ev) in zip(parent.layers, expected.layers):
            torch.testing.assert_close(k, ek)
            torch.testing.assert_close(v, ev)
