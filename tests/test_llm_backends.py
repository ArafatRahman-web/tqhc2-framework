"""Runs the real Hugging Face code paths on tiny random-weight models built on the spot: no download,
no GPU. Skipped when requirements-llm.txt is not installed."""
import numpy as np
import pytest

from tqhc2 import detectors, serialiser

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
SMALL = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)


@pytest.fixture
def tiny(tmp_path, binary):
    """Save a tiny RoBERTa and a tiny Qwen2; Qwen2 in bfloat16, as the released checkpoints are."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    def save(model, specials, path, **names):
        t = Tokenizer(models.BPE())
        t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
        t.train_from_iterator(serialiser.texts(binary) + [serialiser.INSTRUCTION], trainers.BpeTrainer(
            vocab_size=500, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        transformers.PreTrainedTokenizerFast(tokenizer_object=t, **names).save_pretrained(path)
        model.save_pretrained(path)

    torch.manual_seed(0)
    save(transformers.RobertaForMaskedLM(transformers.RobertaConfig(vocab_size=500, max_position_embeddings=514, **SMALL)),
         ["<s>", "<pad>", "</s>", "<unk>"], tmp_path / "enc", bos_token="<s>", pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    save(transformers.Qwen2ForCausalLM(transformers.Qwen2Config(vocab_size=500, num_key_value_heads=2, **SMALL)).to(torch.bfloat16),
         ["<|endoftext|>"], tmp_path / "qwen", eos_token="<|endoftext|>")
    return {"llm_encoder": str(tmp_path / "enc"), "llm_lora": str(tmp_path / "qwen"), "llm_prompted": str(tmp_path / "qwen")}


@pytest.mark.parametrize("spec", [dict(type="llm_encoder", epochs=1, n_per_class=40),
                                  dict(type="llm_lora", epochs=1, n_per_class=40),
                                  dict(type="llm_prompted", shots=0), dict(type="llm_prompted", shots=2)])
def test_real_backends_fit_score_and_repeat(tiny, binary, spec):
    tr, te = binary[binary.testbed == "B"], binary[binary.testbed == "D"].head(50)
    p = [detectors.build(dict(spec, model=tiny[spec["type"]]), seed=0).fit(tr, None, tr.y.to_numpy())
         .predict_proba(te, None) for _ in range(2)]
    assert p[0].shape == (50,) and np.isfinite(p[0]).all() and ((p[0] >= 0) & (p[0] <= 1)).all()
    assert np.allclose(p[0], p[1])


def test_shared_prefix_cache_gives_the_same_scores(tiny, binary):
    """The cached scorer must match reading each prompt alone, in full."""
    det = detectors.build(dict(type="llm_prompted", model=tiny["llm_prompted"], shots=2, batch_size=7), seed=0)
    det.fit(binary, None, binary.y.to_numpy())
    flows, b = binary.sample(30, random_state=0), det.backend
    alone = []
    for _, r in flows.iterrows():
        with torch.no_grad():
            logits = b.m(**b.tok(serialiser.prompt(r, det.examples), return_tensors="pt")).logits[0, -1, b.ids]
        alone.append(torch.softmax(logits.float(), -1)[1].item())
    assert np.allclose(det.predict_proba(flows, None), alone, atol=1e-5)


def test_half_precision_checkpoint_is_trained_in_float32(tiny, binary):
    det = detectors.build(dict(type="llm_lora", model=tiny["llm_lora"], epochs=1, n_per_class=40), seed=0)
    det.fit(binary, None, binary.y.to_numpy())
    assert {p.dtype for p in det.backend.m.parameters()} == {torch.float32}


def test_a_text_that_does_not_fit_is_refused_not_cut(tiny, binary):
    det = detectors.build(dict(type="llm_encoder", model=tiny["llm_encoder"], epochs=1, n_per_class=10, max_len=20), seed=0)
    with pytest.raises(detectors.TruncationError):
        det.fit(binary, None, binary.y.to_numpy())
