"""Detectors: one interface for classical baselines and LLM detectors.

In:  fit(df_train, X_train, y_train) and predict_proba(df_test, X_test).
     Classical models read the numeric matrix X; LLM detectors read df through the serialiser.
Out: predict_proba returns P(c2) for each flow, as a 1-D numpy array.

LLM libraries (torch, transformers, peft) are imported only when an LLM detector is built,
so the classical pipeline and the tests run without them.
"""
import numpy as np

from . import serialiser


class Detector:
    name = "detector"
    uses_text = False

    def fit(self, df, X, y):
        raise NotImplementedError

    def predict_proba(self, df, X):
        raise NotImplementedError


# ---------------------------------------------------------------- classical baselines
class RandomForest(Detector):
    name = "random_forest"

    def __init__(self, seed, n_estimators=200, n_jobs=-1, **_):
        from sklearn.ensemble import RandomForestClassifier
        self.m = RandomForestClassifier(n_estimators=n_estimators, n_jobs=n_jobs, random_state=seed)

    def fit(self, df, X, y):
        self.m.fit(X, y)
        return self

    def predict_proba(self, df, X):
        return self.m.predict_proba(X)[:, 1]


class XGBoost(Detector):
    name = "xgboost"

    def __init__(self, seed, n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=-1, **_):
        try:
            from xgboost import XGBClassifier
        except ImportError as e:
            raise ImportError("xgboost is not installed: pip install -r requirements.txt") from e
        self.m = XGBClassifier(n_estimators=n_estimators, max_depth=max_depth,
                               learning_rate=learning_rate, subsample=0.8, colsample_bytree=0.8,
                               n_jobs=n_jobs, random_state=seed, eval_metric="logloss")

    def fit(self, df, X, y):
        self.m.fit(X, y)
        return self

    def predict_proba(self, df, X):
        return self.m.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- LLM detectors
def balanced_sample(df, y, n_per_class, seed):
    """Class-balanced subsample for LLM training, to bound GPU time; returns row positions."""
    rng = np.random.default_rng(seed)
    pos = []
    for cls in (0, 1):
        idx = np.flatnonzero(np.asarray(y) == cls)
        pos.extend(rng.choice(idx, size=min(n_per_class, len(idx)), replace=False))
    return np.array(sorted(pos))


class TruncationError(ValueError):
    pass


class LLMEncoder(Detector):
    """A pre-trained encoder fine-tuned for sequence classification on serialised flows."""
    name = "llm_encoder"
    uses_text = True

    def __init__(self, seed, model="distilroberta-base", epochs=2, batch_size=32, lr=2e-5,
                 max_len=192, n_per_class=5000, backend=None, **_):
        self.seed, self.model, self.epochs, self.bs = seed, model, epochs, batch_size
        self.lr, self.max_len, self.n_per_class = lr, max_len, n_per_class
        self.backend = backend or HFSequenceClassifier(model, max_len=max_len, seed=seed)

    def fit(self, df, X, y):
        pos = balanced_sample(df, y, self.n_per_class, self.seed)
        sub = df.iloc[pos]
        self.backend.train(serialiser.texts(sub), np.asarray(y)[pos], self.epochs, self.bs, self.lr)
        return self

    def predict_proba(self, df, X):
        return self.backend.score(serialiser.texts(df), self.bs)


class LLMLoRA(LLMEncoder):
    """A small open decoder LLM fine-tuned with LoRA adapters for classification."""
    name = "llm_lora"

    def __init__(self, seed, model="Qwen/Qwen2.5-0.5B", lora_r=8, lr=2e-4, backend=None, **kw):
        backend = backend or HFSequenceClassifier(model, max_len=kw.get("max_len", 192), seed=seed, lora_r=lora_r)
        super().__init__(seed, model=model, lr=lr, backend=backend, **kw)


class LLMPrompted(Detector):
    """An open instruction-tuned LLM used without training (zero-shot or few-shot).
    P(c2) is the softmax over the next-token scores of the two label words."""
    name = "llm_prompted"
    uses_text = True

    def __init__(self, seed, model="Qwen/Qwen2.5-1.5B-Instruct", shots=0, batch_size=16, backend=None, **_):
        self.seed, self.shots, self.bs = seed, shots, batch_size
        self.backend = backend or HFLabelScorer(model, seed=seed)
        self.examples = []

    def fit(self, df, X, y):
        if self.shots:                      # k examples per class, drawn from the training split
            pos = balanced_sample(df, y, self.shots, self.seed)
            self.examples = [(df.iloc[i], int(np.asarray(y)[i])) for i in pos]
        return self

    def predict_proba(self, df, X):
        prompts = [serialiser.prompt(r, self.examples) for _, r in df.iterrows()]
        return self.backend.score(prompts, self.bs)


# ---------------------------------------------------------------- Hugging Face backends
class HFSequenceClassifier:
    """Fine-tunes AutoModelForSequenceClassification (optionally with LoRA). Needs a GPU in practice."""

    def __init__(self, model, max_len=192, seed=0, lora_r=None):
        self.model_name, self.max_len, self.seed, self.lora_r = model, max_len, seed, lora_r

    def _build(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.manual_seed(self.seed)
        self.tok = AutoTokenizer.from_pretrained(self.model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # Train in float32: checkpoints stored in half precision would otherwise be trained in it,
        # where many small updates round to zero (bfloat16) or the loss overflows to NaN (float16).
        m = AutoModelForSequenceClassification.from_pretrained(self.model_name, num_labels=2).float()
        m.config.pad_token_id = self.tok.pad_token_id
        if self.lora_r:
            from peft import LoraConfig, get_peft_model
            m = get_peft_model(m, LoraConfig(task_type="SEQ_CLS", r=self.lora_r, lora_alpha=2 * self.lora_r,
                                             lora_dropout=0.05))
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = m.to(self.dev)

    def _encode(self, texts):
        """Tokenise without truncating: a cut text would hide features from the LLM only."""
        enc = self.tok(texts, padding=True, return_tensors="pt")
        if enc["input_ids"].shape[1] > self.max_len:
            raise TruncationError(f"a flow needs {enc['input_ids'].shape[1]} tokens; raise max_len ({self.max_len})")
        return enc.to(self.dev)

    def train(self, texts, y, epochs, bs, lr):
        import torch
        self._build()
        opt = torch.optim.AdamW([p for p in self.m.parameters() if p.requires_grad], lr=lr)
        y = torch.tensor(np.asarray(y), dtype=torch.long)
        g = torch.Generator().manual_seed(self.seed)
        self.m.train()
        for _ in range(epochs):
            for b in torch.randperm(len(texts), generator=g).split(bs):
                enc = self._encode([texts[i] for i in b])
                loss = self.m(**enc, labels=y[b].to(self.dev)).loss
                loss.backward()
                opt.step()
                opt.zero_grad()

    def score(self, texts, bs):
        import torch
        self.m.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                enc = self._encode(texts[i:i + bs])
                out.append(torch.softmax(self.m(**enc).logits, -1)[:, 1].float().cpu().numpy())
        return np.concatenate(out)


class HFLabelScorer:
    """Compares the next-token scores of " c2" and " benign" with a causal LM. A label word that
    the tokeniser splits is represented by its first token (Qwen2.5 splits " c2" into " c" + "2")."""

    def __init__(self, model, seed=0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.m = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.dev).eval()
        self.ids = [self.tok.encode(" " + w, add_special_tokens=False)[0] for w in ("benign", "c2")]

    def score(self, prompts, bs):
        """All prompts of a run start with the same instruction and examples. That shared part is
        read once and its attention cache reused, so only each flow's own tokens are computed."""
        import copy

        import torch
        ids = self.tok(prompts)["input_ids"]
        first, last = min(ids), max(ids)        # the shared prefix of all is that of these two
        n = 0
        while n < min(len(first), len(last)) - 1 and first[n] == last[n]:
            n += 1
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))      # similar lengths together
        out = np.empty(len(ids), dtype=np.float32)
        with torch.no_grad():
            cache = self.m(torch.tensor([first[:n]], device=self.dev), use_cache=True,
                           logits_to_keep=1).past_key_values if n else None
            for i in range(0, len(order), bs):
                rows = order[i:i + bs]
                enc = self.tok.pad({"input_ids": [ids[r][n:] for r in rows]}, return_tensors="pt").to(self.dev)
                mask, kw = enc["attention_mask"], {}
                end = mask.sum(1) - 1                                   # each flow's last real token
                if n:
                    past = copy.deepcopy(cache)
                    past.batch_repeat_interleave(len(rows))
                    kw = dict(past_key_values=past, use_cache=True)
                    mask = torch.cat([mask.new_ones(len(rows), n), mask], 1)
                hidden = self.m.model(input_ids=enc["input_ids"], attention_mask=mask, **kw).last_hidden_state
                logits = self.m.lm_head(hidden[torch.arange(len(rows), device=self.dev), end])[:, self.ids].float()
                out[rows] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        return out


REGISTRY = {"random_forest": RandomForest, "xgboost": XGBoost, "llm_encoder": LLMEncoder,
            "llm_lora": LLMLoRA, "llm_prompted": LLMPrompted}


def build(spec, seed):
    """spec = {"type": "random_forest", ...params}; an optional "name" labels the results."""
    spec = dict(spec)
    kind = spec.pop("type")
    label = spec.pop("name", kind)
    det = REGISTRY[kind](seed=seed, **spec)
    det.label = label
    return det
