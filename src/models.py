"""Model registry and the two wrappers used in the comparison.

Track "enc"    : encoder -> mean pooling -> dropout -> linear layer over the classes.
Track "encdec" : full encoder-decoder that writes the label as text. A class is scored by the log-probability of
                 its label text given the input, so every model picks from the same closed set of labels.
"""
import os
from dataclasses import dataclass

os.environ.setdefault("USE_HUB_KERNELS", "0")  # plain PyTorch only; otherwise mmBERT needs an extra kernel download
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, T5EncoderModel


@dataclass(frozen=True)
class Spec:
    hf: str
    pretty: str
    tokenizer: str      # tokenizer family
    track: str          # "enc" or "encdec"
    max_len: int
    optimizer: str
    lr: float           # fallback; run_queue.py passes the searched value
    precision: str      # "fp16", "bf16" or "fp32"
    micro_bs: int = 32
    t5: bool = False
    revision: str = None


MODELS = {
    # encoder-only
    "indicbert3": Spec("ai4bharat/IndicBERT-v3-270M", "IndicBERT v3 270M", "BPE", "enc", 128, "adamw", 2e-5, "bf16",
                       revision="0fc678697635496683188faeb582dcd741416da4"),  # pinned: this repo ships its own code
    "mmbert": Spec("jhu-clsp/mmBERT-base", "mmBERT-base", "BPE", "enc", 128, "adamw", 2e-5, "bf16"),
    "xlmr": Spec("FacebookAI/xlm-roberta-base", "XLM-R-base", "SentencePiece", "enc", 128, "adamw", 2e-5, "fp16"),
    "muril": Spec("google/muril-base-cased", "MuRIL-base", "WordPiece", "enc", 128, "adamw", 2e-5, "fp16"),
    "indicbert2": Spec("ai4bharat/IndicBERTv2-MLM-only", "IndicBERT v2", "WordPiece", "enc", 128, "adamw", 2e-5, "fp16"),
    "canine": Spec("google/canine-s", "CANINE-S", "Characters", "enc", 512, "adamw", 2e-5, "fp16"),
    "byt5": Spec("google/byt5-small", "ByT5-small (encoder)", "Bytes", "enc", 384, "adafactor", 1e-3, "fp32", 8, True),
    "myt5": Spec("Tomlim/myt5-small", "MyT5-small (encoder)", "Morpheme bytes", "enc", 384, "adafactor", 1e-3, "fp32", 8, True),
    # encoder-decoder
    "mt5_ed": Spec("google/mt5-small", "mT5-small", "SentencePiece", "encdec", 128, "adafactor", 1e-3, "fp32", 32, True),
    "byt5_ed": Spec("google/byt5-small", "ByT5-small", "Bytes", "encdec", 384, "adafactor", 1e-3, "fp32", 8, True),
    "myt5_ed": Spec("Tomlim/myt5-small", "MyT5-small", "Morpheme bytes", "encdec", 384, "adafactor", 1e-3, "fp32", 8, True),
}
PRETTY = {k: s.pretty for k, s in MODELS.items()}
T5_KW = {"dtype": torch.float32, "dropout_rate": 0.1}  # MyT5 ships with dropout 0.0, ByT5/mT5 with 0.1: use 0.1 for all

# The word the decoder writes for each dataset label.
VERBALIZER = {"positive": "positive", "negative": "negative", "neutral": "neutral",
              "Positive": "positive", "Negative": "negative", "Mixed_feelings": "mixed",
              "unknown_state": "unknown", "not-Kannada": "other"}


def load_tokenizer(key):
    s = MODELS[key]
    if key.startswith("myt5"):
        from transformers import MyT5Tokenizer
        return MyT5Tokenizer.from_pretrained(s.hf)
    return AutoTokenizer.from_pretrained(s.hf, revision=s.revision)


class Classifier(nn.Module):
    """Encoder-only track."""

    def __init__(self, key, n_classes, dropout=0.1):
        super().__init__()
        s = MODELS[key]
        self.key = key
        if s.t5:
            self.encoder = T5EncoderModel.from_pretrained(s.hf, **T5_KW)
            hidden = self.encoder.config.d_model
        elif key == "indicbert3":  # Gemma 3 with bidirectional attention
            lm = AutoModelForCausalLM.from_pretrained(s.hf, revision=s.revision, trust_remote_code=True,
                                                      dtype=torch.float32)
            self.encoder = lm.model
            hidden = lm.config.hidden_size
        else:
            self.encoder = AutoModel.from_pretrained(s.hf, dtype=torch.float32)
            hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_classes)

    def embed_layer(self):
        """The module that turns token ids into vectors (used by explain.py)."""
        if self.key == "canine":  # CANINE has no get_input_embeddings(); hash-embedding module is the input layer
            return self.encoder.char_embeddings
        if MODELS[self.key].t5:   # T5EncoderModel.shared is not the module its encoder actually calls
            return self.encoder.encoder.embed_tokens
        return self.encoder.get_input_embeddings()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **kw):
        extra = {"token_type_ids": token_type_ids} if self.key == "canine" else {}
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **extra).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(self.dropout(pooled))

    def example_loss(self, enc, y):
        return F.cross_entropy(self(**enc).float(), y, reduction="none")


class Seq2SeqClassifier(nn.Module):
    """Encoder-decoder track: P(class | x) is P(label text | x)."""

    def __init__(self, key, classes, tok):
        super().__init__()
        self.key = key
        self.lm = AutoModelForSeq2SeqLM.from_pretrained(MODELS[key].hf, **T5_KW)
        self.label_texts = [VERBALIZER[c] for c in classes]
        ids = [tok(t)["input_ids"] for t in self.label_texts]  # each ends with </s>
        L = max(map(len, ids))
        self.register_buffer("label_ids", torch.tensor([i + [-100] * (L - len(i)) for i in ids]), persistent=False)

    @staticmethod
    def _nll(logits, labels):
        """Summed token negative log-likelihood per row, i.e. -log P(label text | x)."""
        return F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none").sum(1)

    def example_loss(self, enc, y):
        labels = self.label_ids[y]
        out = self.lm(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels)
        return self._nll(out.logits, labels)

    def forward(self, input_ids=None, attention_mask=None, **kw):
        """Class scores (batch x classes): the encoder runs once, the decoder once per class."""
        B, C = input_ids.shape[0], self.label_ids.shape[0]
        enc_out = self.lm.get_encoder()(input_ids=input_ids, attention_mask=attention_mask)
        enc_out.last_hidden_state = enc_out.last_hidden_state.repeat_interleave(C, 0)
        labels = self.label_ids.repeat(B, 1)
        out = self.lm(encoder_outputs=enc_out, attention_mask=attention_mask.repeat_interleave(C, 0), labels=labels)
        return -self._nll(out.logits, labels).view(B, C)

    @torch.no_grad()
    def write_answer(self, tok, input_ids, attention_mask, **kw):
        """Free greedy generation; returns the class index, or -1 if the text is not one of the labels."""
        g = self.lm.generate(input_ids=input_ids, attention_mask=attention_mask, do_sample=False, num_beams=1,
                             max_new_tokens=self.label_ids.shape[1])
        txt = [t.strip() for t in tok.batch_decode(g, skip_special_tokens=True)]
        return [self.label_texts.index(t) if t in self.label_texts else -1 for t in txt]


def build(key, classes, tok):
    return Classifier(key, len(classes)) if MODELS[key].track == "enc" else Seq2SeqClassifier(key, classes, tok)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
