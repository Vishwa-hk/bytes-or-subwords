"""Model registry + one shared classification head (mean pooling -> dropout -> linear)."""
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, T5EncoderModel

MODELS = {
    # key: (hf id, family, max_len, optimizer, default lr, amp)
    "xlmr": ("FacebookAI/xlm-roberta-base", "subword", 128, "adamw", 2e-5, True),
    "muril": ("google/muril-base-cased", "subword", 128, "adamw", 2e-5, True),
    "indicbert2": ("ai4bharat/IndicBERTv2-MLM-only", "subword", 128, "adamw", 2e-5, True),
    "canine": ("google/canine-s", "char", 512, "adamw", 2e-5, True),
    "byt5": ("google/byt5-small", "byte", 384, "adafactor", 3e-4, False),  # T5 unstable in fp16
}
PRETTY = {"xlmr": "XLM-R-base", "muril": "MuRIL-base", "indicbert2": "IndicBERT v2",
          "canine": "CANINE-S", "byt5": "ByT5-small"}


def load_tokenizer(key):
    return AutoTokenizer.from_pretrained(MODELS[key][0])


class Classifier(nn.Module):
    def __init__(self, key, n_classes, dropout=0.1):
        super().__init__()
        hf = MODELS[key][0]
        if key == "byt5":
            self.encoder = T5EncoderModel.from_pretrained(hf)
        else:
            self.encoder = AutoModel.from_pretrained(hf)
        hidden = self.encoder.config.d_model if key == "byt5" else self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_classes)
        self.key = key

    def embed_layer(self):
        if self.key == "canine":  # CANINE has no get_input_embeddings(); hash-embedding module is the input layer
            return self.encoder.char_embeddings
        if self.key == "byt5":  # T5EncoderModel.shared is not the module its encoder actually calls
            return self.encoder.encoder.embed_tokens
        return self.encoder.get_input_embeddings()

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kw):
        if self.key == "canine":
            # CANINE downsamples internally; its last_hidden_state is back at character resolution
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                               token_type_ids=kw.get("token_type_ids"))
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds)
        h = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(self.dropout(pooled))


def count_params(model):
    return sum(p.numel() for p in model.parameters())
