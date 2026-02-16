import json
import os
import pickle
import re

from flask import Flask, jsonify, render_template, request
import torch
import torch.nn as nn
import torch.nn.functional as F

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

MODEL_READY = False
WORD2ID = {}
ID2WORD = {}
BERT_CONFIG = {}
SBERT_CONFIG = {}
PAD_ID = 0


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def encode_sentence(sentence: str, max_len: int) -> tuple[list[int], list[int], list[int]]:
    tokens = clean_text(sentence).split()
    token_ids = [WORD2ID.get(t, WORD2ID["[UNK]"]) for t in tokens]
    input_ids = [WORD2ID["[CLS]"]] + token_ids + [WORD2ID["[SEP]"]]
    segment_ids = [0] * len(input_ids)

    if len(input_ids) > max_len:
        input_ids = input_ids[:max_len]
        segment_ids = segment_ids[:max_len]

    attention_mask = [1] * len(input_ids)
    pad_len = max_len - len(input_ids)
    input_ids += [PAD_ID] * pad_len
    segment_ids += [0] * pad_len
    attention_mask += [0] * pad_len
    return input_ids, segment_ids, attention_mask


def get_attn_pad_mask(seq_q: torch.Tensor, seq_k: torch.Tensor) -> torch.Tensor:
    batch_size, len_q = seq_q.size()
    batch_size, len_k = seq_k.size()
    pad_attn_mask = seq_k.eq(PAD_ID).unsqueeze(1)
    return pad_attn_mask.expand(batch_size, len_q, len_k).to(DEVICE)


class Embedding(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, n_segments: int, d_model: int):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.seg_embed = nn.Embedding(n_segments, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        pos = torch.arange(seq_len, dtype=torch.long, device=x.device)
        pos = pos.unsqueeze(0).expand_as(x)
        embedding = self.tok_embed(x) + self.pos_embed(pos) + self.seg_embed(seg)
        return self.norm(embedding)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k: int):
        super().__init__()
        self.d_k = d_k

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, attn_mask: torch.Tensor):
        scores = torch.matmul(Q, K.transpose(-1, -2)) / (self.d_k ** 0.5)
        scores = scores.masked_fill(attn_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        return context, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads: int, d_model: int, d_k: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_k
        self.W_Q = nn.Linear(d_model, d_k * n_heads)
        self.W_K = nn.Linear(d_model, d_k * n_heads)
        self.W_V = nn.Linear(d_model, self.d_v * n_heads)
        self.fc = nn.Linear(self.d_v * n_heads, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, attn_mask: torch.Tensor):
        residual, batch_size = Q, Q.size(0)
        q_s = self.W_Q(Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k_s = self.W_K(K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v_s = self.W_V(V).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)

        attn_mask = attn_mask.unsqueeze(1).repeat(1, self.n_heads, 1, 1)
        context, attn = ScaledDotProductAttention(self.d_k)(q_s, k_s, v_s, attn_mask)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.n_heads * self.d_v)
        output = self.fc(context)
        return self.layer_norm(output + residual), attn


class PoswiseFeedForwardNet(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class EncoderLayer(nn.Module):
    def __init__(self, n_heads: int, d_model: int, d_ff: int, d_k: int):
        super().__init__()
        self.enc_self_attn = MultiHeadAttention(n_heads, d_model, d_k)
        self.pos_ffn = PoswiseFeedForwardNet(d_model, d_ff)

    def forward(self, enc_inputs: torch.Tensor, enc_self_attn_mask: torch.Tensor):
        enc_outputs, attn = self.enc_self_attn(enc_inputs, enc_inputs, enc_inputs, enc_self_attn_mask)
        enc_outputs = self.pos_ffn(enc_outputs)
        return enc_outputs, attn


class BERT(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, d_model: int, d_ff: int, d_k: int, n_segments: int, vocab_size: int, max_len: int):
        super().__init__()
        self.embedding = Embedding(vocab_size, max_len, n_segments, d_model)
        self.layers = nn.ModuleList([EncoderLayer(n_heads, d_model, d_ff, d_k) for _ in range(n_layers)])

    def get_last_hidden_state(self, input_ids: torch.Tensor, segment_ids: torch.Tensor):
        output = self.embedding(input_ids, segment_ids)
        enc_self_attn_mask = get_attn_pad_mask(input_ids, input_ids)
        for layer in self.layers:
            output, _ = layer(output, enc_self_attn_mask)
        return output


def mean_pool(token_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    in_mask = attention_mask.unsqueeze(-1).expand(token_embeds.size()).float()
    pooled = torch.sum(token_embeds * in_mask, dim=1) / torch.clamp(in_mask.sum(dim=1), min=1e-9)
    return pooled


def load_resources() -> None:
    global MODEL_READY, WORD2ID, ID2WORD, BERT_CONFIG, SBERT_CONFIG, PAD_ID

    vocab_path = os.path.join(MODEL_DIR, "bert_vocab.pkl")
    bert_config_path = os.path.join(MODEL_DIR, "bert_config.json")
    sbert_config_path = os.path.join(MODEL_DIR, "sbert_config.json")
    bert_ckpt = os.path.join(MODEL_DIR, "bert_from_scratch.pth")
    sbert_ckpt = os.path.join(MODEL_DIR, "sbert_head.pth")

    if not all(os.path.exists(p) for p in [vocab_path, bert_config_path, sbert_config_path, bert_ckpt, sbert_ckpt]):
        MODEL_READY = False
        return

    with open(vocab_path, "rb") as f:
        vocab_payload = pickle.load(f)
        WORD2ID = vocab_payload["word2id"]
        ID2WORD = vocab_payload["id2word"]

    with open(bert_config_path, "r") as f:
        BERT_CONFIG = json.load(f)

    with open(sbert_config_path, "r") as f:
        SBERT_CONFIG = json.load(f)

    PAD_ID = WORD2ID["[PAD]"]

    model = BERT(
        BERT_CONFIG["n_layers"],
        BERT_CONFIG["n_heads"],
        BERT_CONFIG["d_model"],
        BERT_CONFIG["d_ff"],
        BERT_CONFIG["d_k"],
        BERT_CONFIG["n_segments"],
        BERT_CONFIG["vocab_size"],
        BERT_CONFIG["max_len"],
    ).to(DEVICE)

    classifier_head = nn.Linear(BERT_CONFIG["d_model"] * 3, 3).to(DEVICE)

    model.load_state_dict(torch.load(bert_ckpt, map_location=DEVICE), strict=False)
    classifier_head.load_state_dict(torch.load(sbert_ckpt, map_location=DEVICE))
    model.eval()
    classifier_head.eval()

    app.config["SBERT_MODEL"] = model
    app.config["SBERT_HEAD"] = classifier_head
    MODEL_READY = True


load_resources()


def predict_nli(premise: str, hypothesis: str) -> dict:
    if not MODEL_READY:
        return {"error": "Model files not found. Run A4.ipynb to train and save the model first."}

    model = app.config["SBERT_MODEL"]
    classifier_head = app.config["SBERT_HEAD"]
    max_len = min(SBERT_CONFIG.get("max_len", 64), BERT_CONFIG.get("max_len", 64))
    label_names = SBERT_CONFIG.get("label_names", ["entailment", "neutral", "contradiction"])

    premise_ids, premise_segments, premise_mask = encode_sentence(premise, max_len)
    hypo_ids, hypo_segments, hypo_mask = encode_sentence(hypothesis, max_len)

    inputs_ids_a = torch.tensor([premise_ids], dtype=torch.long, device=DEVICE)
    inputs_ids_b = torch.tensor([hypo_ids], dtype=torch.long, device=DEVICE)
    attention_a = torch.tensor([premise_mask], dtype=torch.long, device=DEVICE)
    attention_b = torch.tensor([hypo_mask], dtype=torch.long, device=DEVICE)
    segment_a = torch.tensor([premise_segments], dtype=torch.long, device=DEVICE)
    segment_b = torch.tensor([hypo_segments], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        u = model.get_last_hidden_state(inputs_ids_a, segment_a)
        v = model.get_last_hidden_state(inputs_ids_b, segment_b)
        u_mean = mean_pool(u, attention_a)
        v_mean = mean_pool(v, attention_b)
        uv_abs = torch.abs(u_mean - v_mean)
        x = torch.cat([u_mean, v_mean, uv_abs], dim=-1)
        logits = classifier_head(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    best_idx = int(torch.argmax(torch.tensor(probs)))
    return {
        "label": label_names[best_idx],
        "scores": {label_names[i]: round(probs[i], 4) for i in range(len(label_names))},
    }


@app.route("/")
def home():
    return render_template("index.html", model_ready=MODEL_READY)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    premise = data.get("premise", "").strip()
    hypothesis = data.get("hypothesis", "").strip()

    if not premise or not hypothesis:
        return jsonify({"error": "Please provide both premise and hypothesis."}), 400

    result = predict_nli(premise, hypothesis)
    if "error" in result:
        return jsonify(result), 500

    return jsonify(result)


if __name__ == "__main__":
    load_resources()
    app.run(debug=True, host="0.0.0.0", port=8080)
