"""
word2vec(CBOW) 임베딩 + 한 방향 LSTM 보이스피싱 분류기

  데이터: data/dataset.csv (prep.py 결과 · 피싱 600 / 잡담 609 / 금융 상담 594, 모두 앞 64형태소)
  1) word2vec(CBOW)을 학습 데이터 문장으로만 학습 (평가 데이터 누출 방지)
  2) word2vec 벡터로 Embedding 층을 초기화하고 LSTM(128)으로 분류
  3) 피싱 : 정상 ≈ 1 : 2 이므로 손실에 피싱 가중치(pos_weight)를 준다
  4) 평가는 출처별로 따로 본다: 피싱 탐지율 / 잡담 오탐률 / 금융 상담 오탐률

실행
  python train_w2v_lstm.py                  # 잡담 + 금융 상담으로 학습 (우리 모델)
  python train_w2v_lstm.py --no-finance     # 잡담만으로 학습 (기존 데이터 구성, 비교용)
  python train_w2v_lstm.py --predict "문장" ...   # 저장된 모델로 문장의 피싱 확률 출력
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

SEED = 42
MAX_LEN = 64
W2V_DIM, W2V_WINDOW, W2V_MIN_COUNT, W2V_EPOCHS = 100, 5, 2, 20
HIDDEN, BATCH, EPOCHS, LR = 128, 32, 15, 1e-3
VAL_RATIO = 0.1          # 학습 데이터 중 에폭 선택용 검증 비율
LOG_EVERY = 5            # 반복 몇 번마다 로그에 평균 손실을 기록할지
PAD, UNK = 0, 1

HERE = Path(__file__).parent
DATA, MODELS, RESULTS = HERE / "data", HERE / "models", HERE / "results"


def set_seed():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


class LSTMClassifier(nn.Module):
    def __init__(self, emb_matrix):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_matrix), freeze=False, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_matrix.shape[1], HIDDEN, batch_first=True)  # 한 방향
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(HIDDEN, 1)

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.emb(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)          # h[-1]: 마지막 단어까지 읽은 상태
        return self.out(self.dropout(h[-1])).squeeze(-1)


def encode(token_lists, vocab):
    ids = torch.full((len(token_lists), MAX_LEN), PAD, dtype=torch.long)
    lengths = []
    for i, toks in enumerate(token_lists):
        toks = toks[:MAX_LEN] or ["<unk>"]
        ids[i, :len(toks)] = torch.tensor([vocab.get(t, UNK) for t in toks])
        lengths.append(len(toks))
    return ids, torch.tensor(lengths)


@torch.no_grad()
def predict_proba(model, token_lists, vocab):
    model.eval()
    probs = []
    for i in range(0, len(token_lists), 256):
        ids, lengths = encode(token_lists[i:i + 256], vocab)
        probs += torch.sigmoid(model(ids, lengths)).tolist()
    return np.array(probs)


def source_metrics(df, probs):
    """출처별 지표. 피싱은 '피싱으로 맞힌 비율', 정상은 '피싱으로 잘못 판정한 비율'."""
    pred = (probs > 0.5).astype(int)
    out = {}
    for src, name in (("vishing", "피싱 탐지율"), ("chat", "잡담 오탐률"), ("finance", "금융 상담 오탐률")):
        m = (df.source == src).values
        if m.any():
            out[name] = round(float(pred[m].mean()), 4)
            out[f"{name} 개수"] = int(m.sum())
    out["정확도"] = round(float((pred == df.label.values).mean()), 4)
    out["F1"] = round(float(f1_score(df.label.values, pred)), 4)
    return out


def train(no_finance):
    set_seed()
    tag = "w2v_lstm_nofinance" if no_finance else "w2v_lstm"
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)

    df = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig")
    train_df, test_df = df[df.split == "train"], df[df.split == "test"]
    if no_finance:
        train_df = train_df[train_df.source != "finance"]
    tr, va = train_test_split(train_df, test_size=VAL_RATIO, random_state=SEED, stratify=train_df.label)
    tr_tok = [t.split() for t in tr.text]

    # 1) word2vec(CBOW, sg=0)을 학습 데이터로만 학습
    w2v = Word2Vec(tr_tok, vector_size=W2V_DIM, window=W2V_WINDOW, min_count=W2V_MIN_COUNT,
                   sg=0, epochs=W2V_EPOCHS, seed=SEED, workers=1)
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for w in w2v.wv.index_to_key:
        vocab[w] = len(vocab)
    emb = np.zeros((len(vocab), W2V_DIM), dtype=np.float32)
    emb[UNK] = np.random.normal(0, 0.1, W2V_DIM)
    for w, i in vocab.items():
        if i > UNK:
            emb[i] = w2v.wv[w]

    # 2) LSTM 학습 (3) 피싱 가중치: 정상 수 / 피싱 수
    model = LSTMClassifier(emb)
    pos_weight = torch.tensor((tr.label == 0).sum() / (tr.label == 1).sum(), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    tr_items = list(zip(tr_tok, tr.label.tolist()))
    va_tok = [t.split() for t in va.text]
    iters = (len(tr_items) + BATCH - 1) // BATCH
    log = open(RESULTS / f"{tag}_train_log.txt", "w", encoding="utf-8")

    def write(line):
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    write(f"학습 {len(tr)} / 검증 {len(va)} / 평가 {len(test_df)} · 어휘 {len(vocab)}개 · 피싱 가중치 {pos_weight.item():.2f}")
    best_f1, best_state, start = -1, None, time.time()
    for e in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(tr_items)
        total, count = 0.0, 0
        for it, i in enumerate(range(0, len(tr_items), BATCH), 1):
            toks, labels = zip(*tr_items[i:i + BATCH])
            ids, lengths = encode(list(toks), vocab)
            loss = loss_fn(model(ids, lengths), torch.tensor(labels, dtype=torch.float32))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item(); count += 1
            if it % LOG_EVERY == 1 or it == iters:
                write(f"| 에폭 {e} |  반복 {it} / {iters} | 시간 {int(time.time() - start)}[s] | 손실 {total / count:.4f}")
                total, count = 0.0, 0
        va_pred = (predict_proba(model, va_tok, vocab) > 0.5).astype(int)
        acc = float((va_pred == va.label.values).mean())
        f1 = float(f1_score(va.label.values, va_pred))
        write(f"| 에폭 {e} 완료 | 시간 {int(time.time() - start)}[s] | 검증 정확도 {acc:.4f} | F1 {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_epoch = f1, e
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    log.close()

    # 검증 F1이 가장 높았던 에폭의 모델로 평가
    model.load_state_dict(best_state)
    torch.save({"state": best_state, "vocab": vocab, "emb_shape": emb.shape}, MODELS / f"{tag}.pt")
    w2v.save(str(MODELS / f"{tag}_word2vec.model"))

    result = {"모델": tag, "선택된 에폭": best_epoch,
              "평가": source_metrics(test_df, predict_proba(model, [t.split() for t in test_df.text], vocab))}
    probe = ["대출", "검찰", "계좌", "이체"]
    result["word2vec 가까운 단어"] = {w: [x for x, _ in w2v.wv.most_similar(w, topn=5)] for w in probe if w in w2v.wv}
    (RESULTS / f"{tag}_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def predict(sentences, tag):
    from prep import clean  # 학습 데이터와 같은 전처리 (Kiwi, 조사 제거)
    ckpt = torch.load(MODELS / f"{tag}.pt")
    model = LSTMClassifier(np.zeros(ckpt["emb_shape"], dtype=np.float32))
    model.load_state_dict(ckpt["state"])
    toks = [clean(s).split()[:MAX_LEN] for s in sentences]
    for s, p in zip(sentences, predict_proba(model, toks, ckpt["vocab"])):
        print(f"[{s}] 피싱 확률 {p:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-finance", action="store_true", help="금융 상담 없이 학습 (기존 데이터 구성)")
    ap.add_argument("--predict", nargs="+", metavar="문장", help="저장된 모델로 피싱 확률 출력")
    args = ap.parse_args()
    tag = "w2v_lstm_nofinance" if args.no_finance else "w2v_lstm"
    if args.predict:
        predict(args.predict, tag)
    else:
        train(args.no_finance)
