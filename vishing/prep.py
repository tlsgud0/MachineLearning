"""
세 데이터(피싱, 잡담, 금융 상담)에 똑같은 전처리를 적용해 dataset.csv 하나로 만든다.

  피싱  : KorCCVi_v2.csv label=1 (금감원 녹취, 중복 제거)
  잡담  : KorCCVi_v2.csv label=0 중 N_CHAT개 무작위 (국립국어원 일상대화)
  금융  : AI Hub 민원(콜센터) 금융보험 라벨링데이터, 대화 단위로 이어 붙임
          Training -> 학습용 N_FIN_TRAIN개, Validation -> 평가 전용 N_FIN_TEST개

전처리 (세 데이터 공통)
  1) 한글과 공백만 남김  -> 문장 부호, ~, 줄바꿈, 숫자, 가림 표시(000, OOO, XXX) 제거
  2) Kiwi 형태소 분석
  3) 조사(J*) 제거
  4) 형태소를 공백으로 이어 붙임
  5) 앞 MAX_TOKENS개 형태소만 남기고, 그보다 짧은 샘플은 뺌 (세 출처의 길이를 같게)

출력 열: text, label(1=피싱, 0=정상), source(vishing/chat/finance), split(train/test)
"""
import glob
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
from kiwipiepy import Kiwi
from sklearn.model_selection import train_test_split

SEED = 42
N_CHAT = 609          # 기존 노트북과 같은 개수
N_FIN_TRAIN = 300     # 학습에 넣을 금융 상담 대화 수
N_FIN_TEST = 300      # 평가 전용 금융 상담 대화 수
TEST_SIZE = 0.2       # 피싱/잡담의 평가 비율
MAX_TOKENS = 64       # 모든 샘플을 앞 64개 형태소로 자름 (길이 차이로 맞히는 것 방지)

HERE = Path(__file__).parent
DATA = HERE / "data"                     # 원본 데이터 (재배포 금지, git 제외)
AIHUB = DATA / "aihub" / "01.데이터"      # AI Hub 민원(콜센터) 질의응답 압축 해제 폴더
TURN_KEYS = ("고객질문(요청)", "상담사질문(요청)", "고객답변", "상담사답변")

kiwi = Kiwi()


def clean(text: str) -> str:
    # 형태소를 원문 글자 그대로 잘라 쓴다. "드렸습니다"의 드리+었처럼 한 글자에 겹친
    # 형태소는 하나로 합쳐서 "드렸 습니다"가 되게 한다 (ᆷ, ᆸ니다 같은 자모 조각 방지).
    text = re.sub(r"\s+", " ", re.sub(r"[^가-힣\s]", " ", str(text))).strip()
    spans = []
    for t in kiwi.tokenize(text):
        if t.tag.startswith("J"):
            continue
        start, end = t.start, t.start + t.len
        if spans and start < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return " ".join(text[s:e] for s, e in spans)


def load_aihub(split_dir: str) -> list[str]:
    dialogs = []
    for z in sorted(glob.glob(str(AIHUB / split_dir / "라벨링데이터*" / "금융보험" / "*.zip"))):
        f = zipfile.ZipFile(z)
        rows = json.loads(f.read(f.namelist()[0]).decode("utf-8-sig"))
        turns = defaultdict(list)
        for r in rows:
            utt = " ".join(r[k] for k in TURN_KEYS if r.get(k)).strip()
            turns[r["대화셋일련번호"]].append((int(r["문장번호"]), utt))
        dialogs += [" ".join(u for _, u in sorted(v)) for v in turns.values()]
    return dialogs


def main():
    kor = pd.read_csv(DATA / "KorCCVi_v2.csv", encoding="utf-8-sig")
    vishing = kor[kor.label == 1].transcript.drop_duplicates()
    chat = kor[kor.label == 0].transcript.drop_duplicates().sample(N_CHAT, random_state=SEED)

    # 금융 상담은 짧은 대화가 많아서, 넉넉히 뽑아 전처리한 뒤 MAX_TOKENS 이상인 것만 고른다
    def long_enough(dialogs, n):
        pool = pd.Series(dialogs).sample(min(len(dialogs), n * 4), random_state=SEED)
        pool = pool[[len(clean(t).split()) >= MAX_TOKENS for t in pool]]
        return pool.iloc[:n]

    fin_train = long_enough(load_aihub("1.Training"), N_FIN_TRAIN)
    fin_test = long_enough(load_aihub("2.Validation"), N_FIN_TEST)

    parts = []
    for texts, label, source in [(vishing, 1, "vishing"), (chat, 0, "chat")]:
        tr, te = train_test_split(list(texts), test_size=TEST_SIZE, random_state=SEED)
        parts += [pd.DataFrame({"raw": tr, "label": label, "source": source, "split": "train"}),
                  pd.DataFrame({"raw": te, "label": label, "source": source, "split": "test"})]
    parts += [pd.DataFrame({"raw": fin_train, "label": 0, "source": "finance", "split": "train"}),
              pd.DataFrame({"raw": fin_test, "label": 0, "source": "finance", "split": "test"})]
    df = pd.concat(parts, ignore_index=True)

    print(f"형태소 분석 중... ({len(df)}개)")
    df["text"] = [clean(t) for t in df.raw]
    # 길이 맞추기: MAX_TOKENS보다 짧으면 빼고, 나머지는 앞 MAX_TOKENS개만 남긴다
    tokens = df.text.str.split()
    dropped = df[tokens.str.len() < MAX_TOKENS].groupby("source").size()
    df = df[tokens.str.len() >= MAX_TOKENS].copy()
    df["text"] = df.text.str.split().str[:MAX_TOKENS].str.join(" ")
    df = df.drop_duplicates(subset="text")
    print(f"{MAX_TOKENS}개 형태소보다 짧아서 뺀 개수:", dropped.to_dict())

    df[["text", "label", "source", "split"]].to_csv(DATA / "dataset.csv", index=False, encoding="utf-8-sig")

    df["n_tokens"] = df.text.str.split().str.len()
    print(df.groupby(["source", "split"]).agg(개수=("text", "size"),
                                              평균_형태소=("n_tokens", "mean"),
                                              최소=("n_tokens", "min")).round(0))
    for s in ("vishing", "chat", "finance"):
        print(f"\n[{s}] {df[df.source == s].text.iloc[0][:120]}")


if __name__ == "__main__":
    main()
