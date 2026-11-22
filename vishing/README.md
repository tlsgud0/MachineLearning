# 보이스피싱 탐지 · word2vec(CBOW) + LSTM

"진짜 은행 전화도 사기라고 할까?" 프로젝트의 학습 코드.
기존 프로젝트([selfcontrol7/Korean_Voice_Phishing_Detection](https://github.com/selfcontrol7/Korean_Voice_Phishing_Detection))의 KoBERT 모델은
정상 데이터가 일상 잡담뿐이라 진짜 금융 상담 전화도 사기로 판정한다.
우리는 ① 정상 데이터에 AI Hub 금융 상담 통화를 추가하고 ② 직접 학습한 word2vec 임베딩 + 한 방향 LSTM으로 분류한다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `prep.py` | 피싱·잡담(`KorCCVi_v2.csv`)과 AI Hub 금융 상담에 같은 전처리 적용 → `data/dataset.csv` |
| `train_w2v_lstm.py` | word2vec(CBOW) 학습 → LSTM 분류기 학습 → 출처별 평가 |
| `results/` | 학습 로그, 평가 결과(JSON) |

## 데이터 (git에 올리지 않음)

금감원·국립국어원·AI Hub 데이터는 재배포 금지라 `data/` 폴더는 `.gitignore`로 제외했다. 각자 받아서 넣는다.

```
data/
├─ KorCCVi_v2.csv                    # 기존 저장소 Data_Collection_Preprocessing/
├─ aihub/01.데이터/                   # AI Hub 민원(콜센터) 질의응답, 라벨링데이터만 있으면 됨 (각자 신청)
└─ dataset.csv                       # prep.py 결과
```

`dataset.csv` 구성 (모두 앞 64형태소, 조사 제거):

| 출처 | 학습 | 평가 |
|---|---|---|
| 피싱 | 490 | 110 |
| 잡담 | 487 | 122 |
| 금융 상담 | 299 | 295 (AI Hub Validation 폴더에서만) |

## 실행

```bash
pip install -r requirements.txt
python prep.py                                # data/dataset.csv 만들기
python train_w2v_lstm.py                      # 우리 모델 (잡담 + 금융 상담)
python train_w2v_lstm.py --no-finance         # 비교용 (잡담만)
python train_w2v_lstm.py --predict "문장"      # 저장된 모델로 피싱 확률
```

## 결과 (평가 데이터 527개)

| 학습 데이터 | 피싱 탐지율 | 잡담 오탐률 | 금융 상담 오탐률 |
|---|---|---|---|
| 잡담만 (`--no-finance`) | 96.4% | 0.0% | 93.2% |
| **잡담 + 금융 상담** | **99.1%** | 1.6% | **1.0%** |

word2vec 가까운 단어: 대출 → 조건·자금·주택·금리, 검찰 → 지검·검찰청, 이체 → 자동·송금·출금

## 모델 설정

- word2vec: CBOW(`sg=0`), 100차원, window 5, min_count 2, 20 epoch, **학습 데이터로만 학습**
- LSTM: Embedding(word2vec으로 초기화, 미세조정) → LSTM(128, 한 방향) → Dropout(0.3) → Linear(1)
- 피싱 : 정상 ≈ 1 : 2 → `BCEWithLogitsLoss(pos_weight = 정상 수 / 피싱 수)`
- Adam 1e-3, 배치 32, 15 epoch, 학습 데이터의 10%로 검증해 F1이 가장 높은 에폭을 선택
