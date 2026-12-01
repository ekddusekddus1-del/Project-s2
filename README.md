# 2026 신호 및 시스템 2차 챌린지: 딥러닝 기반 음성 잡음 제거

- **팀명:** 늙크크
- **제출 회차:** 1차
- **제출 버전:** 런어스 제출 글에 적은 커밋 해시

단일 채널 16 kHz 음성 향상 모델입니다. 압축 크기와 위상을 병렬로 추정하는 MP-SENet을 사용합니다.
대규모 DNS Challenge 데이터로 사전학습된 공개 가중치에서 출발해(아래 4절, 출처와 라이선스 명시),
챌린지 train 데이터와 외부 잡음으로 미세조정했습니다.
처음 보는 잡음에 대한 일반화를 별도의 unseen 평가셋으로 확인하고, 그 점수로 최종 가중치를 골랐습니다.

| 제출 가중치 | Validation PESQ-WB | Validation SNR | unseen PESQ-WB | unseen SNR |
| :--- | ---: | ---: | ---: | ---: |
| `weights/best.pt` (미세조정 epoch 20) | 3.296 | 19.68 dB | 2.729 | 16.20 dB |

## 1. 설치

**Python 3.12**에서 시험했습니다(3.12.16, Windows 11). 추론은 GPU 없이 CPU로도 동작합니다.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt          # 추론용
pip install -r requirements-train.txt    # 학습·평가용 (선택)
```

| 패키지 | 버전 | 용도 |
| :--- | :--- | :--- |
| torch | 2.15.0 | 모델 추론 |
| numpy | 2.5.4 | 배열 처리 |
| scipy | 1.18.1 | 리샘플링 (16 kHz가 아닌 입력에만 사용) |
| soundfile | 0.14.0 | WAV 읽기/쓰기 |
| pesq, pandas | 0.0.4, 3.1.1 | 평가와 학습 기록 (추론에는 불필요) |

빈 가상환경에 `requirements.txt`만 설치하고, 새로 clone한 저장소에서 `python main.py`가 동작하는 것을 확인했습니다.

## 2. 추론 (제출 실행 방법)

저장소 루트에 `input/` 폴더를 만들고 테스트 WAV를 넣은 뒤 실행합니다.

```bash
python main.py                                         # ./input -> ./output, 가중치 weights/best.pt
python main.py --input <입력 폴더> --output <출력 폴더>    # 폴더 직접 지정
python main.py --device cpu                            # GPU가 있어도 CPU 사용
```

- `input/`의 모든 `.wav`를 처리해 `output/`에 **같은 파일명**으로 저장합니다.
- 출력은 입력과 같은 샘플링 주파수, 채널 수, 샘플 수, 샘플 형식(예: PCM_16)을 유지합니다. 16 kHz가 아닌 입력은 16 kHz로 바꿔 처리한 뒤 원래 주파수로 되돌립니다.
- 가중치는 저장소의 [weights/best.pt](weights/best.pt)를 상대 경로로 읽습니다. 개인 PC 절대 경로를 수정할 곳은 없고, 추론 중에 추가로 다운로드하는 파일도 없습니다.
- 처리 시간: 3초 파일당 CPU에서 약 5~15초입니다(4코어 노트북, 다른 작업 부하에 따라 다름). 483개면 약 40분~2시간이 걸립니다. GPU가 있으면 자동으로 사용합니다. 긴 파일은 4초 단위로 겹쳐 처리해 이어 붙입니다.
- `output/`에는 입력 WAV 하나당 같은 이름의 WAV 하나만 만들고, 다른 파일은 쓰지 않습니다.

## 3. 모델

```
noisy ─► RMS 정규화 ─► STFT (Hann 400, hop 100, n_fft 400)
      ─► [압축 크기 |Y|^0.3, 위상 ∠Y]  (2채널, T × 201)
      ─► DenseEncoder (dilated DenseBlock, 주파수 201 → 101)
      ─► TS-Transformer × 4  (주파수축 / 시간축 Transformer, Multi-head attention + 양방향 GRU, 64채널)
      ├─► Mask Decoder   → 크기 마스크 (learnable sigmoid, 상한 2) × |Y|^0.3
      └─► Phase Decoder  → (실수, 허수) 의사 성분 → atan2 → 위상
      ─► iSTFT ─► 정규화 복원 ─► enhanced
```

| 항목 | 내용 |
| :--- | :--- |
| 파라미터 | 2.26M (가중치 파일 9 MB) |
| 구현 | [src/mpnet.py](src/mpnet.py): 공식 구현을 옮긴 것. 공식 가중치를 그대로 불러오며, 공식 코드와 출력이 수치상 동일함을 확인 |
| 참고 문헌 | Lu, Ai & Ling, *MP-SENet* (Interspeech 2023); *Explicit estimation of magnitude and phase spectra in parallel for high-quality speech enhancement* (arXiv:2308.08926) |

## 4. 사전학습 가중치와 학습

### 사전학습 가중치 (외부 자료)
- **출처:** MP-SENet 공식 저장소 <https://github.com/yxlu-0102/MP-SENet>의 `best_ckpt/g_best_dns`. DNS Challenge 데이터로 저자들이 학습한 가중치입니다. MIT License, Copyright (c) 2023 Yexin Lu ([licenses/MP-SENet-LICENSE](licenses/MP-SENet-LICENSE)).
- **버전:** 공식 저장소 커밋 `89932cfe90d1dacb8e170e4a331d762462c21792` (2025-05-19)
- **적용 방식**
  - 모델 코드는 공식 구현을 [src/mpnet.py](src/mpnet.py)로 옮겼습니다. 공식 가중치를 그대로 불러오며, 출력이 공식 코드와 같음을 확인했습니다.
  - 가중치는 [tools/import_official_mpsenet.py](tools/import_official_mpsenet.py)로 이 저장소 형식으로 바꿔 [weights/pretrained_mpsenet_dns.pt](weights/pretrained_mpsenet_dns.pt)에 두었습니다.
  - 이 가중치를 시작점으로 아래처럼 미세조정했습니다.

### 외부 데이터
외부 데이터는 **학습용 잡음**과 **가중치 선택용 unseen 평가셋**에만 썼습니다. 둘은 잡음 종류가 겹치지 않게 나눴습니다. 음성은 모두 챌린지 데이터만 썼고, 챌린지 validation은 학습에 쓰지 않았습니다.

| 데이터셋 | 출처·버전 | 사용 범위 | 학습에 사용 | 평가(unseen)에만 사용 |
| :--- | :--- | :--- | :--- | :--- |
| DEMAND (CC BY 4.0) | Zenodo record 1227121, `*_16k.zip` | 17개 환경의 1번 채널(`ch01.wav`), 환경 단위로 나눔 | 11개: DLIVING, DWASHING, NFIELD, NPARK, OHALLWAY, OOFFICE, PRESTO, PSTATION, SPSQUARE, TBUS, TCAR | 6개: DKITCHEN, NRIVER, OMEETING, PCAFETER, STRAFFIC, TMETRO |
| ESC-50 (CC BY-NC 3.0) | GitHub `karolpiczak/ESC-50` master (2026-11-25 받음), 44.1 → 16 kHz | 50개 클래스 2000개 클립 전체(5개 fold 모두), fold가 아니라 클래스 단위로 나눔 | 나머지 38개 클래스 | 12개: dog, rain, crying_baby, door_wood_knock, helicopter, chainsaw, siren, keyboard_typing, vacuum_cleaner, church_bells, clapping, engine |

나누는 목록은 [tools/make_unseen_set.py](tools/make_unseen_set.py)의 `HELDOUT_DEMAND`, `HELDOUT_ESC`에 있고, [tools/prepare_noise.py](tools/prepare_noise.py)가 학습 잡음에서 이 목록을 빼는지 확인합니다.
### 미세조정 (제출 가중치)
[train.py](train.py)는 사전학습 가중치에서 시작하는 미세조정(`--init`)과 처음부터 학습하는 것을 모두 지원합니다. Colab GPU(T4)에서 [colab_train.ipynb](colab_train.ipynb)로 실행했습니다.

```bash
# 외부 잡음과 unseen 평가셋 준비 (DEMAND 16 kHz, ESC-50 원본이 필요)
python tools/make_unseen_set.py --data <데이터 폴더> --demand <DEMAND> --esc <ESC-50-master> --out <eval 폴더>
python tools/prepare_noise.py --demand <DEMAND> --esc <ESC-50-master> --out train_noise.npz

# 미세조정
python train.py --data <train/와 validation/이 있는 폴더> --out runs/ft_dns_v1 \
    --init weights/pretrained_mpsenet_dns.pt --ext-noise train_noise.npz --unseen-data <eval 폴더> \
    --lr 1e-4 --lr-decay 0.95 --remix-prob 0.75 --ext-prob 0.6 --epochs 20
python evaluate.py --data <데이터 폴더> --weights runs/ft_dns_v1/best.pt
```

| 항목 | 값 |
| :--- | :--- |
| 시작점 | `weights/pretrained_mpsenet_dns.pt` |
| seed | 1234 |
| batch / 학습 구간 | 4 / 2초 무작위 crop (epoch당 324 step) |
| 학습률 | 1e-4, epoch마다 ×0.95 |
| epoch | 20 (Colab 할당량 때문에 epoch 9에서 끊긴 뒤 `last.pt`로 이어서 학습). **epoch 20** 선택 |
| 선택 기준 | 매 epoch unseen PESQ-WB가 가장 높은 가중치 (학습 전 epoch 0 점수도 후보에 포함) |
| 학습 시간 | epoch당 약 5분 40초 (학습 280초 + 평가 60초, T4) |
| 기록 | [results/ft_dns_v1/history.csv](results/ft_dns_v1/history.csv) |

**학습 샘플 구성**: 학습 샘플은 매번 아래 셋 중 하나로 만듭니다.
- 25%: 원래 train 쌍
- 30%: 챌린지 train 잡음 재합성. 데이터가 `noisy = clean + noise` 형태의 가산 혼합이라, 학습 중 메모리에서 `noise = noisy − clean`을 구해 다른 파일의 음성과 섞습니다. 분리한 잡음 파형은 파일로 저장하거나 제출하지 않습니다.
- 45%: 외부 잡음 재합성. [tools/prepare_noise.py](tools/prepare_noise.py)가 만든 잡음 모음(DEMAND 11개 환경 + ESC-50 38개 클래스, 약 3시간)을 씁니다. unseen 평가용 잡음은 뺐습니다.

재합성 SNR은 −5 ~ 20 dB에서 무작위로 고릅니다.

**학습 설정**
- **손실:** 0.9·크기 MSE + 0.3·위상(IP + GD + IAF anti-wrapping) + 0.1·복소 MSE + 0.1·STFT 일관성 + 0.2·파형 L1 + 0.05·MetricGAN(PESQ 예측 판별기)
- **최적화:** AdamW (β = 0.8 / 0.99), gradient clip 10, fp16 autocast
- 추론(`main.py`)은 학습된 가중치와 **noisy 입력만** 사용합니다.

## 5. 평가

평가 기준은 PESQ-WB(16 kHz, `pesq==0.0.4`)와 SNR = $10\log_{10}\frac{\sum s^2}{\sum (s-\hat s)^2}$의 파일별 단순 평균입니다.

### unseen 평가셋 (일반화 확인)
제공된 validation은 잡음 파형 대부분이 train에도 들어 있어, 처음 보는 잡음에서의 성능을 과대평가합니다.
그래서 [tools/make_unseen_set.py](tools/make_unseen_set.py)로 별도 평가셋을 만들었습니다.
- **음성:** validation 화자 5명의 clean 164개
- **잡음:** 학습에 쓰지 않는 외부 잡음
  - DEMAND 6개 환경: 부엌, 강가, 회의실, 카페, 도로, 지하철 (CC BY 4.0)
  - ESC-50 12개 클래스: 개, 비, 아기 울음, 사이렌, 키보드 등 (CC BY-NC 3.0)
- **SNR:** −5 / 0 / 5 / 10 dB

이 잡음 종류들은 평가 전용이며 학습과 증강에는 쓰지 않습니다.

### 결과

| 방법 | Validation PESQ-WB | Validation SNR (dB) | unseen PESQ-WB | unseen SNR (dB) |
| :--- | ---: | ---: | ---: | ---: |
| Noisy 입력 | 1.395 | 9.63 | 1.283 | 2.56 |
| 과제 예제 CNN (마스크, 111k 파라미터) | 1.692 | 13.06 | – | – |
| 1차 챌린지 제출 (전통 신호처리) | 2.051 | 14.13 | – | – |
| 직접 학습한 TS-Conformer (train만, 11 epoch) | 2.539 | 16.35 | 1.731 | 10.55 |
| MP-SENet 사전학습 VoiceBank+DEMAND | 1.791 | 11.00 | 1.511 | 8.10 |
| MP-SENet 사전학습 DNS (미세조정 전) | 3.176 | 18.23 | 2.622 | 14.95 |
| MP-SENet DNS + 미세조정 epoch 7 | 3.268 | 19.61 | 2.708 | 16.12 |
| **MP-SENet DNS + 미세조정 epoch 20 (제출)** | **3.296** | **19.68** | **2.729** | **16.20** |

- 직접 학습한 모델은 validation에서 높지만 unseen에서는 크게 떨어졌습니다. 주어진 잡음에 과적합된 것입니다.
- 같은 구조라도 학습 데이터가 다양할수록(DNS) 처음 보는 잡음에 강했습니다.
- 미세조정 후 validation과 unseen이 함께 올랐습니다(+0.12 / +0.11). epoch 10~20에서 unseen은 2.69~2.73 사이를 오가며 거의 수렴했습니다.
  - unseen 잡음 18종 중 16종, SNR −5 / 0 / 5 / 10 dB 모두에서 개선됐습니다. 사이렌(−0.06), 나무 문 두드림(−0.01)은 약간 낮아졌습니다.
  - 가장 어려운 잡음은 여전히 비(1.63), 카페(1.84), 청소기(1.87)입니다.
  - 잡음별 결과: [results/ft_dns_v1/](results/ft_dns_v1/)
- 위 점수는 학습한 GPU와 별도로, CPU에서 `evaluate.py`로 다시 계산한 값입니다.

## 6. 폴더 구조

```
main.py               추론: input/ → output/
train.py              학습 / 미세조정 (체크포인트 이어서 학습 지원)
evaluate.py           PESQ-WB·SNR 평가 (개발용)
colab_train.ipynb     Colab GPU 학습 노트북
src/
  mpnet.py            MP-SENet (공식 구현 이식, 제출 모델)
  model.py            TS-Conformer Generator, MetricDiscriminator, 모델 설정
  audio.py            압축 크기·위상 STFT
  data.py             데이터 로딩, 잡음 재합성 증강
  losses.py           위상 손실
  enhance.py          가중치 로드, 추론 (긴 파일은 4초 단위 overlap-add)
tools/
  import_official_mpsenet.py   공식 가중치 변환
  make_unseen_set.py           unseen 평가셋 생성
  prepare_noise.py             학습용 외부 잡음 모음 생성
weights/
  best.pt                      제출 가중치 (미세조정 epoch 20)
  pretrained_mpsenet_dns.pt    미세조정 시작점 (공식 DNS 가중치 변환본)
licenses/
  MP-SENet-LICENSE             공식 MP-SENet 코드·가중치의 MIT 라이선스 원문
results/
  ft_dns_v1/                   미세조정 기록(history.csv), validation·unseen 잡음별 결과
```

학습 데이터, 외부 데이터셋, 원본 녹음은 저장소에 포함하지 않습니다 ([.gitignore](.gitignore)).
