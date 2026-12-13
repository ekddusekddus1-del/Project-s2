# 2026 신호 및 시스템 2차 챌린지: 딥러닝 기반 음성 잡음 제거

- **팀명:** 늙크크
- **제출 회차:** 2차
- **제출 버전:** 런어스 제출 글에 적은 커밋 해시

단일 채널 16 kHz 음성 향상 시스템입니다. 네 모델의 출력 파형을 가중 평균하는 앙상블입니다.

| 비중 | 모델 | 학습 |
| ---: | :--- | :--- |
| 0.4 | **TF-Locoformer 미세조정** | MERL의 DNS Challenge 사전학습 가중치에서 출발해 챌린지 데이터와 외부 잡음으로 직접 미세조정 (4절) |
| 0.3 | TF-Locoformer 원본 | 위와 같은 사전학습 가중치를 추가 학습 없이 사용 (5절) |
| 0.2 | **MP-SENet 미세조정** | 공식 DNS 사전학습 가중치에서 출발해 직접 두 번 미세조정 (4절) |
| 0.1 | MossFormer2_SE_48K | 공개 사전학습 가중치를 추가 학습 없이 사용 (5절) |

처음 보는 잡음에 대한 일반화를 별도의 unseen 평가셋(6절)으로 확인하고, 미세조정 가중치와 앙상블 조합·비중을 모두 그 점수로 골랐습니다.

| 제출 | Validation PESQ-WB | Validation SNR | unseen PESQ-WB | unseen SNR |
| :--- | ---: | ---: | ---: | ---: |
| **2차: 4-모델 앙상블 (`python main.py` 기본값)** | **3.461** | 21.11 dB | **2.941** | 17.49 dB |
| 1차: MP-SENet 미세조정 단독 | 3.296 | 19.68 dB | 2.729 | 16.20 dB |

1차 제출(MP-SENet 단독)의 숨겨진 테스트 점수는 PESQ-WB 2.913이었습니다.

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
| scipy | 1.18.1 | 리샘플링 (MossFormer2 48 kHz 처리, 16 kHz가 아닌 입력) |
| soundfile | 0.14.0 | WAV 읽기/쓰기 |
| onnxruntime | 1.32.0 | ZipEnhancer (ONNX, 선택 멤버) |
| einops, rotary-embedding-torch, packaging | 0.8.2, 0.9.2, 26.4 | TF-Locoformer (rotary 위치 인코딩), MossFormer2 모델 코드 |
| pesq, pandas | 0.0.4, 3.1.1 | 평가와 학습 기록 (추론에는 불필요) |

## 2. 추론 (제출 실행 방법)

저장소 루트에 `input/` 폴더를 만들고 테스트 WAV를 넣은 뒤 실행합니다.

```bash
python main.py                                         # ./input -> ./output, 4-모델 앙상블 (제출 설정)
python main.py --input <입력 폴더> --output <출력 폴더>    # 폴더 직접 지정
python main.py --device cpu                            # GPU가 있어도 CPU 사용
python main.py --ensemble ours=1                       # MP-SENet 미세조정 단독 (빠름)
```

- `input/`의 모든 `.wav`를 처리해 `output/`에 **같은 파일명**으로 저장합니다.
- 출력은 입력과 같은 샘플링 주파수, 채널 수, 샘플 수, 샘플 형식(예: PCM_16)을 유지합니다. 16 kHz가 아닌 입력은 16 kHz로 바꿔 처리한 뒤 원래 주파수로 되돌립니다.
- 가중치는 모두 저장소의 [weights/](weights/) 폴더에서 상대 경로로 읽습니다. 개인 PC 절대 경로를 수정할 곳은 없고, 추론 중에 추가로 다운로드하는 파일도 없습니다.
  - MossFormer2_SE_48K 가중치(221 MB)는 GitHub 파일 크기 제한(100 MB) 때문에 `mossformer2_se_48k.part1~4.pt`로 나눠 두었고, 실행 시 합쳐 읽습니다. Git LFS는 쓰지 않으므로 일반 `git clone`으로 모두 받아집니다.
- 처리 시간: 3초 파일당 CPU에서 약 30초입니다(4코어 노트북에서 측정). **483개면 약 4시간**이 걸립니다. GPU가 있으면 네 모델 모두 자동으로 GPU를 사용합니다. 긴 파일은 모델마다 겹치는 구간으로 나눠 처리해 이어 붙입니다.
- `output/`에는 입력 WAV 하나당 같은 이름의 WAV 하나만 만들고, 다른 파일은 쓰지 않습니다.

## 3. 모델

### TF-Locoformer (비중 0.3 + 0.4)
```
noisy ─► x / std(x) ─► STFT (Hann 256, hop 128) ─► 복소 스펙트럼 (실수·허수 2채널, T × 129)
      ─► Conv2d 임베딩 (128채널)
      ─► TF-Locoformer 블록 × 6
           주파수축: RMSGroupNorm ─► SwiGLU Conv-FFN ─► Multi-head self-attention (RoPE) ─► SwiGLU Conv-FFN
           시간축:   (같은 구조)
      ─► ConvTranspose2d ─► 복소 스펙트럼 ─► iSTFT ─► × std(x) × 1.5 ─► enhanced
```

| 항목 | 내용 |
| :--- | :--- |
| 파라미터 | 14.97M (가중치 파일 60 MB) |
| 구현 | [src/tflocoformer/separator.py](src/tflocoformer/separator.py): MERL 공식 코드를 **수정 없이** 복사. [src/tflocoformer/model.py](src/tflocoformer/model.py): ESPnet 레시피의 전처리·후처리와 학습용 인터페이스 |
| 출력 이득 1.5 | 공식 DNS 가중치의 출력은 우리 데이터에서 일관되게 작게 나옵니다(파일별 최적 이득의 중앙값 1.525). 그래서 고정 이득 1.5를 곱하고, 미세조정도 이 이득을 포함한 상태에서 했습니다 |
| 참고 문헌 | Saijo et al., *TF-Locoformer: Transformer with Local Modeling by Convolution for Speech Separation and Enhancement* (IWAENC 2024) |

### MP-SENet (비중 0.2)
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

| 모델 | 출처·버전 | 라이선스 | 변환 | 저장소 안 위치 |
| :--- | :--- | :--- | :--- | :--- |
| MP-SENet DNS | 공식 저장소 <https://github.com/yxlu-0102/MP-SENet>의 `best_ckpt/g_best_dns`, 커밋 `89932cfe90d1dacb8e170e4a331d762462c21792` (2025-05-19) | MIT, Copyright (c) 2023 Yexin Lu ([licenses/MP-SENet-LICENSE](licenses/MP-SENet-LICENSE)) | [tools/import_official_mpsenet.py](tools/import_official_mpsenet.py) | [weights/pretrained_mpsenet_dns.pt](weights/pretrained_mpsenet_dns.pt) |
| TF-Locoformer DNS | MERL 공식 저장소 <https://github.com/merlresearch/tf-locoformer>, 커밋 `7a615460d347ff7334a13dbb831d16280da72cdc`, `egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth` (DNS Challenge Interspeech 2020, 16 kHz) | Apache-2.0 ([licenses/TF-Locoformer-LICENSE-Apache-2.0](licenses/TF-Locoformer-LICENSE-Apache-2.0)) | [tools/import_tflocoformer.py](tools/import_tflocoformer.py) (ESPnet `separator.*` 가중치만 꺼냄, 값은 그대로) | [weights/pretrained_tflocoformer.pt](weights/pretrained_tflocoformer.pt) |

두 가중치 모두 저자들이 DNS Challenge 데이터로 학습한 것이고, 우리는 이를 시작점으로 아래처럼 미세조정했습니다.

### 외부 데이터
외부 데이터는 **학습용 잡음**과 **가중치 선택용 unseen 평가셋**에만 썼습니다. 둘은 잡음 종류가 겹치지 않게 나눴습니다. 음성은 모두 챌린지 데이터만 썼고, 챌린지 validation은 학습에 쓰지 않았습니다.

| 데이터셋 | 출처·버전 | 사용 범위 | 학습에 사용 | 평가(unseen)에만 사용 |
| :--- | :--- | :--- | :--- | :--- |
| DEMAND (CC BY 4.0) | Zenodo record 1227121, `*_16k.zip` | 17개 환경의 1번 채널(`ch01.wav`), 환경 단위로 나눔 | 11개: DLIVING, DWASHING, NFIELD, NPARK, OHALLWAY, OOFFICE, PRESTO, PSTATION, SPSQUARE, TBUS, TCAR | 6개: DKITCHEN, NRIVER, OMEETING, PCAFETER, STRAFFIC, TMETRO |
| ESC-50 (CC BY-NC 3.0) | GitHub `karolpiczak/ESC-50` master (2026-11-25 받음), 44.1 → 16 kHz | 50개 클래스 2000개 클립 전체, 클래스 단위로 나눔 | 나머지 38개 클래스 | 12개: dog, rain, crying_baby, door_wood_knock, helicopter, chainsaw, siren, keyboard_typing, vacuum_cleaner, church_bells, clapping, engine |
| FSD50K v1.0 (클립별 CC0 / CC BY / CC BY-NC / Sampling+) | Zenodo record 4060432의 Hugging Face 사본 `Fhrozen/FSD50k` (커밋 `ccf1acaf`), eval 분할, 44.1 → 16 kHz | unseen 평가 잡음과 같은 종류의 라벨, 사람 음성·노래 라벨이 **하나라도** 붙은 클립은 뺌. 30초까지 자르고 1초 미만·무음 클립 제외 | 5,275개 클립, 838분 (2차 미세조정에만 사용) | – |

나누는 목록은 [tools/make_unseen_set.py](tools/make_unseen_set.py)의 `HELDOUT_DEMAND`, `HELDOUT_ESC`와 [tools/prepare_noise.py](tools/prepare_noise.py)의 `FSD_EXCLUDE`에 있고, `prepare_noise.py`가 학습 잡음에서 이 목록을 빼는지 확인합니다.

### 학습 샘플 구성 (데이터 증강)
학습 샘플은 매번 원래 train 쌍이거나, 같은 음성 구간에 다른 잡음을 다시 섞은 것입니다. 재합성 SNR은 −5 ~ 20 dB에서 무작위로 고릅니다.
- **챌린지 train 잡음 재합성:** 데이터가 `noisy = clean + noise` 형태의 가산 혼합이라, 학습 중 메모리에서 `noise = noisy − clean`을 구해 다른 파일의 음성과 섞습니다. 분리한 잡음 파형은 파일로 저장하거나 제출하지 않고, 추론에도 쓰지 않습니다.
- **외부 잡음 재합성:** 위 표의 학습용 잡음.
- **2차 미세조정에서 추가한 증강** ([src/data.py](src/data.py)):
  - 합성 babble: 다른 train 화자 3~7명의 clean 구간을 더한 소리 (`--babble-prob`)
  - 잡음 겹치기: 두 잡음원을 −10 ~ +5 dB 상대 크기로 더함 (`--mix2-prob`)
  - 외부 잡음 모음 여러 개를 같은 비율로 뽑음 (`--ext-noise train_noise.npz fsd50k_eval_noise.npz`)

### 학습 설정 (공통)
- **손실:** 0.9·크기 MSE + 0.3·위상(IP + GD + IAF anti-wrapping) + 0.1·복소 MSE + 0.1·STFT 일관성 + 0.2·파형 L1 + 0.05·MetricGAN(PESQ 예측 판별기)
  - TF-Locoformer도 같은 손실로 학습했습니다. [src/tflocoformer/model.py](src/tflocoformer/model.py)가 MP-SENet과 같은 입출력(압축 크기·위상)으로 감싸 주고, 내부에서 파형으로 바꿔 TF-Locoformer를 거칩니다.
- **최적화:** AdamW (β = 0.8 / 0.99), fp16 autocast, batch 4 / 2초 무작위 crop (epoch당 324 step), seed 1234
- **선택 기준:** 매 epoch unseen PESQ-WB가 가장 높은 가중치 (학습 전 epoch 0 점수도 후보에 포함)
- 모두 Colab GPU(T4)에서 학습했습니다. 추론(`main.py`)은 학습된 가중치와 **noisy 입력만** 사용합니다.

### 미세조정 기록

| 실험 | 시작점 | 학습률 (epoch마다 ×0.95) | 증강 | epoch | 선택 | Val / unseen PESQ-WB | 기록 |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| MP-SENet 1차 (1차 제출) | MP-SENet DNS | 1e-4, clip 10 | 재합성 75% (외부 60%) | 20 | epoch 20 | 3.176 / 2.622 → 3.296 / 2.729 | [results/ft_dns_v1/](results/ft_dns_v1/) |
| **MP-SENet 2차 (`weights/best.pt`)** | MP-SENet 1차 epoch 20 | 5e-5, clip 10 | 재합성 80% (외부 60%, babble 15%, 겹치기 30%), FSD50K 추가 | 20 | epoch 17 | 3.296 / 2.729 → **3.302 / 2.745** | [results/ft_v2_mpsenet/](results/ft_v2_mpsenet/history.csv) |
| **TF-Locoformer (`weights/tflocoformer_ft.pt`)** | TF-Locoformer DNS | 5e-5, clip 5 | MP-SENet 2차와 같음 | 20 | epoch 13 | 3.297 / 2.779 → **3.393 / 2.882** | [results/ft_v2_tfloco/](results/ft_v2_tfloco/history.csv) |
| ZipEnhancer (사용 안 함) | ZipEnhancer (ModelScope) | 1e-4, clip 10, batch 2 | MP-SENet 2차와 같음 | 15 | epoch 3 | 3.080 / 2.599 → 3.267 / 2.681 | [results/ft_v2_zip/](results/ft_v2_zip/history.csv) |

```bash
# 외부 잡음과 unseen 평가셋 준비 (DEMAND 16 kHz, ESC-50, FSD50K 원본이 필요)
python tools/make_unseen_set.py --data <데이터 폴더> --demand <DEMAND> --esc <ESC-50-master> --out <eval 폴더>
python tools/prepare_noise.py --demand <DEMAND> --esc <ESC-50-master> --out train_noise.npz
python tools/prepare_noise.py --fsd <FSD50K> --fsd-split eval --out fsd50k_eval_noise.npz

# TF-Locoformer 미세조정 (colab_train_c.ipynb)
python train.py --data <train/과 validation/이 있는 폴더> --out runs/ft_v2_tfloco \
    --init weights/pretrained_tflocoformer.pt --ext-noise train_noise.npz fsd50k_eval_noise.npz \
    --unseen-data <eval 폴더> --lr 5e-5 --lr-decay 0.95 --grad-clip 5 --remix-prob 0.8 --ext-prob 0.6 \
    --babble-prob 0.15 --mix2-prob 0.3 --epochs 20

# MP-SENet 2차 미세조정 (colab_train.ipynb): 1차 미세조정 가중치에서 시작, 같은 증강
python train.py ... --init <1차 미세조정 best.pt> --lr 5e-5 --lr-decay 0.95 --remix-prob 0.8 --ext-prob 0.6 \
    --babble-prob 0.15 --mix2-prob 0.3 --epochs 20
```

- **TF-Locoformer:** 2초 샘플 하나가 역전파용 활성값을 약 8 GB(fp32) 잡아 T4에 들어가지 않았습니다. 블록마다 gradient checkpointing을 써서 0.13 GB로 줄였습니다(기울기는 그대로). epoch당 약 23분(학습 19분 + 평가 3.5분)입니다. unseen은 epoch 8 이후 2.86~2.88에서 수렴했습니다.
- **MP-SENet 2차:** 새 증강으로 이어서 학습했지만 오른 폭은 작았습니다(unseen +0.016). 이 구조는 거의 한계에 도달한 것으로 봅니다.
- **ZipEnhancer:** epoch 3까지는 올랐지만 epoch 6에서 fp16 넘침으로 건너뛴 step이 몰리면서(13회) 손실이 커진 뒤 회복하지 못했습니다. epoch 3 가중치도 앙상블에서는 원본 ZipEnhancer보다 못해(5절) 쓰지 않았습니다. 학습 코드는 [src/zipenhancer/](src/zipenhancer/)와 [colab_train_b.ipynb](colab_train_b.ipynb)에 남겨 두었습니다.

## 5. 앙상블

### 멤버

| 이름 | 모델 | 출처·버전 | 라이선스 | 저장소 안 위치 |
| :--- | :--- | :--- | :--- | :--- |
| ours | MP-SENet 미세조정 (4절) | 이 저장소 | – | [weights/best.pt](weights/best.pt) |
| tl | TF-Locoformer DNS 원본 | 4절 표 | Apache-2.0 | [weights/pretrained_tflocoformer.pt](weights/pretrained_tflocoformer.pt), [src/tflocoformer/](src/tflocoformer/) |
| tlft | TF-Locoformer 미세조정 (4절) | 이 저장소 | Apache-2.0 (원 모델) | [weights/tflocoformer_ft.pt](weights/tflocoformer_ft.pt) |
| mf2 | MossFormer2_SE_48K, 55.3M (48 kHz 모델) | Hugging Face `alibabasglab/MossFormer2_SE_48K` (커밋 `eff8c979`), 코드 ClearerVoice-Studio 커밋 `6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61` | Apache-2.0 ([licenses/ClearerVoice-Studio-LICENSE](licenses/ClearerVoice-Studio-LICENSE)) | `weights/mossformer2_se_48k.part1~4.pt`, [src/clearvoice/](src/clearvoice/) |
| zip (선택) | ZipEnhancer, 2.0M | ModelScope `iic/speech_zipenhancer_ans_multiloss_16k_base`의 `onnx_model.onnx` (2026-12-01 받음) | Apache-2.0 ([licenses/ZipEnhancer-LICENSE-Apache-2.0](licenses/ZipEnhancer-LICENSE-Apache-2.0)) | [weights/zipenhancer.onnx](weights/zipenhancer.onnx) |
| mossgan (선택) | MossFormerGAN_SE_16K, 3.1M | Hugging Face `alibabasglab/MossFormerGAN_SE_16K` (커밋 `dcb1b20e`), 코드는 위와 같은 ClearerVoice 커밋 | Apache-2.0 (위와 같음) | [weights/mossformergan_se_16k.pt](weights/mossformergan_se_16k.pt) |

- 외부 모델의 공식 전처리·후처리는 [src/ensemble.py](src/ensemble.py)에 다시 구현했고(torchaudio, librosa 불필요), 모델 코드는 원본을 그대로 가져왔습니다. 원본 처리 코드와 출력이 같은지 확인했습니다(MossFormer2는 리샘플러만 librosa → scipy로 바뀌어 단독 점수가 약간 다름: unseen 2.173 → 2.191).
- 가져온 모델 코드에서 바꾼 것: `__init__.py` 추가, 쓰지 않는 `torchinfo` import 한 줄 삭제([src/clearvoice/__init__.py](src/clearvoice/__init__.py)), ZipEnhancer 학습용으로 `ActivationDropoutAndLinear.forward`의 학습 경로 구현([src/zipenhancer/__init__.py](src/zipenhancer/__init__.py)). TF-Locoformer 코드는 바꾸지 않았습니다.

### 조합과 비중 결정
후보 7개(아래 표)의 127개 조합을 모두 같은 비중으로 평가하고, 조합 크기(2~5개)마다 상위 조합은 비중을 0.1 단위로 모두 바꿔 가며 unseen에서 평가했습니다. validation은 고르는 데 쓰지 않고 확인에만 썼습니다.
`python tools/ensemble_search.py --per-size 2:5,3:4,4:2,5:1 --rank unseen ...` (결과 [results/ensemble/search.csv](results/ensemble/search.csv), 후보 점수 [results/ensemble/members.csv](results/ensemble/members.csv))

| 크기 | 가장 좋은 조합 (unseen 기준) | 비중 | unseen | Validation |
| ---: | :--- | :--- | ---: | ---: |
| 1 | tlft | – | 2.882 | 3.393 |
| 2 | tl + tlft | 0.4 / 0.6 | 2.919 | 3.431 |
| 3 | ours + tl + tlft | 0.3 / 0.3 / 0.4 | 2.935 | 3.454 |
| **4** | **ours + tl + tlft + mf2** | **0.2 / 0.3 / 0.4 / 0.1** | **2.944** | **3.461** |
| 5 | ours + tl + tlft + zip + mf2 | 0.1 / 0.3 / 0.4 / 0.1 / 0.1 | 2.946 | 3.464 |

(위 표는 탐색에 쓴 원본 MossFormer2 출력 기준입니다. 저장소의 MossFormer2로 계산한 최종 점수는 맨 위 표와 6절에 있습니다.)

- **4개 조합을 택했습니다.** 5개 조합과의 차이(+0.0015)는 164개 파일의 오차 범위 안이라 모델을 더 넣을 이유가 없다고 봤습니다. 비중은 unseen으로 골랐지만, 고를 때 쓰지 않은 validation에서도 크기가 커질수록 함께 올랐습니다.
- **원본과 미세조정 TF-Locoformer는 서로 보완합니다.** 둘을 섞으면(2.919) 미세조정 단독(2.882)보다 높습니다. 같은 학습의 다른 epoch(13과 20)를 섞으면 오히려 낮아져(2.879), 이 효과는 학습 데이터가 다른 데서 온다고 봅니다.
- **쓰지 않은 후보**
  - ZipEnhancer 미세조정: 단독은 원본보다 높지만 앙상블에서는 원본보다 낮습니다(4개 조합에서 2.912 vs 2.930).
  - MP-SENet DNS 원본: ours 자리에 넣으면 거의 같고(2.935), 둘 다 넣으면 낮아집니다.
  - 6~7개를 모두 섞으면 2.86~2.91로 낮아집니다.
  - 그 밖에 1차 탐색에서 FRCRN_SE_16K, DeepFilterNet3(어떤 조합에 넣어도 하락), TF-GridNet(파일당 55초), MossFormerGAN(파일당 30초에 +0.01 미만)을 제외했습니다.
- 앙상블은 1차 제출 모델보다 unseen +0.211(파일을 다시 뽑는 bootstrap 5000회의 95% 범위 +0.18 ~ +0.24), validation +0.165(+0.14 ~ +0.19)이고, 잡음 종류별로는 unseen 18종과 validation 23종 **모두**에서 높았습니다.

## 6. 평가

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

**주의:** 사전학습에 쓰인 DNS Challenge 잡음에는 DEMAND와 Freesound 녹음이 들어 있어, 사전학습 모델이 unseen 잡음 일부를 이미 들었을 수 있습니다. 그래서 잡음 출처별로도 나눠 봤습니다. 앙상블은 DNS에 없는 validation 잡음(NOISEX-92, Nonspeech)에서도 1차 제출보다 높았습니다.

| 잡음 출처 | 파일 | 1차 제출 | 2차 앙상블 |
| :--- | ---: | ---: | ---: |
| unseen · DEMAND 6개 환경 (DNS 잡음과 겹칠 수 있음) | 82 | 2.607 | 2.804 |
| unseen · ESC-50 12개 클래스 (Freesound 출처) | 82 | 2.852 | 3.077 |
| validation · NOISEX-92 (DNS에 없음) | 52 | 2.911 | 3.046 |
| validation · Nonspeech (DNS에 없음) | 112 | 3.474 | 3.653 |

### 결과

| 방법 | Validation PESQ-WB | unseen PESQ-WB |
| :--- | ---: | ---: |
| Noisy 입력 | 1.395 | 1.283 |
| 과제 예제 CNN (마스크, 111k 파라미터) | 1.692 | – |
| 1차 챌린지 제출 (전통 신호처리) | 2.051 | – |
| 직접 학습한 TS-Conformer (train만, 11 epoch) | 2.539 | 1.731 |
| MP-SENet 사전학습 VoiceBank+DEMAND | 1.791 | 1.511 |
| MP-SENet 사전학습 DNS (미세조정 전) | 3.176 | 2.622 |
| MP-SENet DNS + 1차 미세조정 epoch 20 (1차 제출) | 3.296 | 2.729 |
| MP-SENet DNS + 2차 미세조정 epoch 17 (ours) | 3.302 | 2.745 |
| TF-Locoformer DNS (미세조정 전, tl) | 3.297 | 2.779 |
| TF-Locoformer DNS + 미세조정 epoch 13 (tlft) | 3.393 | 2.882 |
| 1차 탐색 앙상블 (MP-SENet + ZipEnhancer + MossFormerGAN + MossFormer2) | 3.358 | 2.805 |
| **4-모델 앙상블 (2차 제출)** | **3.461** | **2.941** |

- 직접 학습한 모델은 validation에서 높지만 unseen에서는 크게 떨어졌습니다. 주어진 잡음에 과적합된 것입니다.
- 같은 구조라도 학습 데이터가 다양할수록(DNS) 처음 보는 잡음에 강했습니다. TF-Locoformer는 미세조정 없이도 우리가 미세조정한 MP-SENet과 validation이 같았습니다.
- 가장 어려운 잡음(앙상블 기준): unseen에서 비(1.74), 청소기(1.95), 카페(2.11), validation에서 광대역 잡음(2.69), HF 무선 채널(2.72), 구축함 엔진(2.98)
- 잡음별 결과: [results/ensemble/](results/ensemble/) (`eval_unseen/`, `eval_val/`)
- 위 점수는 CPU에서 다시 계산한 값입니다. 앙상블 점수는 `python main.py`로 만든 출력과 같음을 41개 파일로 확인했습니다(41개 평균 2.9572 vs 2.9572, 파일별 차이 최대 0.0013. 처리 시간 41개 1223초).

## 7. 폴더 구조

```
main.py               추론: input/ → output/ (4-모델 앙상블)
train.py              학습 / 미세조정 (체크포인트 이어서 학습 지원)
evaluate.py           PESQ-WB·SNR 평가 (개발용)
colab_train.ipynb     Colab 학습 노트북: MP-SENet 2차 미세조정
colab_train_c.ipynb   Colab 학습 노트북: TF-Locoformer 미세조정
colab_train_b.ipynb   Colab 학습 노트북: ZipEnhancer 미세조정 (사용 안 함)
src/
  mpnet.py            MP-SENet (공식 구현 이식)
  tflocoformer/       TF-Locoformer (MERL 코드 그대로 + 전처리·후처리, 학습용 인터페이스)
  zipenhancer/        ZipEnhancer PyTorch 코드 (학습용, ModelScope)
  model.py            TS-Conformer Generator, MetricDiscriminator, 모델 설정과 생성
  audio.py            압축 크기·위상 STFT
  data.py             데이터 로딩, 잡음 재합성 증강 (babble, 잡음 겹치기)
  losses.py           위상 손실
  enhance.py          가중치 로드, 추론 (긴 파일은 4초 단위 overlap-add)
  ensemble.py         앙상블: 외부 모델의 전처리·후처리 재구현, 가중 평균
  clearvoice/         MossFormerGAN / MossFormer2 모델 코드 (ClearerVoice-Studio, Apache-2.0)
tools/
  import_official_mpsenet.py   공식 MP-SENet 가중치 변환
  import_tflocoformer.py       MERL TF-Locoformer 가중치 변환
  import_zipenhancer.py        ModelScope ZipEnhancer 가중치 변환 (학습용)
  make_unseen_set.py           unseen 평가셋 생성
  prepare_noise.py             학습용 외부 잡음 모음 생성 (DEMAND, ESC-50, FSD50K)
  ensemble_search.py           앙상블 조합·비중 탐색
weights/
  best.pt                      MP-SENet 2차 미세조정 epoch 17 (ours; 1차 제출 가중치는 커밋 bc93136)
  tflocoformer_ft.pt           TF-Locoformer 미세조정 epoch 13 (tlft)
  pretrained_tflocoformer.pt   TF-Locoformer DNS (tl, 미세조정 시작점)
  pretrained_mpsenet_dns.pt    MP-SENet DNS (1차 미세조정 시작점)
  mossformer2_se_48k.part*.pt  MossFormer2_SE_48K (ClearerVoice, 100 MB 제한 때문에 4개로 나눔)
  zipenhancer.onnx             ZipEnhancer (선택 멤버)
  mossformergan_se_16k.pt      MossFormerGAN_SE_16K (선택 멤버)
licenses/
  MP-SENet-LICENSE                 MP-SENet 코드·가중치의 MIT 라이선스 원문
  TF-Locoformer-LICENSE-Apache-2.0 TF-Locoformer 코드·가중치의 Apache-2.0 원문
  ClearerVoice-Studio-LICENSE      MossFormerGAN / MossFormer2 코드·가중치의 Apache-2.0 원문
  ZipEnhancer-LICENSE-Apache-2.0   ZipEnhancer 코드·가중치의 Apache-2.0 원문
results/
  ft_dns_v1/                   MP-SENet 1차 미세조정 기록, validation·unseen 잡음별 결과
  ft_v2_mpsenet/, ft_v2_tfloco/, ft_v2_zip/   2차 미세조정 기록 (history.csv)
  ensemble/                    후보 모델 점수, 조합 탐색 결과, 최종 앙상블의 잡음별 결과
```

학습 데이터, 외부 데이터셋, 원본 녹음은 저장소에 포함하지 않습니다 ([.gitignore](.gitignore)).
