# 계층적 샘플링 기반 다국어·다도메인 의도 분류 실험 코드

한국어(13개 도메인)와 영어 의도 분류 데이터를 하나의 라벨 공간으로 합쳐 학습할 때 생기는 언어·도메인 간 불균형을 **언어 → 도메인 순서의 계층적 샘플링(Hier)** 으로 완화하는 실험 코드입니다.

## 방법

학습 샘플의 추출 확률을 그룹 단위로 조정합니다. `α`는 원본 분포(0)와 목표 분포(1) 사이의 균형 강도입니다.

| 방법 | 설명 |
|:---|:---|
| None | 보정 없음 |
| Lang | 언어(한국어/영어)만 균형 |
| CWL | 샘플링 없이 클래스 역빈도 가중 손실 적용 |
| Hier | 언어를 1:1로 맞춘 뒤 언어 내 도메인을 균형, `P(l,d) = (1/|L|)·(1/|D_l|)` |

그룹 확률은 `target(g)^α · orig(g)^(1-α)`를 정규화해 구하고, 그룹 안에서는 균등 추출합니다. 구현은 `train_intent_sampling.py`의 `sample_weights`에 있습니다.

## 데이터

| 데이터 | 언어 | 클래스 | Train | Valid | Test | 불균형 |
|:---|:---|--:|--:|--:|--:|--:|
| KO (AI Hub, 13개 도메인) | 한국어 | 36 | 30,620 | 3,827 | 3,828 | 99배 |
| BANKING77 | 영어 | 77 | 8,993 | 1,000 | 3,076 | 5배 |
| CLINC150 | 영어 | 150 | 15,000 | 3,000 | 4,500 | 1배 |

실험은 KO+BANKING77(113클래스), KO+CLINC150(186클래스) 두 조합으로 진행했습니다.

**데이터는 저장소에 포함하지 않았습니다.** 한국어 데이터는 AI Hub에서 직접 받아 `aihub_korean/`에 엑셀 13개를 넣어야 하며, 영어 데이터는 스크립트가 Hugging Face에서 내려받습니다.

## 실행

Python 3.12와 CUDA GPU 환경에서 사용했습니다. `requirements.txt`는 공개 시점의 작업 환경 기준입니다. CUDA용 PyTorch는 환경에 맞게 설치하세요.

```bash
pip install -r requirements.txt
```

모든 명령은 저장소 루트에서 실행합니다.

### 1. 데이터 준비

```bash
python merge_all_domain.py
python finalize_korean_dataset.py
python prepare_banking77.py
python prepare_clinc150.py
python build_unified_dataset.py
python build_unified_generic.py clinc unified_kc
```

### 2. 학습

```bash
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 0.7 --seed 42
```

실험 전체는 아래 배치 파일(Windows)로 실행합니다.

| 파일 | 내용 |
|:---|:---|
| `run_alpha.bat` | XLM-R α 탐색 (KO+BANKING77) |
| `run_main_sampling.bat` | KO+BANKING77 본 실험 |
| `run_clinc_sampling.bat` | KO+CLINC150 본 실험 |
| `run_cwl.bat`, `run_cwl_mdeberta.bat` | CWL 비교 실험 |

배치 파일에 없는 다음 두 실험을 추가로 실행해야 `results/summary_sampling.csv`의 99개 실험이 모두 갖춰집니다.

```bash
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling hier --alpha 1.0 --seed 42
python train_intent_sampling.py --data unified --model xlm-roberta-base --batch 8 --accum 4 --sampling none --loss cwl --seed 42
```

### 3. 분석

```bash
python make_tables_v2.py
python reevaluate_predictions.py
python analyze_reeval.py
python run_stats_v2.py
python make_all_figures.py
```

`make_tables_v2.py`는 포함된 `results/summary_sampling.csv`만으로 바로 실행됩니다. `reevaluate_predictions.py`, `analyze_reeval.py`, `run_stats_v2.py`는 학습 체크포인트나 예측 결과, 데이터가 필요하고, `make_all_figures.py`의 도메인별 그림은 학습 때 저장되는 JSON이 필요합니다.

## 결과

XLM-R, InfoXLM, mDeBERTa 3개 모델과 시드 42, 43, 44의 macro-F1(%) 평균±표준편차입니다. `Worst`는 도메인별 최저 macro-F1, `Gap`은 도메인 간 최고와 최저의 차이입니다.

![방법별 성능 비교](figures_v2/fig4_method_bars.png)

**KO+BANKING77**

| 방법 | 한국어 | 영어 | 전체 | Worst | Gap |
|:---|--:|--:|--:|--:|--:|
| None | 68.0±0.9 | 77.1±2.6 | 74.6±2.5 | 30.7±4.6 | 51.2±10.0 |
| Lang | 62.8±1.9 | 91.7±0.8 | 82.7±0.9 | 27.3±3.0 | 65.5±4.3 |
| CWL | 63.7±1.9 | 91.7±0.7 | 83.0±0.9 | 30.0±3.0 | 62.6±3.6 |
| Hier (α=0.5) | 66.7±1.2 | 89.1±1.6 | 82.2±1.4 | 35.1±2.6 | 57.7±6.0 |
| Hier (α=0.7) | 65.8±1.4 | 90.6±1.2 | 82.8±1.0 | 35.3±2.4 | 58.7±3.8 |

**KO+CLINC150**

| 방법 | 한국어 | 영어 | 전체 | Worst | Gap |
|:---|--:|--:|--:|--:|--:|
| None | 67.8±1.3 | 90.8±1.2 | 86.6±1.1 | 30.7±3.9 | 63.1±4.6 |
| Lang | 64.4±1.6 | 94.3±0.4 | 88.6±0.5 | 28.0±4.1 | 67.6±5.3 |
| CWL | 62.3±1.8 | 95.2±0.3 | 88.9±0.5 | 27.5±2.1 | 67.7±2.0 |
| Hier (α=0.5) | 66.8±1.2 | 93.6±0.9 | 88.5±0.9 | 34.3±3.0 | 60.4±3.2 |
| Hier (α=0.7) | 66.2±1.1 | 94.4±0.7 | 89.0±0.6 | 36.0±2.0 | 58.4±2.0 |

- Hier(α=0.7)는 None보다 영어 F1이 13.6점(BANKING77), 3.6점(CLINC150) 높고, Lang보다 한국어 F1이 3.0점, 1.8점 높습니다.
- 그 대가로 None보다 한국어 F1이 2.2점, 1.7점 낮습니다.
- 최저 그룹 지표는 정의에 민감합니다. 도메인의 정답 라벨로만 평균하고 소규모 도메인을 제외하면 None 대비 개선은 유의하지 않습니다(`results/reeval/analysis/stats_v2.md`의 `worst_rest_large`).

## 구성

| 경로 | 내용 |
|:---|:---|
| `merge_all_domain.py`, `finalize_korean_dataset.py` | 한국어 데이터 통합, 의도 라벨 정리, 8:1:1 분할 |
| `prepare_banking77.py`, `prepare_clinc150.py` | 영어 데이터 준비 |
| `build_unified_dataset.py`, `build_unified_generic.py` | 두 데이터를 하나의 라벨 공간으로 통합 |
| `train_intent_sampling.py` | 학습과 평가 |
| `reevaluate_predictions.py`, `analyze_reeval.py`, `run_stats_v2.py` | 체크포인트 재평가, 분석, 통계 검정 |
| `make_tables_v2.py`, `make_all_figures.py` | 표와 그림 생성 |
| `results/`, `tables_v2/`, `figures_v2/` | 실험 요약, 분석 결과, 최종 표와 그림 |
