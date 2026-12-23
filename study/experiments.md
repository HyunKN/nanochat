# 실험 기록

## E00 — GPT forward / causal attention

- 상태: 로컬 CPU 검증 완료 (2026-12-23).
- 실행 환경: `uv sync --frozen --extra cpu`, Python 3.10.20, PyTorch 2.9.1+cpu. upstream `uv.lock`을 그대로 사용했다.
- 코드 기준: upstream `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`.
- 모델: 2 layers, 64 embedding dimensions, 2 attention heads, vocab 256.
- 입력 shape: (2, 4). Expected logits shape: (2, 4, 256).
- 결과: logits (2, 4, 256), loss 5.5477. 서로 다른 suffix가 첫 두 token의 logits에 영향을 미치지 않는 조건 통과. Attention output projection을 nonzero로 설정한 뒤에도 prefix 조건을 통과했고, 이전 token이 달라지면 마지막 위치의 logits는 달라졌다.
- 최초 확인은 시스템 Python의 PyTorch 2.11.0+cpu에서 진행했다. 이후 프로젝트가 고정한 2.9.1+cpu 환경에서 기본 검사와 강화한 attention 검사를 다시 통과했다.
- 한계: 초기화된 작은 모델에서의 forward 검증이다. 훈련, GPU 및 생성 품질은 검증하지 않았다.

## E01 — Tokenizer / smoke baseline

- 상태: 미실행
- 프로필: smoke
- 가설: byte-level BPE로 인코딩한 문자열은 정확히 복원되며 언어별 byte/token 비율은 달라질 수 있다.
- 관찰: 동일 문자열의 byte 수, token 수, 복원 결과 및 특수 토큰
- 이후 단계: Pretraining / SFT / RL / evaluation을 동일한 run 폴더에서 진행하고 중간 끊김 후 base checkpoint 재개를 확인한다.
- 노트북 사전 확인 (2026-12-23): JSON 및 Python 구문 검사 통과. CPU의 실제 checkpoint 저장/로드와 완료 표시, 중간 파일 또는 크기 불일치 제외 검사 통과. 실제 Google Drive 동기화와 GPU에서의 학습 중단/재개는 미검증이다.

| 항목 | 결과 |
|---|---|
| GPU 및 precision | 미측정 |
| Source commit / RUN_ID | 미기록 |
| 데이터 shard 및 vocab | 미기록 |
| Base val BPB | 미측정 |
| 학습 tok/s / VRAM / GPU 시간 | 미측정 |
| SFT validation BPB | 미측정 |
| SFT GSM8K subset accuracy | 미측정 |
| RL reward / advantage | 미측정 |
| RL GSM8K subset accuracy | 미측정 |
| 동일 prompt 응답 비교 | 미측정 |
| Pretraining 재시작/재개 | 미검증 |

## 새 실험 양식

- 날짜 / 실험 ID
- 목적과 가설
- 기준 실험 ID와 코드 커밋
- 변경한 변수 (나머지 조건 동일)
- 모델 및 데이터 설정
- 평가 데이터, max new tokens, temperature와 표본 수
- 실제 로그 또는 체크포인트 경로
- 결과와 해석
- 실패하거나 확인하지 못한 항목

