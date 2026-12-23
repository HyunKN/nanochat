# nanochat 따라 하기 + CME295 복습

[karpathy/nanochat](https://github.com/karpathy/nanochat)을 저자가 README에서 권하는 방식으로 진행하는 개인 학습 프로젝트다. 단계마다 Stanford CME295에서 배운 개념 중 관련된 내용을 짧게 적어 두고 복습한다.

- 기준 코드는 [karpathy/nanochat](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd)의 2026-07-03 커밋이다.
- 복습 메모의 강의 번호는 [CME295 Autumn 2026 강의 목록](https://cme295.stanford.edu/syllabus/) 기준이다.
- 학습 데이터, 토크나이저, 체크포인트, 로그는 [Google Drive의 nano-chat 폴더](https://drive.google.com/drive/folders/1m4cbxSK2Ij_VNOa0VLhsmv62fWmTcHDj)에 저장한다.

## 저자가 권하는 진행 방식

저자 [README](../README.md)에 나온 내용을 정리했다.

1. **[runs/speedrun.sh](../runs/speedrun.sh)로 전체 흐름을 익힌다.** 이 파일 하나에 토크나이저부터 채팅까지 기준 파이프라인이 순서대로 들어 있다. 원래는 8×H100용이지만 GPU 1장에서도 `torchrun` 없이 실행하면 gradient accumulation으로 거의 같은 결과가 나온다. VRAM이 80GB보다 작으면 `--device-batch-size`를 줄인다.
2. **작게 먼저 돌린다.** [runs/runcpu.sh](../runs/runcpu.sh)는 depth 6 모델로 전체 과정을 짧게 실행하는 예제다.
3. **모델 크기는 `--depth` 하나로 정한다.** 너비, head 수, 학습률, 학습 길이는 depth에서 자동으로 계산된다.
4. **바꾸고 다시 돌려 비교한다.** 저자는 d12(GPT-1 크기)를 기준으로 코드를 하나 바꾸고 다시 학습해 `val_bpb`, CORE, `train/mfu`, `train/tok_per_sec`, VRAM을 비교한다. 바꾼 내용은 다른 depth에서도 동작해야 한다.
5. **새 기능은 가이드를 따라 추가한다.** [strawberry의 r 세기 가이드](https://github.com/karpathy/nanochat/discussions/164)가 새 능력을 추가하는 일반적인 방법을 설명한다.
6. **막히면** [DeepWiki](https://deepwiki.com/karpathy/nanochat)에 코드를 질문하거나 [Discussions](https://github.com/karpathy/nanochat/discussions)를 찾아본다. 저자의 글 [nanochat journey (2026-02-01)](https://github.com/karpathy/nanochat/discussions/481)에 지금 코드의 설계 배경이 정리되어 있다.

## 진행 순서

speedrun.sh 순서를 따른다. RL은 speedrun.sh에는 없지만 저장소에 있는 `chat_rl.py`를 SFT 다음에 추가로 실행한다.

| 단계 | 명령 | 먼저 읽을 코드 | CME295 복습 |
|---|---|---|---|
| 환경 | `uv sync` | [pyproject.toml](../pyproject.toml) | |
| 데이터 | `python -m nanochat.dataset` | [dataset.py](../nanochat/dataset.py) | |
| 토크나이저 | `scripts.tok_train`, `scripts.tok_eval` | [tokenizer.py](../nanochat/tokenizer.py), [tok_train.py](../scripts/tok_train.py) | Lecture 1 Tokenization (BPE, vocab 크기) |
| 모델 구조 | (코드 읽기) | [gpt.py](../nanochat/gpt.py), [flash_attention.py](../nanochat/flash_attention.py) | Lecture 1 Attention, Lecture 2 RoPE, MHA/GQA |
| 사전학습 | `scripts.base_train` | [dataloader.py](../nanochat/dataloader.py), [base_train.py](../scripts/base_train.py), [optim.py](../nanochat/optim.py) | Lecture 3 Pretraining, Lecture 2 scaling laws, Lecture 5 data parallelism |
| Base 평가 | `scripts.base_eval` | [loss_eval.py](../nanochat/loss_eval.py), [core_eval.py](../nanochat/core_eval.py) | Lecture 7 benchmark |
| SFT | `scripts.chat_sft` | [chat_sft.py](../scripts/chat_sft.py), [tasks/](../tasks) | Lecture 3 SFT, Lecture 6 tool calling |
| SFT 평가 | `scripts.chat_eval -i sft` | [chat_eval.py](../scripts/chat_eval.py) | Lecture 7 rule-based 평가 |
| RL (추가) | `scripts.chat_rl` | [chat_rl.py](../scripts/chat_rl.py), [gsm8k.py](../tasks/gsm8k.py) | Lecture 4 policy gradient, GRPO, RLVR |
| 채팅 | `scripts.chat_cli` | [engine.py](../nanochat/engine.py) | Lecture 2 sampling, Lecture 5 KV caching |
| 실험 반복 | 코드 변경 후 재학습 | [dev/LEADERBOARD.md](../dev/LEADERBOARD.md) | Lecture 7 평가 시 주의점 |

CME295에서 다룬 LoRA, DPO, PPO-RLHF, MoE, RAG, MCP, diffusion LLM은 nanochat 기본 파이프라인에 없다. `chat_rl.py`는 docstring에 적힌 대로 GRPO에서 KL 항과 PPO clip을 뺀, REINFORCE에 가까운 방식이다.

## 모델 구조 확인 (E00)

[attention_check.py](attention_check.py)는 nanochat의 실제 GPT 클래스를 아주 작은 설정으로 만들어 CPU에서 실행한다. 학습이나 데이터 다운로드는 하지 않는다.

```powershell
uv sync --frozen --extra cpu
& .\.venv\Scripts\python.exe study/attention_check.py
```

upstream `uv.lock`의 `exclude-newer-span` 설정 때문에 로컬 uv 0.10.11에서 `--locked`를 쓰면 lockfile을 다시 풀어야 한다는 오류가 난다. `--frozen`은 lockfile을 그대로 사용한다. Colab 노트북도 같은 옵션으로 설치한다.

확인하는 내용은 다음과 같다.

1. 입력 token ID는 `(B, T)`, 출력 logits는 `(B, T, V)` 형태다.
2. 두 입력의 앞 두 token이 같으면 그 위치의 logits도 같아야 한다(causal attention).
3. `targets`를 넣으면 `GPT.forward`는 cross-entropy loss를 반환한다.
4. upstream은 attention output projection을 0으로 초기화한다. 이 가중치를 0이 아닌 값으로 바꾼 뒤에도 2번이 성립하는지, 앞 token이 바뀌면 마지막 위치의 logits가 달라지는지 확인한다.

코드는 `GPT.forward` → `Block.forward` → `CausalSelfAttention.forward` → `flash_attn_func` 순서로 읽는다.

**2026-12-23 로컬 확인** — `uv sync --frozen --extra cpu`로 만든 Python 3.10.20, PyTorch 2.9.1+cpu 환경에서 logits `(2, 4, 256)`, loss 5.5477, causal 검사 두 가지 모두 통과했다. 처음에는 시스템 Python의 PyTorch 2.11.0+cpu로 기본 검사를 했고 결과는 같았다.

## Colab 실행

[Colab 노트북](colab_nanochat.ipynb)을 [Google Colab](https://colab.research.google.com/)에 업로드하고 셀을 위에서부터 실행한다. 셀 순서는 위 진행 순서 표와 같다. GPU 시간을 아끼려면 CPU 런타임에서 토크나이저까지 준비하고, GPU 런타임으로 바꾼 뒤 설정 셀부터 다시 실행한다.

| 프로필 | depth | 사전학습 토큰 수 | 기본 precision | 용도 |
|---|---:|---:|---|---|
| smoke | 4 | 262,144 | FP32 | runcpu.sh처럼 전체 흐름과 복구 방식 확인 |
| study | 6 | 4,915,200 | BF16 | 작은 규모로 반복 실험 |
| d12-short | 12 | 16,384,000 | BF16 | 저자의 실험 기준 depth. 학습 토큰은 줄임 |

토큰 수는 노트북에 설정한 학습 예산이고, 성능과 실행 시간은 아직 측정하지 않았다. d12-short는 depth만 저자의 d12와 같고 학습량이 훨씬 적으므로 저자의 d12 결과와 직접 비교하지 않는다.

T4처럼 BF16을 지원하지 않는 GPU는 smoke의 FP32로 시작한다. `chat_rl.py`에는 FP16용 GradScaler가 없어서 세 단계 모두 쓸 수 있는 FP32와 BF16만 허용했다. 구독 외 추가 Compute Unit 구매를 전제로 하지 않는다. 첫 실행에서 시간과 사용량을 재고 다음 실험 규모를 정한다.

### 중단 후 이어서 실행하기

- 같은 `RUN_ID`와 설정으로 다시 실행하면 준비된 데이터와 토크나이저를 재사용한다.
- 사전학습은 모델, optimizer, metadata가 모두 저장된 checkpoint에서 `--resume-from-step`으로 이어 간다. 데이터 로더 재개는 근사적이다.
- SFT는 upstream에서 마지막에만 저장한다. 끝난 SFT는 재사용하고, 중간에 끊기면 마지막 base checkpoint에서 다시 시작한다.
- RL은 중간에 모델만 저장하고 optimizer 상태는 저장하지 않는다. 학습 문제 수를 줄여 짧게 실행하고, 중간에 끊기면 SFT checkpoint에서 다시 시작한다. 끝난 RL과 평가는 재사용한다.
- checkpoint 파일이 모두 저장된 뒤 완료 표시 JSON을 남기고, 완료 표시와 파일 크기가 맞는 checkpoint만 고른다. Drive 동기화 실패나 파일 손상까지 막지는 못한다.
- 코드나 하이퍼파라미터를 바꿔 비교할 때는 새 `RUN_ID`를 쓴다. 필요 없는 실행 결과는 Drive 용량을 확인한 뒤 직접 지운다.

로컬에서는 노트북 JSON, 모든 Python 셀과 하위 프로세스 코드의 문법, 프로필별 토큰 수와 Drive 폴더 ID가 README와 맞는지 확인했다. PyTorch 2.9.1 CPU 환경에서 upstream checkpoint 함수로 작은 tensor를 저장하고 읽은 뒤, 일부 파일만 저장된 checkpoint와 크기가 바뀐 checkpoint를 제외하는지, SFT와 RL 완료 표시가 맞는지도 확인했다.

Colab의 실제 GPU 실행과 런타임 재연결은 아직 확인하지 않았다. 첫 smoke 실행에서 설치, 저장 경로, GPU, 단계별 결과물, 사전학습 재개를 확인한다.

## 이후 실험

저자의 방식대로 한 번에 하나만 바꾸고 같은 depth로 다시 학습해 비교한다. 결과는 [실험 기록](experiments.md)에 남긴다.

- 가설과 확인하려는 값
- 기준 실행의 커밋, depth, vocab 크기, batch 크기, context 길이, 학습 토큰 수
- 바꾼 것 하나와 그대로 둔 조건
- `val_bpb`, CORE, `tok_per_sec`, 최대 VRAM, GPU 사용 시간
- 같은 평가 조건에서 Base, SFT, RL의 출력과 정확도

첫 실험은 smoke 기준 실행을 끝까지 마치는 것이다. 그다음 vocab 크기나 sampling temperature처럼 하나씩 바꿔 본다. 새 능력 추가는 strawberry 가이드를 따라 해 본다.

