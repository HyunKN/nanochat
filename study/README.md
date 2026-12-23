# nanochat 따라 하기 + CME295 복습

[nanochat](https://github.com/karpathy/nanochat)을 저자(Andrej Karpathy)가 README에서 권하는 방식으로 직접 실행하고 코드를 바꿔 보며 LLM 전체 과정을 익히는 개인 학습 프로젝트다. 학습 순서는 [runs/speedrun.sh](../runs/speedrun.sh)를 따른다. 코드에서 관련 개념이 나오면 Stanford CME295에서 배운 내용을 떠올리고, 실제 구현과 같은 점과 다른 점을 확인한다.

- 작업 저장소는 fork [HyunKN/nanochat](https://github.com/HyunKN/nanochat)이고 upstream은 [karpathy/nanochat](https://github.com/karpathy/nanochat)이다.
- 기준 코드는 upstream 커밋 [92d63d4](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd)(2026-07-03)다. Colab 노트북은 fork에서 이 커밋을 받는다.
- 진행 원칙과 학습 튜터 지침은 [AGENTS.md](../AGENTS.md)에 있다.
- 복습 메모의 강의 번호는 [CME295 Autumn 2026 강의 목록](https://cme295.stanford.edu/syllabus/) 기준이다.
- 학습 데이터, 토크나이저, 체크포인트, 로그는 [Google Drive의 nano-chat 폴더](https://drive.google.com/drive/folders/1m4cbxSK2Ij_VNOa0VLhsmv62fWmTcHDj)에 저장한다.

## 학습 자료

| 자료 | 용도 |
|---|---|
| [guide.html](guide.html) | 단계별 읽기 자료. 실행할 셀, 읽을 코드, 확인할 출력, 직접 조작하는 시각화, CME295 복습 메모가 있다. |
| [colab_nanochat.ipynb](colab_nanochat.ipynb) | 같은 순서로 Colab에서 실행하는 노트북 |
| [experiments.md](experiments.md) | 실험 기록 |
| [attention_check.py](attention_check.py) | 로컬 CPU에서 GPT forward와 causal attention을 확인하는 스크립트(E00) |

[guide.html](guide.html)은 저장소를 받은 뒤 브라우저로 바로 연다. 서버는 필요 없다. GitHub 웹에서 파일을 누르면 HTML 소스만 보이므로 내려받아 연다. 제목 글꼴(Nanum Myeongjo, IBM Plex Mono)은 Google Fonts에서 받기 때문에 오프라인에서는 시스템 글꼴로 보인다. 완료 체크와 확인 항목은 그 브라우저의 localStorage에 저장된다.

## 진행 순서 (runs/speedrun.sh 기준)

speedrun.sh와 같은 순서다. 오른쪽 열은 노트북과 가이드의 단계 번호다.

| 단계 | 실행 스크립트 | 읽을 코드 | 확인할 지표와 출력 | 떠올릴 CME295 개념 | 노트북·가이드 |
|---|---|---|---|---|---|
| 1. 환경 설정 | `uv sync --extra gpu` | [pyproject.toml](../pyproject.toml), [speedrun.sh](../runs/speedrun.sh) | `Source commit verified.`, torch 2.9.1 | | 1 |
| 2. 데이터 다운로드와 tokenizer 학습·평가 | `python -m nanochat.dataset -n N`, `python -m scripts.tok_train`, `python -m scripts.tok_eval` | [dataset.py](../nanochat/dataset.py), [tokenizer.py](../nanochat/tokenizer.py), [tok_train.py](../scripts/tok_train.py) | `tok_eval`의 GPT-2·GPT-4 대비 압축률(byte/token) 표, `token_bytes.pt` 저장 | Lecture 1 tokenization(BPE, vocab 크기) | 2 |
| 3. Base pretraining | `python -m scripts.base_train --depth=…` | [gpt.py](../nanochat/gpt.py), [dataloader.py](../nanochat/dataloader.py), [base_train.py](../scripts/base_train.py), [optim.py](../nanochat/optim.py) | step 로그의 `loss`, `tok/sec`, `bf16_mfu`, 주기적인 `Validation bpb`, 끝의 `Peak memory usage`와 `Minimum validation bpb` | Lecture 1 attention, Lecture 2 RoPE·GQA·scaling laws, Lecture 3 pretraining, Lecture 5 data parallelism | 3·4 준비, 5 |
| 4. Base eval | `python -m scripts.base_eval` | [base_eval.py](../scripts/base_eval.py), [loss_eval.py](../nanochat/loss_eval.py), [core_eval.py](../nanochat/core_eval.py) | train·val bpb, CORE, 생성 샘플 | Lecture 7 benchmark와 held-out 평가 | 5 |
| 5. SFT | `python -m scripts.chat_sft` | [chat_sft.py](../scripts/chat_sft.py), [tokenizer.py](../nanochat/tokenizer.py) `render_conversation`, [tasks/](../tasks) | SFT `Validation bpb`, 대화 token의 loss mask | Lecture 3 SFT, Lecture 6 tool calling | 6 |
| 6. Chat eval | `python -m scripts.chat_eval -i sft` | [chat_eval.py](../scripts/chat_eval.py) | 과제별 `accuracy`(ARC-Easy, ARC-Challenge, MMLU, GSM8K, HumanEval), `ChatCORE metric` | Lecture 7 rule-based 평가 | 6 |
| 7. Chat CLI | `python -m scripts.chat_cli -i sft` | [engine.py](../nanochat/engine.py), [chat_cli.py](../scripts/chat_cli.py) | 같은 질문에 대한 답, temperature·top-k에 따른 차이 | Lecture 2 sampling, Lecture 5 KV caching | 7 |
| 선택. RL (SFT 뒤) | `python -m scripts.chat_rl`, `python -m scripts.chat_eval -i rl` | [chat_rl.py](../scripts/chat_rl.py), [gsm8k.py](../tasks/gsm8k.py) | `Average reward`, pass@k, SFT 대비 GSM8K 정확도 | Lecture 4 policy gradient, GRPO, RLVR | 8 |

- speedrun.sh는 8×H100에서 `torchrun`으로 d24를 학습한다. 저자 README에 따르면 GPU 1장에서 `torchrun` 없이 실행해도 gradient accumulation으로 거의 같은 결과가 나오고, VRAM이 80GB보다 작으면 `--device-batch-size`를 줄이면 된다. 노트북은 depth와 batch를 줄였다.
- 노트북 3·4번은 사전학습 준비다. 3번에서 `gpt.py`를 읽고 causal 성질을 확인하고, 4번에서 GPU 확인과 checkpoint 복구를 설정한다.
- 노트북의 chat eval은 시간을 줄이려고 GSM8K test 16문제만 평가한다. speedrun.sh는 다섯 과제를 모두 평가하고 ChatCORE를 낸다.
- `bf16_mfu`는 GPU별 BF16 최대 성능 표([common.py](../nanochat/common.py) `get_peak_flops`)로 계산한다. A100과 L4는 표에 있지만 T4는 없어서 0%로 나온다.
- RL은 speedrun.sh에 없는 선택 단계다. `chat_rl.py`는 docstring에 적힌 대로 GRPO에서 참조 모델 KL과 PPO clip을 뺀, REINFORCE에 가까운 방식이다.
- CME295에서 다룬 LoRA, DPO, PPO-RLHF, MoE, RAG, MCP, diffusion LLM은 nanochat 기본 파이프라인에 없다.

## 저자가 권하는 실험 반복

저자 README의 [Research 절](https://github.com/karpathy/nanochat#research)에 나온 방식이다.

1. **모델 크기는 `--depth` 하나로 정한다.** 너비, head 수, 학습률, 학습 길이, weight decay는 depth에서 자동으로 계산된다.
2. **작은 모델을 기준으로 삼는다.** 저자는 d12(GPT-1 크기) 사전학습을 8×H100에서 약 5분 걸려 돌린다. 이 노트북에서는 `smoke`나 `study` 프로필이 기준 실행이 된다.
3. **하나만 바꾸고 다시 학습한다.** 코드나 설정을 하나 바꾸고 같은 depth로 다시 학습한다.
4. **같은 지표로 비교한다.** 저자가 보는 지표는 step·학습 시간·학습 FLOPs에 따른 `val_bpb`, `core_metric`(DCLM CORE), VRAM, `train/mfu`, `train/tok_per_sec`다.
5. **다른 depth에서도 확인한다.** 저자는 변경이 모든 depth에서 동작할 만큼 원칙적이어야 한다고 말한다.

비교 기준은 이 프로젝트에서 직접 돌린 기준 실행이다. 같은 depth, 학습 토큰 수, 평가 설정에서 한 가지만 바꿔 비교한다. Time-to-GPT-2 리더보드 기록 경쟁은 목표가 아니며, 작은 모델의 지표를 리더보드 수치와 직접 비교하지 않는다.

저자 README의 d12 실행 예시는 다음과 같다. GPU 1장에서는 `torchrun` 대신 `python -m scripts.base_train`으로 실행한다. `--run` 이름을 주면 wandb에 기록되고, 노트북은 `--run=dummy`로 wandb를 끈다.

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 --run="d12" --model-tag="d12" \
    --core-metric-every=999999 --sample-every=-1 --save-every=-1
```

실험마다 새 RUN_ID를 쓰고 [experiments.md](experiments.md)에 다음을 남긴다.

- 가설과 확인하려는 값
- 기준 실행의 커밋, depth, vocab 크기, batch 크기, context 길이, 학습 토큰 수
- 바꾼 것 하나와 그대로 둔 조건
- `val_bpb`, CORE, `tok/sec`, MFU, 최대 VRAM, GPU 사용 시간
- 같은 평가 조건에서 Base, SFT, RL의 출력과 정확도

첫 실험은 smoke 기준 실행을 끝까지 마치는 것이다. 그다음 vocab 크기나 sampling temperature처럼 하나씩 바꿔 본다. fork에서 코드를 바꿨다면 그 커밋을 push하고 노트북 0번 셀의 `SOURCE_COMMIT`을 바꾼다.

## 참고 자료

- [README Research 절](https://github.com/karpathy/nanochat#research): 작은 depth로 바꾸고 비교하는 방식
- [nanochat journey (2026-02-01)](https://github.com/karpathy/nanochat/discussions/481): 지금 코드의 설계 배경
- [miniseries v1 (2026-01-07)](https://github.com/karpathy/nanochat/discussions/420): depth별 모델 묶음과 [runs/miniseries.sh](../runs/miniseries.sh), [runs/scaling_laws.sh](../runs/scaling_laws.sh)
- [strawberry의 r 세기 가이드](https://github.com/karpathy/nanochat/discussions/164): 새 능력을 추가하는 일반적인 방법
- [원래 nanochat 글 (2025-10-13)](https://github.com/karpathy/nanochat/discussions/1): 지금 코드와 다른 오래된 내용이 섞여 있다.
- [dev/LEADERBOARD.md](../dev/LEADERBOARD.md): GPT-2 도달 시간 리더보드. 지표의 의미와 기록 방법을 읽는 용도이고, 이 프로젝트 결과와 수치를 직접 비교하지는 않는다.
- [DeepWiki](https://deepwiki.com/karpathy/nanochat): 저장소 코드에 대해 질문하기
- [Discussions](https://github.com/karpathy/nanochat/discussions): 다른 사람의 실행 기록과 질문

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

[Colab 노트북](colab_nanochat.ipynb)을 [Google Colab](https://colab.research.google.com/)에 업로드하고 셀을 위에서부터 실행한다. 노트북 단계 번호는 위 진행 순서 표의 오른쪽 열과 같다. GPU 시간을 아끼려면 CPU 런타임에서 토크나이저까지 준비하고, GPU 런타임으로 바꾼 뒤 설정 셀부터 다시 실행한다.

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
