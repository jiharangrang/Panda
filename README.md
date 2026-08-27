# SNU ALCD 학습 프로젝트

*Active Learning of the Collision Distance Function for High-DoF Multi-Arm
Robot Systems* 논문을 작은 2R 로봇부터 단계별로 구현하는 프로젝트입니다.

## 현재 상태

2R 평면 로봇의 순기구학부터 SE2NN 경로 최적화까지 구현되어 있습니다.
7자유도 확장에서는 프로젝트에 포함된 Franka Emika Panda URDF를
PyBullet에서 로딩하고, PyTorch 순기구학과 고정 box 장애물까지의 정확한
signed distance를 검증할 수 있습니다.

## 계산 흐름

관절각은 다음과 같이 작업공간의 세 점으로 변환됩니다.

$$
(q_1,q_2) \longrightarrow (\mathbf p_0,\mathbf p_1,\mathbf p_2)
$$

- `paper/`: 원본 논문
- `src/snu_alcd/kinematics/`: 좌표 계산
- `src/snu_alcd/visualization/`: 계산된 좌표를 그림으로 표현
- `scripts/`: 사용자가 직접 실행하는 예제
- `tests/`: 손으로 계산 가능한 자세와 코드 결과 비교

## 환경 준비

이 프로젝트는 Python 3.12와 `uv`를 사용합니다.

```bash
uv sync
uv run python --version
```

## 순기구학 예제 실행

```bash
uv run python scripts/planar_2r/show_forward_kinematics.py
```

예제의 링크 길이와 관절각을 바꾸려면
`scripts/planar_2r/show_forward_kinematics.py`의 `link_lengths`와
`joint_angles_degrees`만 수정하면 됩니다.

## 테스트

```bash
uv run pytest
```

## Panda 7자유도 모델 확인

```bash
uv run python scripts/panda_7dof/show_robot_model.py
```

GUI 없이 URDF와 관절 계약만 확인하려면 `--direct`를 사용합니다.

```bash
uv run python scripts/panda_7dof/show_robot_model.py --direct
```

이 단계에서는 `panda_joint1`부터 `panda_joint7`까지의 팔 관절만
7자유도 configuration으로 사용합니다. 두 손가락 관절은 학습 입력과
현재 외부 장애물 거리 계산에서 제외됩니다.
Python 3.12의 macOS와 Linux에서 같은 wheel 기반 환경을 사용하기 위해
PyBullet의 drop-in 배포판인 `pybullet-arm64`를 설치하며, Python import
이름과 API는 기존과 동일하게 `pybullet`입니다.

기본 로더는 `assets/robots/franka_panda/panda_vhacd.urdf`를 사용합니다.
이 hybrid 모델은 `panda_link0`부터 `panda_link7`과 두 finger에는 개선된
convex decomposition 충돌 형상을 사용하고, `panda_hand`에는 기존 단일
hull을 유지합니다. 원본 `panda.urdf`도 legacy 비교와 재현을 위해 함께
보존합니다.

## Panda 7자유도 순기구학 확인

```bash
uv run python scripts/panda_7dof/show_forward_kinematics.py
```

PyTorch로 계산한 `panda_link1`부터 `panda_link7`까지의 월드 기준
동차변환행렬을 PyBullet URDF link frame과 비교합니다. GUI에서는 각 링크
frame의 x/y/z축을 빨강/초록/파랑 선으로 표시합니다. GUI 없이 수치만
검증하려면 `--direct`를 사용합니다.

```bash
uv run python scripts/panda_7dof/show_forward_kinematics.py --direct
```

단일 관절각 `(7,)`은 `(7, 4, 4)` 링크 자세를, batch `(B, 7)`은
`(B, 7, 4, 4)` 링크 자세를 반환합니다. PyTorch 계산 그래프 안에서
순기구학을 수행하므로 링크 자세에서 관절각으로 gradient가 전달됩니다.

## Panda 외부 장애물 충돌거리 확인

```bash
uv run python scripts/panda_7dof/show_collision_scene.py
```

Panda 정면에 빨간 작업대를, 왼쪽에 파란 3x3 격자 책장을 만듭니다.
빨간 작업대는 수평 판과 돌출 직육면체가 하나의 compound body로 연결되고, 파란 책장은
뒤판·외곽 프레임·가로/세로 칸막이가 깊이를 가진 하나의 compound body로
연결됩니다. `panda_link1`부터 `panda_link7`, `panda_hand`, 두 finger까지
10개 움직이는 충돌 형상과 두 장애물 사이의 PyBullet signed distance를
출력합니다. GUI 없이 수치만 확인하려면 `--direct`를 사용합니다.

```bash
uv run python scripts/panda_7dof/show_collision_scene.py --direct
```

기본 작업공간에서 관통이 발생하는 고정 예제 자세도 확인할 수 있습니다.

```bash
uv run python scripts/panda_7dof/show_collision_scene.py --colliding
```

파란 격자 책장과 충돌하는 별도 자세는 다음과 같이 확인합니다.

```bash
uv run python scripts/panda_7dof/show_collision_scene.py --shelf-collision
```

거리행렬의 형태는 `(10, 2)`이고, 전체 정답 충돌거리는 행렬의 최솟값입니다.
양수는 분리, 0은 접촉, 음수는 관통을 뜻합니다. 이 외부 장애물 전용
함수에는 Panda self-collision을 포함하지 않고, 다음 통합 함수에서 두
거리를 결합합니다.

## Panda self-collision과 통합 정답 거리 확인

```bash
uv run python scripts/panda_7dof/show_self_collision.py
```

논리적으로 가능한 self-collision 후보는 42개입니다. base는 직접 인접한
`panda_link1`만 제외하고 `panda_link2` 이후의 충돌 형상을 후보에
포함합니다. `panda_link7`, `panda_hand`, 두 finger는 하나의 논리적
강체로 취급하여 그룹 내부 쌍은 검사하지 않습니다. joint-limit uniform
표본 1,000,000개에서 관통과 전체 최소 쌍 선택이 모두 0회였던 20개 쌍은
경험적 비활성 목록으로 분리하고, 실제 signed distance 계산에는 남은
22개 쌍만 사용합니다. 기본 자세에서는 모든 활성 쌍이 분리되어 있고
가장 가까운 쌍을 강조합니다.

42개 논리적 후보를 같은 조건으로 다시 감사하려면 다음 스크립트를
사용합니다.

```bash
uv run python scripts/panda_7dof/audit_self_collision_pairs.py \
  --num-samples 1000000 \
  --seed 0
```

```bash
uv run python scripts/panda_7dof/show_self_collision.py --colliding
```

`--colliding`은 외부 작업대·책장과 떨어져 있으면서 여러 내부 링크가
충돌하는 고정 자세를 보여줍니다. 활성 22개 쌍 기준 최솟값은 `panda_link0`과
`panda_link5`에서 발생하며, 기존 `panda_link1`과 `panda_link7`도 충돌
상태입니다. 최종 정답 거리 `f_GT(q)`는 외부 장애물 최소거리와
self-collision 최소거리 중 더 작은 값입니다. gripper 위치는 두 finger
joint 모두 $0\,\mathrm{m}$로 고정합니다.
외부충돌에는 hand와 두 finger를 포함하고, self-collision에는 end-effector와
상류 팔·base 사이의 허용된 쌍만 추가합니다.

충돌거리 모듈의 책임은 다음과 같이 분리합니다.

- `collision/panda_pybullet.py`: Panda와 외부 장애물 사이의 거리
- `collision/panda_self_collision.py`: 허용된 Panda self-collision 쌍의 거리
- `collision/panda_ground_truth.py`: 위 두 거리 중 최솟값을 선택하는 최종 GT

## Panda 7자유도 uniform 데이터 생성

충돌거리 정답은 CPU 기반 PyBullet 계산이며, 각 worker가 독립적인 DIRECT
client와 Panda·장애물 장면을 사용합니다. 단일 프로세스 실행은 다음과
같습니다.

```bash
uv run python scripts/panda_7dof/generate_uniform_dataset.py \
  --num-samples 10000 \
  --seed 0 \
  --workers 1 \
  --output-dir outputs/stage9_3_panda_uniform_n10000_w1_seed0
```

같은 관절각 순서와 정답 계약을 유지하면서 8개 프로세스로 라벨링하려면
다음과 같이 실행합니다.

```bash
uv run python scripts/panda_7dof/generate_uniform_dataset.py \
  --num-samples 10000 \
  --seed 0 \
  --workers 8 \
  --output-dir outputs/stage9_3_panda_uniform_n10000_w8_seed0
```

학습용 NPZ는 `joint_angles`, `distances`, `nearest_sources`, `joint_limits`를
동일하게 저장하고, JSON 요약에는 worker 수·실행시간·처리속도와 사용한
URDF 경로·SHA-256을 기록합니다.

## Panda JointNN CUDA 학습

Linux의 NVIDIA GPU에서 백만 개 uniform 데이터를 JointNN none baseline에
학습할 때는 CUDA fast path를 명시적으로 선택합니다.

```bash
PYTHONPATH=src .venv/bin/python scripts/panda_7dof/train_joint_nn.py \
  --device cuda \
  --cuda-fast-path
```

이 경로는 전체 학습 데이터를 CUDA memory에 한 번만 올린 뒤 GPU에서
매 epoch의 표본 순서를 만들고, fused Adam과 `torch.compile`을 사용합니다.
JointNN 구조, batch size, 학습률과 epoch 수는 일반 경로와 같습니다.
`--device cuda`를 함께 지정하므로 CUDA를 사용할 수 없을 때 CPU로 자동
전환하지 않고 즉시 실패합니다. 시작 로그의 `selected device`,
`device name`, `training backend`로 실제 실행 경로를 확인할 수 있습니다.

별도 SSH 또는 tmux 창에서 GPU 상태를 계속 확인하려면 다음 명령을
사용합니다.

```bash
watch -n 1 nvidia-smi
```

## Panda SE3NN none 학습

JointNN-none과 같은 백만 개 uniform 데이터, seed, batch size, 학습률과
epoch 수로 링크 SE(3) 표현 모델을 학습하려면 같은 실행기에 모델만
명시합니다.

```bash
PYTHONPATH=src .venv/bin/python scripts/panda_7dof/train_joint_nn.py \
  --model se3 \
  --device cuda \
  --cuda-fast-path \
  --float32-matmul-precision highest
```

관절각 `(B, 7)`은 모델 안에서 기존 Panda 순기구학을 거쳐 링크 자세
특징 `(B, 84)`로 변환됩니다. 결과는 기본적으로
`outputs/stage9_8_panda_se3_nn_none/`에 `se3_nn_none.pt`,
`training_summary.json`, `loss_curve.png`로 저장됩니다. 기존 명령에서
`--model`을 생략하면 이전과 동일하게 JointNN을 학습합니다.
기존 JointNN과 같은 FP32 행렬 정밀도를 유지하려면 기본값 `highest`를
사용합니다. RTX 3070의 TF32 가속을 별도로 비교하려면
`--float32-matmul-precision high`를 명시하고 summary에 기록된 설정을
함께 비교해야 합니다.

## Panda JointNN test 평가

학습이 끝난 JointNN checkpoint를 별도의 백만 개 test NPZ에서 평가하려면
다음 명령을 사용합니다.

```bash
PYTHONPATH=src .venv/bin/python scripts/panda_7dof/evaluate_joint_nn.py \
  --device cuda \
  --batch-size 100000
```

전체 test 관절각을 장치에 한 번만 올린 뒤 `torch.inference_mode()`에서
batch별 signed distance를 예측합니다. 전체 MSE·Accuracy·AUROC와 실제
거리가 $[-0.1, 0.1]\,\mathrm{m}$인 근접 표본의 같은 지표를 계산합니다. 결과는
`outputs/stage9_5_panda_joint_nn_none_test/`의
`evaluation_summary.json`과 `predictions.npz`에 저장됩니다. JSON에는
checkpoint·test NPZ·예측 NPZ의 SHA-256과 장치·시간·표본 수도 함께
기록합니다.

## Panda SE3NN none test 평가

학습이 끝난 SE3NN-none을 같은 백만 개 test NPZ와 같은 metric으로
평가하려면 모델만 명시합니다.

```bash
PYTHONPATH=src .venv/bin/python scripts/panda_7dof/evaluate_joint_nn.py \
  --model se3 \
  --device cuda \
  --batch-size 100000
```

기본 checkpoint는 `outputs/stage9_8_panda_se3_nn_none/se3_nn_none.pt`,
결과 경로는 `outputs/stage9_9_panda_se3_nn_none_test/`입니다. JointNN과
동일한 test 데이터 순서, near-boundary 폭과 MSE·Accuracy·AUROC 계산을
사용하므로 두 입력 표현을 직접 비교할 수 있습니다.

## Panda JointNN active learning

Panda의 백만 개 uniform 학습 데이터를 고정 크기로 유지하면서 논문의
active 절차를 실행하려면 Linux의 tmux 안에서 다음 명령을 사용합니다.

```bash
tmux new -s panda-active
cd /home/jiharang/Panda
PYTHONPATH=src .venv/bin/python scripts/panda_7dof/train_active_joint_nn.py \
  --device cuda \
  --cuda-fast-path \
  --workers 8
```

기본 실행은 총 20회 반복하며, 매 회차에서 현재 데이터 $D_{i-1}$로
JointNN을 1,000 epoch 학습한 뒤 예측 경계에서 $K=100{,}000$개를
MCMC sampling합니다. 개선된 hybrid VHACD Panda 모델과 PyBullet로 새
표본의 정답 거리를 계산하고, 기존 데이터의 같은 수의 행과 교체하여
$|D_i|=1{,}000{,}000$을 유지합니다.

$$
D_{i-1}
\xrightarrow{\text{JointNN 학습}}
f_{\theta_i}
\xrightarrow{\text{MCMC}}
Q_i^{\mathrm{new}}
\xrightarrow{f_{\mathrm{GT}}}
(d_i^{\mathrm{new}}, s_i^{\mathrm{new}})
\xrightarrow{\text{행 교체}}
D_i
$$

JointNN 학습과 MCMC 모델 추론은 CUDA를 사용하고, PyBullet 정답 계산은
8개 CPU worker를 사용합니다. `ready_to_train`, `trained`, `sampled`,
`labeled`, `complete` 단계마다 모델·데이터·표본·라벨과 SHA-256 상태를
저장하므로 SSH가 끊기거나 labeling 중 실패해도 다음 명령으로 완료된
단계를 반복하지 않고 이어갑니다.

```bash
PYTHONPATH=src .venv/bin/python scripts/panda_7dof/train_active_joint_nn.py \
  --device cuda \
  --cuda-fast-path \
  --workers 8 \
  --resume
```

결과는 `outputs/stage9_6_panda_joint_nn_active/`에 저장됩니다. 최종
checkpoint는 `joint_nn_active.pt`, 마지막 고정 크기 데이터는
`active_dataset_final.npz`, 전체 설정·회차별 시간·artifact hash는
`training_summary.json`에서 확인할 수 있습니다. 기존 none checkpoint와
고정 test NPZ는 수정하지 않습니다.

재개용 dataset state는 `latest_only` 정책으로 최신 회차 하나만 보존합니다.
각 회차의 `update.npz`에는 제거 index와 새 관절각·거리·최소거리 출처가
남으므로, 초기 dataset과 순서대로 결합하면 중간 dataset을 재구성할 수
있습니다. 삭제되는 중간 state snapshot은 영구 artifact 목록에 기록하지
않습니다.

## Panda SE3NN active learning

JointNN-active와 동일한 초기 uniform 데이터, 학습량, MCMC 및 교체 조건에서
표현만 SE3NN으로 바꾸려면 `--model se3`를 사용합니다.

```bash
tmux new -s panda-se3-active
cd /home/jiharang/Panda
PYTHONPATH=src .venv/bin/python scripts/panda_7dof/train_active_joint_nn.py \
  --model se3 \
  --device cuda \
  --cuda-fast-path \
  --workers 8
```

입력 관절각 $q\in\mathbb{R}^7$은 모델 내부에서 7개 링크의 SE(3) 자세로
변환되고, 각 동차변환행렬의 상단 $3\times4$ 블록을 펼친 84차원 특징으로
거리를 예측합니다. MCMC는 여전히 7차원 관절 공간에서 움직이므로 기존
boundary sampler와 PyBullet GT labeling을 그대로 사용합니다.

결과는 `outputs/stage9_10_panda_se3_nn_active/`에 분리해서 저장됩니다.
최종 checkpoint는 `se3_nn_active.pt`이고 `active_dataset_final.npz`,
`training_summary.json`, `loss_curve.png` 및 phase별 재개 artifact 형식은
JointNN-active와 같습니다. 중단 시 같은 명령에 `--resume`을 추가하면
마지막으로 완료된 phase부터 이어집니다. 기존 JointNN-active 및 SE3NN-none
결과는 수정하지 않습니다.

## Panda Stage 9 최종 ablation 시각화

JointNN/SE3NN과 none/active의 네 고정 test 평가를 논문용 결과로 정리하려면
다음 명령을 사용합니다.

```bash
PYTHONPATH=src .venv/bin/python \
  scripts/panda_7dof/visualize_stage9_ablation.py
```

네 `evaluation_summary.json`이 같은 test NPZ SHA-256, 표본 수,
near-boundary 폭과 충돌 표본 수를 사용했는지 먼저 검증합니다. figure는
막대그래프 대신 거리 MSE와 충돌 정확도의 trade-off 평면에서 none에서
active로 이동한 방향을 화살표로 보여줍니다. 전체 test와
$|d|\leq0.1\,\mathrm{m}$ 구간만 두 패널로 배치하며, 단일 seed라서 오차막대나
통계적 유의성을 임의로 만들지 않습니다.

결과는 `outputs/stage9_12_panda_ablation/`에 저장됩니다.

```text
panda_ablation_tradeoff.png   # 300 dpi 확인·발표용
panda_ablation_tradeoff.pdf   # 논문 삽입용 vector figure
panda_ablation_table.tex      # booktabs LaTeX 표
ablation_metrics.csv          # 네 조건의 정확한 수치
ablation_summary.json         # 효과량·provenance·artifact SHA-256
```

## 충돌거리 장면 실행

```bash
uv run python scripts/planar_2r/show_collision_scene.py
```

파란 링크는 비충돌, 빨간 링크는 충돌 상태를 나타냅니다. 검은 점선은
최소거리인 링크 표면과 장애물 표면을 연결합니다.

## Configuration-space 충돌 지도 실행

```bash
uv run python scripts/planar_2r/show_configuration_space.py
```

두 관절각을 각각 0부터 2pi까지 1도 간격으로 조사합니다. 흰색은 비충돌,
밝은 회색은 장애물 A, 진한 회색은 장애물 B와 충돌하는 자세를
나타냅니다.

## JointNN baseline 학습

```bash
uv run python scripts/planar_2r/train_joint_nn.py
```

Uniform 관절각 500개와 정확한 signed distance로 JointNN을 학습하고,
별도의 2,000개 데이터로 매 epoch의 validation MSE를 계산합니다. 가장 낮은
validation MSE를 기록한 모델이 최종 모델로 복원됩니다. 학습·validation
데이터, 모델, loss 그래프, 예측 충돌 경계 그래프는
`outputs/stage4_joint_nn/`에 저장됩니다.

## 2R active learning 실행

```bash
uv run python scripts/planar_2r/train_active_joint_nn.py
```

초기 uniform 데이터 500개로 JointNN을 학습한 뒤, 예측 충돌 경계 근처의
새 데이터 50개를 기존 데이터 50개와 교체하는 active learning을 50회
반복합니다. 초기·20회·50회 결과, 경계 데이터 비율, validation 정확도,
최종 데이터와 모델은 `outputs/stage5_active_learning/`에 저장됩니다.
