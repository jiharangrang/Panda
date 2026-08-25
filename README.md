# SNU ALCD 학습 프로젝트

*Active Learning of the Collision Distance Function for High-DoF Multi-Arm
Robot Systems* 논문을 작은 2R 로봇부터 단계별로 구현하는 프로젝트입니다.

## 현재 상태

2R 평면 로봇의 순기구학, capsule 링크와 원형 장애물의 signed distance,
정적 충돌 장면과 configuration-space 충돌 지도 시각화가 구현되어 있습니다.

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
