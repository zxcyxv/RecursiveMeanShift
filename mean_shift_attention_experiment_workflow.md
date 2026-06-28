# Mean-Shift Attention 실험 워크플로우 실행 계획

이 문서는 코딩 에이전트가 바로 구현·실험할 수 있도록 정리한 실행 계획이다.

목표는 **GPT-2 계열 decoder-only Transformer**를 기준으로, Q/K/V tying 및 mean-shift geometry branch가 실제로 유효한지 검증하는 것이다.

핵심 비교 질문은 다음이다.

```text
1. QK-Norm만으로 충분한가?
2. Q=K geometry tying이 유리한가, 불리한가?
3. T=1 one-step mean-shift가 GPT-2/QK-Norm baseline보다 나은가?
4. T>1 recurrence가 실제로 energy convergence와 성능 이득을 주는가?
5. geometry/content 분리가 필요한가?
6. 추가 attention compute 대비 성능 이득이 있는가?
```

---

# 0. 실험 원칙

## 0.1 절대 하지 말 것

다음은 사용하지 않는다.

```text
detach
stop-gradient
proximal anchor term
extra residual scaling gamma
```

즉 다음 형태는 사용하지 않는다.

```text
Z = detach(Z)
Z_next = ... + lambda * Z0
H_next = H + gamma * R W_O
```

## 0.2 반드시 유지할 것

main hidden stream은 표준 residual을 유지한다.

```text
H_next = H + R W_O
```

여기서 별도 gamma는 두지 않는다.  
스케일은 `W_O`가 학습하게 둔다.

## 0.3 비교는 반드시 공정하게

각 실험은 최소한 다음 두 기준으로 비교한다.

```text
same parameter budget
same FLOPs / same wall-clock budget
```

mean-shift block은 attention을 2회 이상 계산할 수 있으므로, 단순 parameter 수 비교만으로는 부족하다.

---

# 1. 기본 GPT-2 아키텍처

## 1.1 공통 구조

모든 모델은 GPT-2 style decoder-only Transformer를 기본으로 한다.

한 block은 다음 구조를 따른다.

```text
X = LayerNorm(H)

R_attn = AttentionVariant(X)

H = H + R_attn

Y = LayerNorm(H)

R_mlp = MLP(Y)

H = H + R_mlp
```

MLP는 GPT-2 표준형을 사용한다.

```text
MLP(X) = W_2 GELU(W_1 X)
```

권장 기본 설정:

```text
activation: GELU
normalization: Pre-LN
dropout: baseline GPT-2와 동일하게 적용
position encoding: GPT-2 learned absolute position embedding 또는 RoPE 중 하나로 고정
causal mask: 항상 사용
```

처음에는 GPT-2 호환성을 위해 learned absolute position embedding을 권장한다.

---

# 2. 공통 notation

입력 hidden state:

```text
H_l ∈ R^{B × N × d_model}
```

pre-normalized input:

```text
X_l = LayerNorm(H_l)
```

head별 차원:

```text
d_head = d_model / n_head
```

row-wise normalization:

```text
rho(U) = U / (||U||_2 + eps)
```

각 head에서 token dimension에 대해 attention을 계산한다.

causal mask:

```text
M_ij = 0      if j <= i
M_ij = -inf   if j > i
```

선택적 diagonal 처리는 별도 ablation에서만 사용한다.

---

# 3. Baseline 모델들

## B0. Vanilla GPT-2 Attention

표준 GPT-2 attention.

```text
Q = X W_Q
K = X W_K
V = X W_V

A = softmax(Q K^T / sqrt(d_head) + M)

R = A V

Output = R W_O
```

최종 block update:

```text
H_next = H + R W_O
```

---

## B1. QK-Norm GPT-2 Attention

Q와 K만 normalized한다.

```text
Q = rho(X W_Q)
K = rho(X W_K)
V = X W_V

A = softmax(beta * Q K^T + M)

R = A V

H_next = H + R W_O
```

`beta`는 head별 또는 layer/head별 learnable parameter로 둔다.

권장 parameterization:

```text
beta = softplus(beta_raw) + beta_min
```

선택적으로 upper cap을 둘 수 있다.

```text
beta = beta_max * sigmoid(beta_raw)
```

초기 실험에서는 stability를 위해 capped beta를 권장한다.

---

## B2. Shared-QK Retrieval Only

mean-shift recurrence 없이 Q=K geometry tying만 적용한다.

```text
P = rho(X W_G)
C = X W_C

B = softmax(beta_r * P P^T + M)

R = B C

H_next = H + R W_O
```

목적:

```text
Q=K tying 자체가 성능에 미치는 영향 확인
mean-shift recurrence 없이 shared-QK retrieval만 검증
```

---

# 4. Proposed Standard Architecture

## P0. Pure Mean-Shift Attention: strict geometry tying

이 실험의 기본 제안 모델이다.

구조:

```text
P = rho(X W_G)
C = X W_C

Z^0 = P
```

mean-shift recurrence:

```text
for t = 0, ..., T-1:

    A^t = softmax(beta_m * Z^t P^T + M)

    Z^{t+1} = (1 - eta) Z^t + eta A^t P
```

final retrieval:

```text
B = softmax(beta_r * Z^T P^T + M)

R = B C
```

residual update:

```text
H_next = H + R W_O
```

역할 분리:

```text
P : geometry anchor / key / barycenter target
Z : recurrent geometry state
C : content value
```

중요한 점:

```text
Q_geometry = K_geometry = G = P
C separate
```

즉 full Q=K=V tying이 아니라, geometry-only tying이다.

---

## 4.1 T=1일 때의 명시적 형태

T=1이면:

```text
A^0 = softmax(beta_m * P P^T + M)

Z^1 = (1 - eta) P + eta A^0 P

B = softmax(beta_r * Z^1 P^T + M)

R = B C
```

이 경우 해석:

```text
one-step mean-shift query geometry refinement
```

주의:

```text
T=1은 완전한 수렴 동역학이 아니다.
T=1은 energy descent를 한 step 수행하는 minimal version이다.
```

---

## 4.2 T>1일 때의 형태

T>1이면:

```text
Z^0 -> Z^1 -> ... -> Z^T
```

여기서 각 step은 mean-shift energy에 대한 gradient descent step이다.

각 token i에 대한 energy:

```text
E_i(z_i; P)
=
1/2 ||z_i||^2
-
1 / beta_m * log sum_{j <= i} exp(beta_m * z_i^T p_j)
```

gradient:

```text
∂E / ∂Z = Z - A P
```

update:

```text
Z_next = Z - eta * ∂E/∂Z
```

즉:

```text
Z_next = Z + eta * (A P - Z)
```

---

# 5. 주요 ablation 설계

## A1. T ablation

목적:

```text
T=1이 충분한가?
T>1에서 실제 energy convergence와 성능 이득이 생기는가?
```

실험군:

```text
T = 0  : B2와 동일한 shared-QK retrieval only
T = 1  : one-step mean-shift
T = 2  : weak recurrence
T = 3  : stronger recurrence
T = 4  : optional, compute 여유 있을 때만
```

주의:

```text
T가 증가하면 attention compute가 증가한다.
반드시 same-FLOPs baseline과 비교한다.
```

---

## A2. eta ablation

mean-shift step size.

실험군:

```text
eta fixed: 0.25
eta fixed: 0.50
eta fixed: 0.75
eta fixed: 1.00

eta learnable scalar per layer
eta learnable scalar per layer/head
```

권장 parameterization:

```text
eta = sigmoid(eta_raw)
```

eta 기록:

```text
layer별 eta
head별 eta
학습 중 eta trajectory
최종 eta histogram
```

해석:

```text
eta -> 0이면 모델이 mean-shift를 사용하지 않는 것
eta -> 1이면 full replacement에 가까운 것
중간값이면 damped mean-shift를 활용하는 것
```

---

## A3. beta ablation

두 temperature를 분리한다.

```text
beta_m : mean-shift recurrence kernel temperature
beta_r : final retrieval temperature
```

실험군:

```text
beta_m = beta_r tied
beta_m, beta_r separate
beta fixed
beta learnable per layer/head
beta capped
beta uncapped
```

권장 초기값:

```text
beta_m ≈ sqrt(d_head) 또는 1.0 근처
beta_r ≈ sqrt(d_head) 또는 QK-Norm baseline과 동일
```

기록:

```text
beta_m trajectory
beta_r trajectory
attention entropy와 beta의 상관관계
```

---

## A4. Q/K tying ablation

목적:

```text
strict Q=K geometry tying이 실제로 유리한가?
아니면 Q/K separate가 더 유리한가?
```

### A4-1. Strict geometry tying

기본 제안 구조.

```text
P = rho(X W_G)
Z^0 = P
```

### A4-2. Separate Q/K geometry

더 안전한 버전.

```text
Z^0 = rho(X W_Q)
P   = rho(X W_K)
C   = X W_C

A^t = softmax(beta_m * Z^t P^T + M)

Z^{t+1} = (1 - eta) Z^t + eta A^t P

B = softmax(beta_r * Z^T P^T + M)

R = B C
```

이 구조는 pure mean-shift energy 관점에서는 strict version보다 약하지만, GPT-style LM에서는 더 표현력이 클 수 있다.

### A4-3. Shared-base role-gated Q/K/C

projection은 공유하되 role-specific modulation을 둔다.

```text
S = X W_S

Q = rho(S ⊙ g_Q)
K = rho(S ⊙ g_K)
C = S ⊙ g_C
```

또는 diagonal matrix 사용:

```text
Q = rho(S D_Q)
K = rho(S D_K)
C = S D_C
```

목적:

```text
strict tying과 full separation 사이의 절충안 테스트
```

---

## A5. Content tying ablation

목적:

```text
C를 분리해야 하는가?
full Q=K=C가 가능한가?
```

실험군:

### A5-1. C separate

기본.

```text
P = rho(X W_G)
C = X W_C
```

### A5-2. C tied to geometry

```text
P = rho(X W_G)
C = P
```

또는 scale을 맞추기 위해:

```text
C = X W_G
P = rho(C)
```

### A5-3. Shared-base content

```text
S = X W_S
P = rho(S)
C = S
```

기대:

```text
C separate가 일반적으로 더 안전할 가능성이 높음
full tying은 이론적으로 깨끗하지만 retrieval capacity 저하 가능성 있음
```

---

## A6. Diagonal / self-attention ablation

shared-QK에서는 diagonal dominance가 발생할 수 있다.

실험군:

### A6-1. Self allowed

기본 causal mask만 사용.

```text
M_ij = -inf if j > i
```

### A6-2. Geometry recurrence에서 self masked

mean-shift recurrence에서만 diagonal을 막는다.

```text
M_ii = -inf for A^t
```

final retrieval B에서는 self allowed 여부를 별도로 테스트한다.

### A6-3. Diagonal penalty

```text
logits = beta * Z P^T + M - delta * I
```

delta 실험값:

```text
delta = 0.5
delta = 1.0
delta = 2.0
learnable delta
```

기록:

```text
diagonal attention mass
mean-shift displacement norm
validation loss
```

---

## A7. Retrieval logit ablation

final retrieval에서 `Z^T`를 다시 normalize할지 여부.

### A7-1. Energy-consistent raw Z

```text
B = softmax(beta_r * Z^T P^T + M)
```

### A7-2. Normalized refined query

```text
B = softmax(beta_r * rho(Z^T) P^T + M)
```

해석:

```text
raw Z는 energy dynamics와 더 정합적
rho(Z^T)는 final retrieval의 angular kernel 성질을 강화
```

---

## A8. Compute-matched control

mean-shift block은 attention을 여러 번 쓰므로 compute 증가가 있다.

반드시 다음 control을 둔다.

### A8-1. Two-attention GPT block

mean-shift 없이 attention을 두 번 수행한다.

```text
R1 = QKNormAttention(X)
R2 = QKNormAttention(LayerNorm(H + R1 W_O1))
H_next = H + R1 W_O1 + R2 W_O2
```

목적:

```text
성능 향상이 mean-shift 때문인지,
단순히 attention을 두 번 써서인지 분리
```

### A8-2. Deeper GPT-2 baseline

mean-shift 모델과 FLOPs를 맞추기 위해 layer 수를 늘린 GPT-2.

```text
baseline layer 수 증가
또는 d_model / n_head 조정
```

### A8-3. Wider QK-Norm baseline

parameter/FLOPs를 맞춘 QK-Norm GPT-2.

---

# 6. 실험 데이터셋

## 6.1 Sanity check 데이터셋

목적:

```text
구현 오류 확인
loss가 정상적으로 감소하는지 확인
overfit 가능 여부 확인
```

데이터셋:

```text
Tiny Shakespeare
small synthetic copy task
small synthetic associative recall
```

필수 확인:

```text
단일 batch overfit
causal mask 정상 작동
loss 감소
gradient NaN 없음
```

---

## 6.2 빠른 language modeling 실험

목적:

```text
아키텍처 variant를 빠르게 screening
```

권장 데이터셋:

```text
TinyStories
WikiText-2
OpenWebText small subset
FineWeb-Edu small subset
```

실험 크기:

```text
tokens: 50M ~ 300M
context length: 256 또는 512
model size: 10M ~ 50M parameters
```

목표:

```text
많은 ablation을 빠르게 제거
T, eta, beta, diagonal policy 선택
```

---

## 6.3 본 실험 language modeling

목적:

```text
GPT-2-style decoder LM에서 실제 성능 비교
```

권장 데이터셋:

```text
OpenWebText
FineWeb-Edu subset
WikiText-103
```

실험 크기:

```text
tokens: 1B 이상 가능하면 권장
context length: 512 또는 1024
model size: 50M ~ 125M parameters
```

비교 대상:

```text
Vanilla GPT-2
QK-Norm GPT-2
Shared-QK retrieval only
Proposed mean-shift variants
Compute-matched GPT-2/QK-Norm baselines
```

---

## 6.4 구조적 이점 확인용 synthetic tasks

mean-shift geometry가 유리할 수 있는지 확인하기 위한 controlled tasks.

### 6.4.1 Associative Recall

형태:

```text
key_i value_i ... query key_k -> predict value_k
```

측정:

```text
accuracy
loss
attention hit rate
retrieval rank of correct key
```

### 6.4.2 Repeated Evidence Aggregation

같은 답을 지지하는 evidence token이 여러 번 등장.

측정:

```text
정답 accuracy
evidence token attention mass
cluster consistency
```

### 6.4.3 Noisy Retrieval

관련 없는 distractor가 많은 context에서 target span 찾기.

측정:

```text
accuracy
negative log-likelihood
target token attention mass
distractor attention mass
```

### 6.4.4 Exact Copy / Rare Token Stress Test

mean-shift smoothing이 해로운지 확인.

측정:

```text
copy accuracy
rare token prediction accuracy
per-token loss for rare tokens
```

---

# 7. 필수 지표

## 7.1 일반 LM 성능 지표

```text
train loss
validation loss
perplexity
tokens-to-target-loss
best validation loss
final validation loss
```

가능하면:

```text
loss vs tokens
loss vs wall-clock
loss vs FLOPs
```

를 모두 기록한다.

---

## 7.2 효율 지표

```text
tokens/sec
step time
GPU memory usage
peak memory
FLOPs estimate
parameter count
KV-cache size if applicable
inference latency
```

mean-shift recurrence 때문에 다음을 별도로 기록한다.

```text
attention matmul count per block
extra softmax count
T별 overhead
```

---

## 7.3 mean-shift energy 지표

각 layer/head에서 recurrence step별 energy를 기록한다.

energy:

```text
E(Z; P)
=
sum_i [
  1/2 ||z_i||^2
  -
  1 / beta_m * log sum_{j <= i} exp(beta_m * z_i^T p_j)
]
```

기록:

```text
E^0
E^1
...
E^T

Delta E_t = E^{t+1} - E^t
relative energy decrease = (E^0 - E^T) / |E^0|
```

성공 조건:

```text
평균적으로 E가 감소해야 함
E가 증가하면 eta/beta가 불안정할 수 있음
```

---

## 7.4 mean-shift 이동량 지표

```text
displacement = ||Z^T - Z^0||
step displacement = ||Z^{t+1} - Z^t||
relative displacement = ||Z^T - Z^0|| / ||Z^0||
```

기록 단위:

```text
layer별
head별
token position별
training step별
```

해석:

```text
displacement ≈ 0:
mean-shift가 실제로 작동하지 않음

displacement 과도:
oversmoothing / collapse 가능성
```

---

## 7.5 attention entropy 지표

mean-shift recurrence attention:

```text
Entropy(A^t_i) = -sum_j A^t_ij log A^t_ij
```

final retrieval attention:

```text
Entropy(B_i)
```

기록:

```text
mean entropy per layer/head
entropy over training
entropy by token position
```

해석:

```text
entropy 너무 낮음:
collapse / one-hot attention

entropy 너무 높음:
uniform attention / refinement 없음
```

---

## 7.6 diagonal mass 지표

shared-QK에서 매우 중요하다.

```text
diag_mass_A = mean_i A_ii
diag_mass_B = mean_i B_ii
```

causal LM에서는 token i가 self-attend 가능하므로 반드시 확인한다.

기록:

```text
A^t diagonal mass
B diagonal mass
diagonal masking/penalty별 validation loss
```

---

## 7.7 geometry collapse / clustering 지표

### effective rank

각 layer/head의 geometry matrix에 대해:

```text
effective_rank(Z^T)
effective_rank(P)
```

### pairwise cosine distribution

```text
cosine_similarity(Z_i^T, Z_j^T)
cosine_similarity(P_i, P_j)
```

### variance ratio

```text
Var(Z^T) / Var(P)
```

해석:

```text
effective rank 급락:
collapse 가능성

pairwise cosine 과도 증가:
oversmoothing 가능성
```

---

## 7.8 gradient 지표

projection별 gradient norm 기록.

```text
||grad W_G||
||grad W_C||
||grad W_O||
||grad beta_m||
||grad beta_r||
||grad eta||
```

비교:

```text
B0 vanilla
B1 QK-Norm
P0 mean-shift
```

특히 다음을 확인한다.

```text
W_G gradient가 T 증가에 따라 사라지는가?
W_C gradient는 안정적인가?
W_O가 과도한 scale을 학습하는가?
```

---

## 7.9 learned parameter 지표

learnable eta/beta를 사용할 경우:

```text
eta per layer/head
beta_m per layer/head
beta_r per layer/head
```

기록:

```text
histogram
time series
layer depth별 평균
```

해석:

```text
eta -> 0:
model rejects mean-shift

eta -> 1:
model wants full barycentric replacement

beta 너무 큼:
sharp attention / collapse risk

beta 너무 작음:
uniform attention / no refinement
```

---

# 8. 구현 체크리스트

## 8.1 Attention module interface

다음 interface를 권장한다.

```python
class AttentionVariant(nn.Module):
    def forward(
        self,
        x,              # [B, N, d_model]
        attn_mask,       # [1, 1, N, N]
        return_metrics=False
    ):
        ...
        return output, metrics
```

metrics는 dict로 반환한다.

```python
metrics = {
    "energy": ...,
    "delta_energy": ...,
    "attention_entropy": ...,
    "retrieval_entropy": ...,
    "diag_mass": ...,
    "displacement": ...,
    "eta": ...,
    "beta_m": ...,
    "beta_r": ...,
}
```

---

## 8.2 Shape convention

권장 shape:

```text
x: [B, N, d_model]

projected:
[B, N, n_head, d_head]

attention computation:
[B, n_head, N, d_head]

logits:
[B, n_head, N, N]
```

---

## 8.3 Numerics

필수 안정화:

```text
rho denominator eps = 1e-6
softmax fp32 권장
causal mask 정확히 적용
beta capped option 구현
eta in [0,1] 보장
```

mixed precision 사용 시:

```text
logits and softmax should be computed safely
detect NaN/Inf every step during debug
```

---

## 8.4 T loop implementation

T는 config로 제어한다.

```python
for t in range(config.ms_T):
    logits = beta_m * torch.matmul(Z, P.transpose(-1, -2)) + mask
    A = softmax(logits)
    Z = (1 - eta) * Z + eta * torch.matmul(A, P)
```

중요:

```text
detach 금지
torch.no_grad 금지
in-place update 금지
```

---

# 9. 실험 단계별 실행 계획

## Stage 0. Unit tests

목표:

```text
shape correctness
mask correctness
gradient flow correctness
energy computation correctness
```

테스트:

```text
forward output shape equals GPT-2 attention output shape
causal mask future attention zero
T=0 equals shared-QK retrieval only
eta=0 equals no-refinement retrieval
eta=1 equals full barycenter update
all parameters receive gradients
```

---

## Stage 1. Overfit sanity test

데이터:

```text
Tiny Shakespeare 또는 synthetic tiny dataset
```

실험:

```text
B0 vanilla
B1 QK-Norm
P0 T=1
P0 T=2
```

목표:

```text
모든 모델이 small batch overfit 가능해야 함
NaN 없어야 함
loss가 단조적으로 또는 안정적으로 감소해야 함
```

---

## Stage 2. Small LM screening

데이터:

```text
TinyStories
WikiText-2
OpenWebText small subset
```

모델 크기:

```text
d_model: 256 또는 384
n_layer: 4 또는 6
n_head: 4 또는 6
context: 256 또는 512
```

실험군:

```text
B0 vanilla
B1 QK-Norm
B2 shared-QK retrieval only
P0 T=1
P0 T=2
P0 T=3
A4-2 separate Q/K T=1
A4-2 separate Q/K T=2
```

목표:

```text
성능 없는 variant 제거
eta/beta 안정 범위 결정
diagonal policy 결정
```

---

## Stage 3. Main LM experiment

데이터:

```text
OpenWebText 또는 FineWeb-Edu subset
```

모델 크기:

```text
50M ~ 125M parameter
context length 512 또는 1024
```

비교군:

```text
B0 vanilla GPT-2
B1 QK-Norm GPT-2
B2 shared-QK retrieval only
P0 strict geometry tying T=1
P0 strict geometry tying T=2
A4-2 separate Q/K T=1
A4-2 separate Q/K T=2
A8 compute-matched GPT-2/QK-Norm
```

반드시 기록:

```text
validation loss vs tokens
validation loss vs wall-clock
validation loss vs FLOPs
energy decrease
attention entropy
displacement
gradient norms
```

---

## Stage 4. Synthetic task evaluation

목적:

```text
LM loss만으로 보이지 않는 retrieval/cluster behavior 확인
```

tasks:

```text
associative recall
noisy retrieval
repeated evidence aggregation
exact copy / rare token
```

비교군:

```text
B0
B1
P0 T=1
P0 T=2
A4-2 separate Q/K T=1
```

핵심 질문:

```text
mean-shift가 retrieval을 돕는가?
mean-shift가 exact copy를 해치는가?
shared-QK가 directionality를 해치는가?
```

---

## Stage 5. Analysis and plots

필수 plot:

```text
validation loss vs tokens
validation loss vs wall-clock
validation loss vs FLOPs
energy E^t over recurrence steps
Delta E per layer/head
displacement ||Z^T - Z^0||
attention entropy A^t and B
diagonal mass
eta/beta trajectories
gradient norms by projection
effective rank of P and Z^T
```

표 형태로 정리:

```text
model
params
FLOPs/token
tokens/sec
best val loss
final val loss
ppl
energy decrease
mean displacement
diag mass
```

---

# 10. 성공/실패 판정 기준

## 10.1 성공으로 볼 수 있는 경우

다음 중 2개 이상을 만족하면 연구 가치가 있다.

```text
1. P0 또는 A4-2가 QK-Norm baseline보다 validation loss가 낮다.
2. same-FLOPs baseline보다 loss/FLOPs trade-off가 좋다.
3. T>1에서 energy decrease가 명확하고 성능도 유지 또는 향상된다.
4. shared-QK retrieval-only보다 mean-shift recurrence가 낫다.
5. synthetic retrieval task에서 retrieval accuracy가 오른다.
6. eta가 0으로 붕괴하지 않고 의미 있는 값을 유지한다.
7. W_G gradient가 사라지지 않고 안정적으로 학습된다.
```

---

## 10.2 실패로 볼 수 있는 경우

다음이 관측되면 방향 수정이 필요하다.

```text
1. P0가 B2 shared-QK retrieval-only와 차이가 없다.
2. eta가 거의 0으로 수렴한다.
3. energy는 감소하지만 LM loss가 나빠진다.
4. T 증가가 항상 성능을 악화시킨다.
5. diagonal mass가 지나치게 높고 Z가 거의 움직이지 않는다.
6. effective rank가 급락하고 oversmoothing이 발생한다.
7. same-FLOPs baseline을 이기지 못한다.
8. Q/K separate variant만 좋고 strict Q=K variant는 일관되게 나쁘다.
```

---

# 11. 예상되는 해석 시나리오

## 시나리오 A. Strict Q=K T=1이 QK-Norm보다 좋다

해석:

```text
one-step similarity/geometry refinement가 효과 있음
```

다음 실험:

```text
T=2,3 확장
diagonal policy 최적화
same-FLOPs control 강화
```

---

## 시나리오 B. Strict Q=K는 나쁘고 separate Q/K가 좋다

해석:

```text
mean-shift direction 자체는 유효하지만,
Q=K tying의 directionality 손실이 큼
```

다음 방향:

```text
Q/K separate mean-shift architecture로 전환
shared-base role-gated 방식 검토
```

---

## 시나리오 C. B2 shared-QK retrieval-only와 P0가 비슷하다

해석:

```text
mean-shift step이 실제 기여를 못함
```

다음 점검:

```text
Z displacement가 충분한지
diagonal mass가 너무 높은지
eta가 0 근처인지
beta가 너무 작거나 큰지
```

---

## 시나리오 D. T>1에서 energy는 감소하지만 성능은 나빠진다

해석:

```text
energy convergence가 LM objective와 맞지 않음
또는 oversmoothing 발생
```

다음 방향:

```text
T=1만 사용
separate Q/K로 전환
retrieval에는 rho(Z^T) 사용
diagonal penalty 조정
```

---

## 시나리오 E. same-parameter에서는 좋지만 same-FLOPs에서는 나쁘다

해석:

```text
architecture benefit이 아니라 compute benefit일 가능성
```

다음 방향:

```text
kernel approximation
T=1 only
layer 일부에만 적용
later layers only
```

---

# 12. 권장 초기 config

## 12.1 Small screening config

```yaml
model:
  d_model: 384
  n_layer: 6
  n_head: 6
  d_head: 64
  context_length: 256
  dropout: 0.1

training:
  batch_tokens: 131072
  optimizer: AdamW
  learning_rate: 3e-4
  weight_decay: 0.1
  warmup_steps: 1000
  max_steps: 20000
  grad_clip: 1.0

mean_shift:
  T: 1
  eta_type: learnable_per_layer_head
  eta_init: 0.5
  beta_m_type: learnable_per_layer_head
  beta_r_type: learnable_per_layer_head
  beta_init: 1.0
  beta_cap: 32.0
  diagonal_policy: self_allowed
  retrieval_normalize_z: false
```

---

## 12.2 Main config

```yaml
model:
  d_model: 768
  n_layer: 12
  n_head: 12
  d_head: 64
  context_length: 1024
  dropout: 0.1

training:
  optimizer: AdamW
  learning_rate: 3e-4
  weight_decay: 0.1
  warmup_steps: 2000
  max_steps: according_to_token_budget
  grad_clip: 1.0

mean_shift:
  T: [1, 2]
  eta_type: learnable_per_layer_head
  eta_init: 0.5
  beta_cap: 32.0
  diagonal_policy: ablate
  retrieval_normalize_z: ablate
```

---

# 13. 구현 우선순위

코딩 에이전트는 다음 순서대로 구현한다.

```text
1. 기존 GPT-2 baseline 재현
2. QK-Norm attention 구현
3. shared-QK retrieval-only 구현
4. strict P0 mean-shift attention 구현
5. metrics logging 구현
6. T/eta/beta/diagonal ablation config화
7. separate Q/K variant 구현
8. compute-matched controls 구현
9. synthetic tasks 구현
10. plotting / analysis scripts 구현
```

---

# 14. 최종 목표

이 실험의 최종 목적은 단순히 GPT-2보다 loss를 낮추는 것이 아니다.

핵심은 다음 질문에 답하는 것이다.

```text
Q=K=G geometry tying이 mean-shift energy를 만들기 위한 유효한 구조적 조건인가?

그 energy descent가 실제 language modeling에서 query refinement로 작동하는가?

content stream C와 residual stream H를 분리하면,
lossy geometry convergence와 representation transport를 동시에 달성할 수 있는가?

이 이득이 추가 attention compute를 정당화할 만큼 큰가?
```

이 네 질문에 대한 실험적 답을 얻는 것이 이번 워크플로우의 목적이다.
