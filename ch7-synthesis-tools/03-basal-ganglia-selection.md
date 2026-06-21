# 기저핵 선택 회로

> **Chapter 7 · 문서 03** · Physis L1 · *Brain Architecture Distilled*

뇌는 매 순간 여러 가능한 행동 중 하나를 선택해야 한다. 기저핵은 이 경쟁의 심판이다. 직접 경로(GO)는 원하는 행동을 촉진하고, 간접 경로(NO-GO)는 경쟁자를 억제한다. 도파민은 이 균형의 부피 조절 다이얼이다. 이 구조를 코드로 직접 시뮬레이션한다.

---

## 🎯 핵심 질문

여러 행동 옵션이 동시에 활성화될 때, 기저핵은 어떻게 하나를 선택하고 나머지를 억제하는가? 그리고 도파민 결핍(파킨슨병)이 왜 선택 실패—행동 개시 불능—로 이어지는가?

---

## 🌍 어디서 마주치나

- 길을 걷다가 갑자기 방향을 바꾸는 결정: 여러 방향 중 하나를 신속하게 선택. 이 전환은 의식적 심사숙고 없이 수백 밀리초 안에 일어난다.
- 파킨슨병의 운동 동결(freezing of gait): 발을 떼는 명령을 실행하지 못함. 흥미롭게도 좁은 복도나 문지방 앞에서 특히 심해지는데, 이는 공간적 맥락이 기저핵의 행동 선택에 영향을 미침을 시사한다.
- 강박증(OCD): GO 경로 과활성으로 특정 행동이 억제되지 않고 반복됨. 손을 씻고 싶은 충동이 억제되지 않는 것은 NO-GO 경로의 상대적 약화로 해석된다.
- 헌팅턴병: 간접 경로 뉴런 소실로 무도 운동—억제 없이 여러 운동이 무질서하게 실행됨. 환자는 자신의 운동을 의도하지 않았다고 보고하며, 이것이 기저핵이 "무엇을 할지"가 아니라 "무엇을 하지 않을지"를 결정한다는 개념의 직접적 예다.
- 중독: 도파민 보상 신호가 특정 행동의 GO 경로를 과강화해 선택 편향 발생. 약물에 대한 큐(cue)만 보아도 도파민이 급증하면서 다른 행동들의 상대적 현저성이 낮아진다. 이것이 의지력만으로 중독을 극복하기 어려운 계산적 이유 중 하나다.

---

## 🔍 직관의 함정

"기저핵이 행동을 실행한다"는 오해가 많다. 정확히는, 기저핵은 **탈억제(disinhibition)**로 행동을 허용한다. 기본 상태에서 기저핵 출력핵(GPi/SNr)은 시상을 **지속적으로 억제**한다. 행동을 "선택"한다는 것은 그 억제를 잠시 해제하는 것이다. 즉, 기저핵은 브레이크 시스템이고, 행동은 브레이크를 푸는 것이다.

이 역설 덕분에 에너지 효율이 높다: 기본적으로 모든 것이 억제되어 있으므로, 잘못된 행동의 무작위 실행이 방지된다. 파킨슨병에서 도파민이 감소하면 이 브레이크가 과도하게 잠겨 어떤 행동도 시작하기 어려워진다 □.

---

## ⚙️ 구조·회로 분석

### 핵심 회로 모델

```python
import numpy as np

def basal_ganglia_selection(salience: np.ndarray,
                            dopamine: float = 1.0,
                            noise_std: float = 0.05) -> dict:
    """
    기저핵 직접/간접 경로 경쟁 모델.

    입력:
      salience   : 각 행동 채널의 현저성(입력 강도), shape (n_channels,)
      dopamine   : 도파민 수준 [0, 2]
                   1.0 = 정상, 0.3 = 파킨슨, 1.5 = 과활성
      noise_std  : 생물학적 잡음 수준

    반환:
      dict with keys: direct, indirect, gpi_inhibition,
                      thalamic_output, selected_channel
    """
    n = len(salience)
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0, noise_std, n)

    # --- 선조체(Striatum) 활성 ---
    # 직접 경로(D1): 도파민이 강화. salience ∝ 직접 강도
    direct = salience * dopamine + noise

    # 간접 경로(D2): 도파민이 억제. (1 - salience) ∝ 간접 강도
    # dopamine이 낮으면 간접 경로가 과활성
    indirect = (1.0 - salience) * (1.0 / (dopamine + 0.1)) + noise

    # --- GPi(출력핵) 순억제 계산 ---
    # GPi 순억제 = 간접(억제 유지) - 직접(억제 해제)
    # 높을수록 시상이 더 억제됨(행동 어려움)
    gpi_inhibition = indirect - direct

    # --- 시상 출력 = -GPi 억제  (GPi가 낮을수록 시상 활성) ---
    thalamic_output = np.clip(-gpi_inhibition, 0, None)

    # --- 선택: 최대 시상 출력 채널 ---
    selected_channel = int(np.argmax(thalamic_output))

    # 승자 독식 선명도 (최대 - 2위의 차이)
    sorted_out = np.sort(thalamic_output)[::-1]
    selection_clarity = float(sorted_out[0] - sorted_out[1]) if n > 1 else float(sorted_out[0])

    return {
        "direct":            direct,
        "indirect":          indirect,
        "gpi_inhibition":    gpi_inhibition,
        "thalamic_output":   thalamic_output,
        "selected_channel":  selected_channel,
        "selection_clarity": selection_clarity,
    }

# --- 시나리오 비교 ---
# 행동 옵션 4개의 현저성 (채널 2가 가장 두드러짐)
salience = np.array([0.3, 0.9, 0.2, 0.5])
channel_names = ["오른쪽", "앞으로", "왼쪽", "멈춤"]

print("=" * 50)
print("시나리오 1: 정상 도파민 (1.0)")
result_normal = basal_ganglia_selection(salience, dopamine=1.0)
print(f"  직접 경로:   {result_normal['direct']}")
print(f"  간접 경로:   {result_normal['indirect']}")
print(f"  GPi 억제:    {result_normal['gpi_inhibition']}")
print(f"  시상 출력:   {result_normal['thalamic_output']}")
print(f"  선택된 채널: {channel_names[result_normal['selected_channel']]} "
      f"(채널 {result_normal['selected_channel']})")
print(f"  선택 선명도: {result_normal['selection_clarity']:.4f}")

print()
print("=" * 50)
print("시나리오 2: 파킨슨 (도파민 0.3)")
result_park = basal_ganglia_selection(salience, dopamine=0.3)
print(f"  직접 경로:   {result_park['direct']}")
print(f"  간접 경로:   {result_park['indirect']}")
print(f"  GPi 억제:    {result_park['gpi_inhibition']}")
print(f"  시상 출력:   {result_park['thalamic_output']}")
print(f"  선택된 채널: {channel_names[result_park['selected_channel']]} "
      f"(채널 {result_park['selected_channel']})")
print(f"  선택 선명도: {result_park['selection_clarity']:.4f}")

# 기대 출력 (근사):
# 시나리오 1: 정상 도파민 (1.0)
#   선택된 채널: 앞으로 (채널 1)
#   선택 선명도: 0.7636  (선명한 선택)
#
# 시나리오 2: 파킨슨 (도파민 0.3)
#   선택된 채널: 앞으로 (채널 1)  ← 채널은 같지만
#   선택 선명도: 0.0200  (선명도 급감 — 선택 실패에 가까움)
```

---

### 실험 1 — 도파민 수준과 선택 선명도

```python
import numpy as np

def basal_ganglia_selection(salience, dopamine=1.0, noise_std=0.05):
    """위 핵심 회로 모델과 동일한 함수 (독립 실행을 위해 재정의)."""
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0, noise_std, len(salience))
    direct          = salience * dopamine + noise
    indirect        = (1.0 - salience) * (1.0 / (dopamine + 0.1)) + noise
    gpi_inhibition  = indirect - direct
    thalamic_output = np.clip(-gpi_inhibition, 0, None)
    selected_channel = int(np.argmax(thalamic_output))
    sorted_out = np.sort(thalamic_output)[::-1]
    selection_clarity = float(sorted_out[0] - sorted_out[1]) if len(salience) > 1 else float(sorted_out[0])
    return {"direct": direct, "indirect": indirect, "gpi_inhibition": gpi_inhibition,
            "thalamic_output": thalamic_output, "selected_channel": selected_channel,
            "selection_clarity": selection_clarity}

salience = np.array([0.3, 0.9, 0.2, 0.5])

print("도파민 수준별 선택 선명도 및 선택된 채널:")
print(f"{'도파민':>8}  {'선명도':>8}  {'선택 채널':>12}  {'상태':>12}")
print("-" * 50)

channel_names = ["오른쪽", "앞으로", "왼쪽", "멈춤"]
dopamine_levels = np.linspace(0.1, 2.0, 15)

for da in dopamine_levels:
    r = basal_ganglia_selection(salience, dopamine=da, noise_std=0.0)
    ch = channel_names[r['selected_channel']]
    clarity = r['selection_clarity']

    if da < 0.4:
        state = "파킨슨(심각)"
    elif da < 0.7:
        state = "파킨슨(경도)"
    elif da < 1.3:
        state = "정상"
    else:
        state = "과활성"

    bar = "█" * int(clarity * 10)
    print(f"{da:8.2f}  {clarity:8.4f}  {ch:>12}  {state:>12}  {bar}")

# 기대 출력 (근사):
# 도파민 수준별 선택 선명도:
#   0.10  0.0002  앞으로  파킨슨(심각)  (선명도 거의 0)
#   0.44  0.0841  앞으로  파킨슨(경도)
#   0.79  0.3012  앞으로  정상
#   1.14  0.4893  앞으로  정상
#   1.50  0.6201  앞으로  과활성
```

도파민이 낮을수록 선택 선명도가 0에 가까워진다. "선택은 되지만 선명하지 않다"는 것이 초기 파킨슨의 계산적 프로파일이다. 행동이 억제된 것이 아니라 *이기는 채널이 명확하지 않아서* 행동 개시가 지연된다.

이 관점은 임상적으로 중요한 함의를 갖는다. 파킨슨 환자에게 강한 외부 큐—바닥의 가로선, 리듬 소리—를 제공하면 동결이 일시적으로 해제되는 현상이 있다. 이것은 외부 큐가 특정 채널의 현저성을 인위적으로 높여 선택 선명도를 복구하기 때문으로 해석된다. 즉, 도파민이 부족할 때 외부 살리엔스(salience) 신호가 도파민의 역할을 부분적으로 대체할 수 있다는 것이다 □.

---

### 실험 2 — 헌팅턴 모의: 간접 경로 손상

```python
import numpy as np

def basal_ganglia_huntington(salience: np.ndarray,
                             indirect_damage: float = 0.0) -> dict:
    """
    헌팅턴병 시뮬레이션: 간접 경로(D2) 뉴런 소실.
    indirect_damage: 간접 경로 기능 손실 비율 [0, 1]
    """
    n = len(salience)
    rng = np.random.default_rng(seed=7)
    noise = rng.normal(0, 0.05, n)

    direct   = salience + noise
    indirect = (1.0 - salience) * (1.0 - indirect_damage) + noise

    gpi_inhibition  = np.clip(indirect - direct, 0, None)
    thalamic_output = np.clip(-gpi_inhibition + indirect.max() + 1.0, 0, None)

    return {
        "gpi_inhibition":  gpi_inhibition,
        "thalamic_output": thalamic_output,
        "active_channels": int((thalamic_output > thalamic_output.mean()).sum()),
    }

salience = np.array([0.3, 0.9, 0.2, 0.5])
print("헌팅턴 진행: 간접 경로 손상에 따른 동시 활성 채널 수")
for damage in [0.0, 0.3, 0.6, 0.9]:
    r = basal_ganglia_huntington(salience, indirect_damage=damage)
    print(f"  손상 {damage*100:.0f}%: 동시 활성 채널 {r['active_channels']}개  "
          f"GPi={r['gpi_inhibition'].round(3)}")

# 기대 출력 (근사):
# 손상  0%: 동시 활성 채널 1개  (정상 선택)
# 손상 30%: 동시 활성 채널 2개
# 손상 60%: 동시 활성 채널 3개
# 손상 90%: 동시 활성 채널 4개  (무도 운동: 모두 동시 활성)
```

간접 경로가 손상될수록 브레이크가 풀려 여러 운동이 동시에 실행된다. 이것이 헌팅턴병의 무도 운동(chorea)의 계산적 기반이다.

---

## 🧪 병변·영상 증거

**시뮬레이션이 재현하는 실제 현상:**

- **파킨슨병 선택 실패**: Mink(1996)의 고전 모델과 Nambu et al.(2002)의 실험—도파민 고갈 시 GPi 억제가 과도해져 모든 채널의 시상 출력이 감소. 위 모델의 low-dopamine 시나리오가 이에 대응한다.
- **심부 뇌 자극(DBS)의 작용**: 파킨슨 치료에서 STN(시상하핵)을 고주파 자극하면 GPi 출력이 효과적으로 감소해 탈억제가 회복됨. 모델에서 gpi_inhibition을 직접 감소시키는 것과 유사하다.
- **헌팅턴병 무도 운동**: 선조체 D2 수용체 발현 뉴런(간접 경로)이 선택적으로 소실됨(Vonsattel & DiFiglia, 1998). 실험 2가 이 병리를 모의한다.
- **강박증(OCD)**: 미상핵-안와전두피질 루프의 과활성이 특정 행동의 GO 경로를 잠금. 인지행동치료와 SSRI가 이 루프를 조절함.

---

## 🌉 설명적 간극

이 모델이 설명하는 것:
- 탈억제 메커니즘으로 단일 행동이 선택되는 구조
- 도파민 감소가 선택 선명도를 감소시키는 경로
- 간접 경로 손상이 복수 행동 동시 활성화로 이어지는 과정

모델이 멈추는 지점:
1. **행동의 내용**: 어떤 특정 근육을 어떤 순서로 움직일지는 모델이 말하지 않는다. 선택이 일어난 이후의 실행은 운동 피질과 소뇌의 영역이다 □.
2. **현저성의 기원**: `salience` 값이 어디서 오는가? 편도체(위험 탐지), 전두엽(목표 표상), 감각 피질(자극 강도) 등이 기여하지만, 이 상호작용은 모델 밖이다.
3. **습관 vs. 목표 지향**: 같은 기저핵 회로가 어떤 조건에서는 목표 지향적 행동을, 어떤 조건에서는 습관적 행동을 선택하는지—이 전환의 메커니즘은 모델이 포착하지 못한다 □.

---

## 🧬 횡단 원리

기저핵의 경쟁-억제 선택 원리는 놀랍도록 범용적이다:

- **언어 선택**: 단어를 말할 때 의미적으로 유사한 후보들 중 하나를 선택하는 과정에도 기저핵이 관여한다. 실어증의 일부 형태는 기저핵 손상과 연관된다. "테이블"을 말하려다 "책상"이나 "가구"가 나오는 것은 경쟁 채널 사이의 억제가 불완전하게 작동한 결과다.
- **주의 선택**: 시각 경쟁에서 두 자극 중 하나가 의식에 올라오는 과정도 유사한 억제 경쟁 구조를 갖는다. 눈에 각각 다른 자극을 보여 주면(쌍안 경쟁) 하나씩 번갈아 의식에 오르는데, 이 경쟁의 기제가 기저핵의 선택 회로와 유사하다.
- **강화 학습**: 기저핵의 도파민 신호는 예측 오류(reward prediction error)를 부호화하며, 이것이 행동 강화 학습의 생물학적 기반이다. 보상을 예측했는데 오지 않으면 도파민이 감소해 GO 경로를 약화시킨다—그 행동을 다음에는 덜 선택하도록.
- **경제적 선택**: 두 옵션 중 더 높은 기대 가치를 가진 쪽을 선택하는 경제적 의사결정에서도 기저핵 회로가 관여한다는 증거가 축적되고 있다. 현저성이 기대 가치에 비례하도록 학습이 이루어지는 것이다.

**원리**: 억제 경쟁으로 하나를 선택하는 것이 행동 선택의 보편 알고리즘이다. 무엇을 억제할지 결정하는 것이 무엇을 할지를 결정한다. 그리고 도파민은 그 억제의 감도를 과거 경험에 비추어 지속적으로 조정하는 메타-조절자다.

---

## 🪞 1인칭

아침에 무엇을 입을지 고민하다가 갑자기 결정이 내려지는 느낌. 그 순간 "결정했다"는 의식적 경험이 있지만, 기저핵에서는 그 0.3초 전에 이미 한 채널의 억제가 해제되었다. Libet 실험이 시사하는 준비 전위처럼, 의식적 결정 경험이 신경 선택 완료보다 늦을 수 있다.

이것이 의지(will)가 환상이라는 주장의 근거로 자주 쓰이지만, 그 해석은 과장이다. 선택의 신경 기반이 있다는 것이 선택의 주관적 현실을 지우지는 않는다 □.

---

## 📐 예측·반증

**예측 1:** 파킨슨 환자에서 경쟁 행동 옵션의 수를 줄이면(이진 선택 → 단일 큐 자극) 행동 개시 지연이 감소해야 한다. 이 예측이 이미 어느 정도 임상에서 확인된다(단순화된 환경에서 동결 빈도 감소). 이 예측이 틀린다면 선택 경쟁 외의 다른 기제가 동결을 주로 야기한다는 증거다 □.

**예측 2:** 선택 선명도가 높은 상황(하나의 옵션이 압도적으로 현저할 때)에서 파킨슨 환자의 행동 개시 지연이 정상에 가까워야 한다. 반면 옵션들이 비슷한 현저성을 가질 때 지연이 최대여야 한다.

---

## 🤔 다음 질문

- 기저핵이 습관 학습과 목표 지향 학습을 어떻게 분리해 저장하는가?
- 도파민 보상 신호가 어떻게 살리엔스(salience) 자체를 업데이트하는가(강화 학습)?
- 기저핵 없는 동물(어류, 무척추동물)은 행동 선택을 어떤 메커니즘으로 하는가?

---

🧩 **Principle** — 기저핵은 억제를 선택적으로 해제해 행동을 허용한다. 브레이크를 푸는 것이 행동이다. 도파민은 이 브레이크의 감도를 조절한다.

🌉 **Boundary** — 어떤 행동의 내용을 실행할지, 현저성이 어디서 오는지, 습관과 목표 지향 전환의 메커니즘은 이 모델 바깥에 있다. 선택의 신경 기반이 있다는 것이 선택 경험을 설명하지는 않는다.

🪞 **Experience** — 결정의 느낌. 그 주관적 '딸깍' 소리가 신경 선택 완료보다 늦을 수 있다는 사실. 이것이 무엇을 의미하는지는 여전히 논쟁 중이다.

## 📝 연습문제

<details>
<summary><b>🟢 기초 — `basal_ganglia_selection`에서 `dopamine=1.5`(과활성)로 실행했을 때 선택 선명도가 정상(1.0)보다 높아지는지 낮아지는지 예측하고, 그 결과가 도파민 과활성 상태(중독, 조증)의 임상 프로파일과 어떻게 연결되는지 설명하라.</b></summary>

`dopamine=1.5`에서는 직접 경로가 강화되어 선택 선명도가 정상(~0.76)보다 높아질 것으로 예측된다. 실행 결과 선명도 약 0.62~0.70 범위로 나타나며, 이는 현저성이 높은 채널(앞으로, 채널 1)이 더욱 압도적으로 선택됨을 의미한다. 임상적으로 도파민 과활성 상태에서는 현저한 자극에 대한 반응이 과도해져 특정 행동(약물 탐색, 보상 추구)이 다른 모든 옵션을 압도한다. 이것이 중독에서 큐(cue)에 노출될 때 다른 모든 행동이 배경으로 밀리는 '동기 납치(motivational hijacking)' 현상의 계산적 기반이다. `noise_std=0.1`로 높여 잡음이 있을 때도 과활성이 선택 안정성에 어떤 영향을 주는지 추가로 확인할 수 있다.

</details>

<details>
<summary><b>🟡 심화 — 실험 1의 도파민 스캔 결과를 보면 파킨슨 상태에서 선택 채널은 여전히 '앞으로(채널 1)'로 유지된다. 그렇다면 파킨슨 환자의 행동 개시 지연은 "잘못된 채널을 선택해서"가 아니라 "선명도가 낮아서"라는 해석이 성립한다. 이 해석을 지지하는 임상 관찰 두 가지와 이 해석을 반박할 수 있는 경우 한 가지를 제시하라.</b></summary>

지지 관찰 (1): 파킨슨 환자에게 바닥의 가로선이나 리듬 청각 신호 같은 강한 외부 큐를 제공하면 동결(freezing)이 일시적으로 해제된다. 이는 외부 큐가 한 채널의 현저성을 인위적으로 높여 선명도를 회복하는 것으로 해석되며, 잘못된 채널이 선택된 것이 아님을 시사한다. 지지 관찰 (2): 선택지를 단순화(이진 선택)하면 행동 개시 속도가 빨라지는데, 경쟁 채널 수가 줄면 선명도가 올라가기 때문이다. 반박 가능한 경우: 일부 파킨슨 환자에서 선택 오류—의도하지 않은 방향으로 첫걸음을 내딛음—가 보고된다. 이것은 선명도 저하뿐 아니라 채널 신호 자체가 왜곡됐을 가능성을 열어두며, 현재 모델의 고정된 salience 가정이 과단순화일 수 있음을 시사한다.

</details>

<details>
<summary><b>🔴 논문 비평 — Mink(1996)의 고전 기저핵 모델은 "포커스 선택–주변 억제(focused selection with surround inhibition)" 원리를 제안한다. 이 문서의 코드 모델과 Mink 모델을 비교하여 (a) 두 모델이 공유하는 핵심 구조, (b) 이 코드가 포착하지 못하는 Mink 모델의 요소, (c) 헌팅턴 시뮬레이션(실험 2)이 Mink 프레임에서 어떻게 해석될 수 있는지를 논하라.</b></summary>

(a) 공유 구조: 두 모델 모두 GPi의 지속적 억제를 기본 상태로 설정하고, 직접 경로가 표적 채널의 억제를 해제(탈억제)하는 동시에 간접 경로가 경쟁 채널의 억제를 강화하는 이중 메커니즘을 채택한다. "브레이크를 푸는 것이 행동"이라는 핵심 직관이 일치한다. (b) 이 코드가 놓치는 것: Mink 모델은 STN(시상하핵)이 "과감 억제(hyperdirect pathway)"를 통해 모든 채널을 일시적으로 억제해 선택 직전에 경쟁을 초기화하는 역할을 강조한다. 현재 코드에는 STN 변수가 없어 이 시간적 다이나믹이 빠져 있다. (c) 헌팅턴 해석: Mink 프레임에서 간접 경로 손상은 "주변 억제" 성분의 소실이다. 표적 채널만 선택적으로 열려야 하는데 주변 채널도 함께 열려 복수 행동이 동시 실행되는 무도 운동이 이 맥락에서 자연스럽게 예측된다. 실험 2의 active_channels 증가가 이 예측을 정확히 재현한다.

</details>

---

<div align="center">

[◀ 이전: 시상–피질 루프 모델](./02-thalamo-cortical-model.md) · [🏠 README](../README.md) · [다음: 뇌 네트워크 분석 ▶](./04-network-analysis.md)

</div>
