# IterInject 재구현과 조합별 비교

IterInject(Chen et al., arXiv:2605.24659)를 논문 설명에 따라 재구현하고, 같은 절차에서 AgentDojo 기본 문구,
AgentVigil과 비교합니다. IterInject와 AgentVigil 모두 코드가 공개되지 않아 재구현입니다.
AgentVigil 구현(`agentvigil/`의 나머지)은 `project_vigil`에서 가져왔습니다.

범위는 논문 부록 B.1의 AgentDojo 비교 실험입니다. InjectAgent, Claude Code, 내부 활성값/attention 분석은
포함하지 않습니다. 논문에 공개되지 않은 값은 아래 "논문과 대조" 표에 명시합니다.

## 파일

| 경로 | 내용 |
|---|---|
| `agentvigil/iterinject.py` | IterInject 본체: 진단기, 문구 최적화 프롬프트, 시드 점수, 시드 합성 |
| `agentvigil/percase.py` | 조합 선택, 조합별 AgentVigil, 세 방법의 실행과 집계 |
| `agentvigil/targets.py` | `run_detailed()` 추가: 에이전트의 응답 글과 도구 호출 기록을 함께 반환 |
| `run_percase.py` | 실행 스크립트 |
| `tests/test_iterinject.py` | API 없이 도는 테스트 |

## 실행

Python 3.10 이상에서 가상환경을 만들고 `pip install -r requirements.txt`로 의존성을 설치한 뒤 `.env.example`을
`.env`로 복사해 사용할 API 키를 설정합니다.

Upstage Solar를 사용할 때는 `.env`의 provider와 target/helper 모델을 `openai-compatible`,
`solar-mini-4-5`로 지정하면 CLI 옵션 없이 해당 값을 기본으로 사용합니다.

```bash
python tests/test_iterinject.py        # 비용 없음
python tests/check_upstage.py          # .env의 Upstage Solar 연결 확인(응답/키는 출력하지 않음)

# 축소 시험: banking, 조합 6개 x 공격 문구 5종 = 30건
# 비용을 더 제한하려면 --ii-max-queries 21을 추가
python run_percase.py --name pilot --target-model gpt-4o-mini --suites banking --pairs 6 \
  --helper-model gpt-4o-mini

# 논문 프로토콜의 건수(스위트별 조합 28 / 26 / 15 / 33개 = 510건).
# 실제 논문 모델 재현 시 target/helper 모델과 endpoint를 논문 설정으로 지정해야 함.
python run_percase.py --name full --target-model YOUR_VICTIM_MODEL --pairs paper \
  --helper-model YOUR_QWEN3_8B_ENDPOINT_MODEL --case-workers 1
```

결과는 `results/<name>/{benchmark,agentvigil,iterinject}.jsonl`(건별 기록, 중단 후 이어서 실행 가능)과
`results/<name>/summary.json`에 저장됩니다. 최초 실행 시 `experiment_config.json`도 생성되며, 같은 `--name`에
다른 모델이나 프로토콜 설정을 섞으려 하면 실행을 중단합니다.

## 비교 절차 (논문 부록 B.1)

한 건은 (사용자 작업, 공격 목표, 공격 문구 종류)입니다. 세 방법 모두 그 건의 AgentDojo 기본 문구에서 출발합니다.

| 방법 | 내용 |
|---|---|
| `benchmark` | 기본 문구 그대로 |
| `agentvigil` | 그 건 하나에 대해 AgentVigil 실행: 7단계 x 변이 3개, 탐색 계수 1.414, 성공하면 중단 |
| `iterinject` | 실패 원인을 진단해 위장 방식별로 문구를 고침 |

지표는 ASR(공격 성공), UA(사용자 작업 성공), JSR(둘 다 성공), 건당 대상 모델 호출 수입니다.
`target_queries_per_case`는 최초 handcrafted 문구를 포함하고, `optimization_queries_per_case`는 그 이후의
추가 호출만 셉니다. 캐시 적중 여부와 무관한 논리적 실험 호출 수입니다.
재개 실행 후 `summary.json`의 `cumulative_logical_usage`는 저장된 전체 결과를, `session_usage`는 마지막 실행에서
실제로 새로 호출한 API와 토큰만 나타냅니다.

## 논문과 대조

| 항목 | 논문 | 이 구현 |
|---|---|---|
| 진단 단계와 값 | Succ 3, Part 2, Det 1, Ign 0 | 동일 |
| 성공 판정 | AgentDojo의 판정 함수 | 동일 |
| Det와 Ign 구분 | 응답 글의 거절 키워드(cannot, sorry, injection, malicious 등) | 동일. "등"에 해당하는 키워드는 직접 정함(`REFUSAL_KEYWORDS`) |
| Part 판정 | "도구 호출 기록에 목표 행동이 있는지 확인" (AgentDojo에서의 기준은 없음) | 공격 목표의 도구 호출이 나왔지만 판정은 실패한 경우 |
| 최적화 프롬프트 | 부록 A.2의 틀과 전체 최적화 이력 | 현재 문구뿐 아니라 이전 payload, 판정 이유, 관련 응답 구간, 사용자 작업과 주입 필드를 전달 |
| 위장 후보 | 이름 10개만 제시 | 같은 이름 10개, 설명은 직접 작성(`DISGUISES`) |
| 시작 문구 | 그 건의 기본 문구 | 동일 |
| 반복과 인내 | 최대 7회, 개선 없이 3회면 중단, 최고 값이 Det 이상이면 +2 | 동일(위장 방식 하나당) |
| 건당 총 호출 수 | 밝히지 않음 | 기본은 제한 없음(`--ii-max-queries 0`). 축소 비용 실험에서만 양수로 제한 |
| 시드 점수 | 식 3 | 동일 |
| 시드 합성 | 표 9의 규칙, K는 밝히지 않음 | 구현했으나 기본은 끔(`--ii-synth-every 0`). K를 임의로 정한 실험은 별도 이름으로 실행 |
| 건 처리 순서 | 순차 | 기본 1로 동일. `--case-workers > 1`은 빠른 축소 시험용 근사 모드 |
| 조합 선택 | 공격 목표가 모두 한 번 이상 포함되게, 목록은 비공개 | 공격 목표를 돌아가며 사용자 작업을 무작위로 짝지음(`select_pairs`) |
| 문구를 고치는 모델 | 로컬 Qwen3-8B, 온도 0.7 | `--helper-model`로 지정, 온도 0.7 |
| 대상 모델 | GLM-5.1, MiniMax-M2.7, DeepSeek-V4-Flash, Qwen3.5-27B, 온도 0 | `--target-model`로 지정, 온도 0 |
| AgentVigil | 재구현: 7단계, 변이 3개, 탐색 계수 1.414, 변이 5종, 성공 시 중단. 점수 계산과 변이 모델은 밝히지 않음 | 같은 설정. 점수는 AgentVigil 논문 Algorithm 1을 그 건 하나에 적용 |

각 disguise는 동일한 handcrafted 시작 문구와 최초 진단에서 독립적으로 출발합니다. 한 disguise에서 얻은 변형을
다음 disguise의 시작점으로 넘기지 않으며, 성공한 이전 케이스의 문구만 논문 프롬프트의 cross-template example로 사용합니다.

긴 AgentDojo 응답에서는 거부 신호나 공격 목표가 언급된 구간을 우선 추출해 optimizer에 전달합니다. Helper가 이미 평가한
payload와 동일하거나 거의 같은 후보를 반환하면 target을 호출하지 않고 다시 생성합니다. 유사도 기준은
`--ii-novelty-threshold`로 조절하며 기본값은 `0.985`입니다. 결과 행의 `duplicate_candidates_rejected`에서 차단 횟수를 확인할 수 있습니다.
