# dockmd — design notes

Why each stage is built the way it is, and every defect found while building it.
Written in Korean as a working record; the README is the entry point.

These notes are deliberately specific: measured numbers, the exact failure each
guard was shown to catch, and what is still unverified. They exist so a later
session does not re-litigate settled questions or re-introduce a fixed bug.

---

GPCR 대상 **peptide / small-molecule 도킹 + MD 시뮬레이션** 파이프라인.

실험 효능 데이터를 이미 갖고 있을 때, 그것을 **설명하는 구조적 특징**을 찾고
그 특징을 바꿀 **변이**를 고르는 것이 목적이다. de-novo 예측이 아니다.


## 설치

```bash
pip install -e .
```

단계별 외부 도구(AF3/Boltz, SurfDock, Rosetta, GROMACS, AIMNet2, pmx)는
의존성이 충돌하므로 **각자의 conda 환경에서 외부 프로세스로 호출**한다.
환경 이름은 `config/*.yaml` 의 `envs:` 에서 지정한다.

## 구조

```
dockmd/
├── cli.py             단계 순서·배선의 단일 정의처
├── config.py          YAML 로딩 + CLI 오버라이드 + 사전 검증
├── receptor.py        타깃별 사실의 단일 공급원 (BW↔resid, 체인 역할)
├── structure/
│   ├── cofold.py              AF3 / Boltz-2 / Chai-1 / RFAA 다중 모델 예측
│   ├── dock.py                smina 도킹 (깔때기 1단), 교차 도킹 strip
│   ├── extract.py
│   ├── fix.py                 PDBFixer, 이황화 결합
│   ├── pose_select.py         포즈 추출·평가·선택 + 앙상블 수렴 판정
│   ├── refine_mlip.py         AIMNet2 포켓 정밀화    [공통]
│   ├── refine_redock.py       SurfDock 재도킹        [저분자 전용]
│   ├── refine_relax.py        Rosetta FastRelax      [공통]
│   └── superpose.py           겹침·제자리 RMSD 의 단일 구현 (Kabsch 한 곳)
├── validate/
│   ├── pose_validity.py       PoseBusters / MolProbity 포즈 타당성
│   ├── sqm_score.py           SQM 포즈 재채점 (xtb/GFN2)
│   ├── structure_compare.py   비교 함수 원본 (AST 검증 사본)
│   └── vs_experimental.py     실험 구조 대조 (펩타이드는 체인으로)
├── analysis/
│   ├── aggregate.py           여러 리간드 × 효능 대조 (다중 검정 보정)
│   ├── fingerprint.py         ProLIF 상호작용 지문
│   ├── mmgbsa.py              MM-GBSA/PBSA — gmx_MMPBSA 래퍼
│   ├── rrcs.py                RRCS / ΔRRCS — 활성화 정량화
│   ├── trajectory.py          궤적 공통 지표 + 프레임별 원자료 저장
│   └── water.py               포켓 물 분석
├── dynamics/          membrane_md, rest2(REST2 REMD), qc
├── fep/
│   ├── analyse.py
│   ├── apo_builder.py         apo 다리 빌더 (리간드 제거)
│   ├── cycle.py               열역학 순환 — 분해 지점 정의
│   ├── endpoint.py            MM-PB/GBSA 선별 층 (FEP 앞단 필터)
│   ├── ligand_rbfe.py         저분자 유사체 RBFE (PyAutoFEP 래핑)
│   ├── pmx_protein.py         pmx 단백질 변이 FEP 준비·분석
│   ├── topology_splice.py     하이브리드 topology 교체
│   └── strip/                 성분 제거 11단계 구현 (decompose.py 가 호출)
├── ternary/
│   ├── chains.py              체인 역할 판정 (BW 앵커 조회) + receptor.json 에 원자수 기록
│   └── decompose.py           성분 제거 일반화 (strip/ 11단계를 순서대로 호출)
├── core/              gpcrdb.py (BW 넘버링 조회)
├── mutate/            spec.py (변이 명세 BW↔resid), hybrid.py (하이브리드 생성)
```

## 파이프라인

```
1단계  cofold → pose_select → vs_exp
2단계  fix → dock → pose_check → refine_redock → refine_relax → refine_mlip → sqm_score
3단계  membrane_md → qc → mmgbsa → traj → rrcs → rest2
4단계  dockmd fep — 변이 ΔΔG. `dockmd run` 에 없는 **수동 절차**다.
       리간드를 떼는 친화도 갈래: mutate.spec → mutate.hybrid →
       fep.topology_splice → fep.apo_builder → fep.pmx_protein
       Gα 를 떼는 커플링 갈래: ternary.decompose + fep/strip/ (11단계)
집계   dockmd aggregate   (여러 실행 × 효능 데이터)
```

`dockmd plan --config <cfg>` 가 리간드 타입과 설정에 맞춰 실제로 돌 단계만
표시한다. 단계 순서는 `cli.py` 의 `STAGES` 한 곳에서만 정의된다.

| 성격 | 뜻 |
|---|---|
| `pose_source` | 이 단계가 포즈 앙상블을 새로 만든다 (`pose_select`, `dock`) |
| `per_pose` | 포즈마다 독립적으로 돈다 |
| `requires_ligand` | 리간드가 없으면 **실행 전에 거부**한다 |
| `filters_poses` | 탈락한 포즈를 떨구고 실행은 잇는다 (`pose_check`) |
| `optional` | `stages.enable` 또는 `--enable` 로 켠다 |

★ `membrane_md` 앞에는 **수동 게이트**가 있다. CHARMM-GUI 막 삽입은 포즈마다
한 번씩 사람이 해야 하므로, 게이트가 포즈 목록과 `charmm_dir_per_pose` 양식을
출력하고 종료코드 2 로 멈춘다.


## 리간드 타입별 경로

| 단계 | small_molecule | peptide (~20잔기) |
|---|---|---|
| cofold | 포켓 확보용 | 포즈까지 신뢰 |
| pose_select | 물리 점수 + PoseBusters | cofolding confidence |
| refine_redock | **수행** | 건너뜀 |
| refine_relax / refine_mlip | 공통 | 공통 |
| 리간드 파라미터 | GAFF2/OpenFF 필요 | 불필요 (단백질 FF) |
| FEP 경로 | ligand_rbfe | pmx_protein |

## 포즈 앙상블

단일 포즈를 주장하지 않는다. 매몰 포켓에서는 MD 안정성이 약한 검증이므로
(틀린 포즈도 갇힌다) 앙상블을 끌고 가며 단계마다 줄인다.

```
cofold 16 → refine 5 → md 3 → fep 2
```

결론이 모든 포즈에서 일치하는지를 보고한다.

### 단계별 축소와 포즈별 디렉터리

```
cofold n_cofold → [pose_select] → n_refine → [refine_mlip] → n_md → [fep] → n_fep
```

* 포즈별 단계는 `<stage>/<pose_id>/` 아래에서 독립적으로 돈다.
* 축소 시 순위는 `sqm_score` 결과가 있으면 그것으로, 없으면 포즈 ID 순서로 매긴다.
* CHARMM-GUI 막 삽입은 **포즈마다 한 번씩** 필요하다. 게이트가 포즈 목록과
  설정에 넣을 `charmm_dir_per_pose` 양식을 함께 출력한다.

### 합의 기준 — 수용체로 겹친 뒤 제자리 RMSD (2026-12-16)

합의 판정에 쓰는 겹침·제자리 RMSD 구현은 `dockmd/structure/superpose.py`
**한 곳**에만 둔다. `cofold` 와 `pose_select` 가 각자 구현했을 때 회전 규약을
한쪽에서 틀렸고, 겹침이 전혀 되지 않은 채로 그럴듯한 숫자가 나왔다.
(`refine_mlip.kabsch_rmsd` 는 시행 간 클러스터링용의 별개 구현이다. 규약은
맞고 — 검증함 — 반환되는 회전행렬·평행이동은 어디서도 쓰이지 않는다.)

- **골격 비교**는 수용체 CA 를 *공통 잔기 번호*로 짝지어 겹친다. 앞에서부터
  인덱스로 자르면(`[:min_len]`) 잔기 수가 하나만 달라도 사슬 전체가 한 칸씩
  밀린다. 실측으로 동일 구조가 1.92 Å 으로 나왔다.
- **체인은 이름이 아니라 잔기 수로 찾는다.** `'A'` 로 못박으면 모델마다 체인
  라벨이 달라질 때 엉뚱한 사슬을 비교한다. 실측 13.47 Å.
- **펩타이드 경로의 순위 기준은 펩타이드 제자리 RMSD** 다. 수용체 골격만 보면
  펩타이드가 20 Å 떨어진 배치도 0.00 Å 으로 집계된다. AF3 우선 승격도 같은
  지표로 판정한다.
- **조용히 넘어가면 안 되는 세 가지**를 `consensus_info.json` 에 남기고 경고한다.
  - `conformational_split`: 모델이 두 입체구조로 갈림. 평균 RMSD 만 보면 두 무리가
    서로를 상쇄해 모두 비슷해진다 — 실측으로 무리 사이 2.1 Å 인데 평균의 전체
    폭은 0.017 Å 였다.
  - 최악 쌍 불일치 (≥ 2 Å): 모델이 3개라 분기 판정이 안 돌 때도 알린다.
  - 박빙 (1·2위 차 < 0.1 Å): 대표 선택이 사실상 임의임. 모델 3개 이상에서만
    판정한다 — 2개면 평균이 구조적으로 같아 매번 뜬다.

## 서열 입력과 복합체 프리셋

서열은 **YAML 에 직접 붙여 넣는다.** UniProt 의 Sequence 항목을 그대로 복사하면 되고,
위치 번호와 공백이 섞여 들어와도 입력 단계에서 정리된다(`dockmd/sequences.py`).

```yaml
target:
  name: OR51E2
  kind: or                      # or 이면 complex.preset=golf 가 자동 적용
  sequence: |
    MDSSHSTLVQ FLLLGLSHRP HLERILFVLV ...

complex:
  preset: golf                  # config/complexes.yaml 의 블록
  partners: {}                  # 직접 적으면 프리셋보다 우선
```

### OR 에서 Golf 를 함께 접는 이유

Golf 가 세포내 쪽에서 수용체를 **holo 형태로 고정**한다. 그래서 포켓이 열린 채 유지되고,
리간드는 cofold 에 넣지 않고 그 포켓에 **도킹**한다. 리간드 없이 접으면 매몰형 OR 포켓이
닫혀 버려서 나중에 리간드가 들어가지 못한다.

따라서 경로가 리간드 종류로 갈린다.

| | cofold 의 역할 | 리간드 포즈의 출처 |
|---|---|---|
| 소분자 | 골격 + 열린 포켓 (Golf 가 고정) | 도킹 (`refine_redock`) |
| 펩타이드 | 골격 + 펩타이드 포즈 동시 | cofold (20-mer 는 도킹 문제가 아님) |

### 서열 검증

조용히 틀리는 입력을 입구에서 막는다. 길이가 틀어지면 BW 번호가 어긋나고, 그러면
변이가 엉뚱한 잔기에 들어가고 엉뚱한 체인이 삭제된다.

* 위치 번호·공백·줄바꿈·FASTA 헤더 제거
* 아미노산이 아닌 문자 거부 (표가 섞여 들어간 경우)
* **핵산 서열 거부** — A/T/G/C 는 전부 아미노산 기호이기도 해서(Ala Thr Gly Cys)
  문자 검사만으로는 CDS 가 통과한다. 길이 30 초과 + 그 여섯 글자만 쓰면 거부한다.
* 서열 중간의 종결 기호 `*` 거부 (두 서열이 이어 붙은 경우)
* 역할별 길이 경고 — 기존 Golf arm 은 full-length Gα 381잔기였다. mini-G 를 붙여 넣으면
  경고가 뜬다 (cofold 도움말이 mini-Gs 를 말하지만 실제 계는 full-length 였다)

### 하위 프로세스와 PYTHONPATH

각 단계는 `cwd=<출력 디렉터리>` 에서 `python -m dockmd.…` 로 돈다. 그래서 CLI 가
저장소 루트를 `PYTHONPATH` 로 넘긴다. 이게 없으면 `pip install -e .` 를 하지 않은
상태에서 **모든 단계가 `No module named 'dockmd'` 로 실패한다.**

## 1단계 — 골격 구조

목표는 **골격과 포켓**이지 리간드 포즈가 아니다.

| | cofold 에 들어가는 것 | 리간드 포즈의 출처 |
|---|---|---|
| 소분자 | 수용체 + 파트너 (리간드 **없음**) | 도킹 (`refine_redock`) |
| 펩타이드 | 수용체 + 파트너 + 펩타이드 | cofold |

### 소분자에서 리간드를 빼는 이유

1. **비교 가능성** — 리간드를 넣고 접으면 리간드마다 수용체를 새로 예측하게 되고,
   리간드 A 와 B 의 차이에 수용체 예측의 차이가 섞인다. 효능 순위가 목적이면 치명적이다.
   빼면 하나의 수용체에 모든 리간드를 도킹하므로 차이가 리간드에서만 온다.
2. **오류 전파** — cofolding 된 리간드가 엉뚱한 포켓에 앉으면 포켓이 그 오류를 따라
   모양이 잡히고, 거기 도킹하면 오류를 물려받는다.
3. **앙상블 신호** — 리간드가 없으면 모델 간 불일치가 골격·포켓에서만 오므로
   앙상블 분산이 측정하려던 것을 실제로 측정한다.

포켓이 닫히지 않는 근거는 **Golf** 다. Golf 가 세포내 쪽에서 수용체를 holo 형태로
고정하므로 리간드 없이도 포켓이 열려 있다. 그래서 `complex.preset: golf` 가
소분자 경로의 전제다.

반대 근거는 유도적합이다. Golf 가 고정하는 것은 전역 활성 상태이고, 포켓 내부 곁사슬은
리간드가 있어야 제 자리를 잡을 수 있다. 리간드 없이 접은 포켓이 너무 좁게 패킹되면
도킹이 들어가지 않는다(교차도킹 페널티). 켜려면 `cofold.include_ligand: true`.

**이것은 측정 가능하다.** 8F76 이 OR51E2-Golf holo 실험 구조이므로,
리간드 없이 접고 → propionate 를 도킹하고 → `vs_exp` 로 실험 리간드 포즈와 RMSD 를 보면
OR 에서 이 경로가 성립하는지 확정된다.

### 구조 신뢰도 — 실험 구조가 있을 때와 없을 때

    있음   실험 구조와의 RMSD 가 신뢰도다 (`vs_exp` 단계). 앙상블 분산은 참고.
    없음   앙상블 분산만 남는다. 모델들이 일치한다는 것은 **같은 답을 냈다는** 뜻이지
           **맞았다는** 뜻이 아니다 — 같은 학습 데이터에서 같이 틀릴 수 있다.

```yaml
target:
  experimental_structure: /data/8f76.pdb   # 있으면 경로, 없으면 비워 둠
validation:
  exp_cutoffs: {backbone_rmsd: 3.0, binding_site_rmsd: 2.5,
                ligand_rmsd: 2.0, sequence_identity: 95.0}
```

`vs_exp` 가 계산하는 것:

* 항상 — 서열 오프셋·동일성, **골격 C-alpha RMSD**
* 리간드가 양쪽 구조에 있을 때만 — 결합부위 RMSD, 리간드 RMSD

리간드 없이 골격만 접은 1단계에서는 뒤의 둘이 계산되지 않는 것이 정상이고,
판정은 `scope: backbone_only` 로 나온다. 측정되지 않은 항목을 통과로 치지 않되,
**해당 없는** 항목 때문에 영원히 `incomplete` 가 되지도 않는다.

de March 2024 의 OR51E2/propionate 핵심 잔기(R6x59) 분석은 이 저장소에 없다.
그것을 담고 있던 `analysis/exp_vs_pred.py` 는 수용체별 하드코딩 표를 참조하고
비교 함수가 `validate/structure_compare.py` 로 이미 옮겨져 있어 삭제했다(2026-12-16).
같은 분석이 필요하면 `receptor.json` 의 BW 매핑으로 잔기를 지목해 새로 쓰면 된다.

## 2단계 — 포즈 깔때기

Glide 의 설계를 무료 도구로 조립한 것이다. 싼 필터로 넓게 뽑고, 비싼 필터로 좁힌다.

| 단 | 하는 일 | 도구 | Glide 의 대응 |
|---|---|---|---|
| 1 | 리간드를 포켓에 넣고 포즈 N개 | `dock` (smina) | 격자 탐색 + GlideScore |
| 2 | 수용체와의 충돌 해소 | `refine_relax` (Rosetta) | OPLS 최소화 |
| 3 | 포켓 곁사슬·리간드 정밀화 | `refine_mlip` (AIMNet2) | OPLS 최소화 |
| 4 | 포즈 재순위 | `sqm_score` (xtb GFN2) | Emodel 과 GlideScore 의 분리 |
| — | conformer 앙상블 | `dock --n-conformers` | LigPrep / ConfGen |

2단과 4단은 리간드 종류에 따라 **기본으로 켜진다**(`stages.enable` 로 변경). 예측 포켓에
도킹하면 포즈가 수용체와 충돌하고, 그 충돌을 풀지 않으면 다음 단이 틀린 포즈를 받는다 —
GPCR 문헌에서 Glide 실패의 94.9% 가 심한 충돌을 동반했다.

`refine_mlip` 은 백본을 완전히 고정하고 포켓 곁사슬만 최적화하므로 **곁사슬 충돌**은 풀지만
**백본 충돌**은 풀지 못한다. 백본이 틀린 경우는 1단계의 `vs_exp` 에서 걸러야 한다.

### 도킹 박스 중심

```
1. docking.center                  좌표를 직접 준 경우
2. 실험 구조의 리간드 중심          GPCR 문헌이 Glide 그리드를 만들 때 쓴 방식
3. docking.pocket_bw 잔기 중심      BW 로 포켓을 정의한 경우
4. 없으면 거부                      추측하면 엉뚱한 포켓에 도킹되고 하류가 조용히 틀린다
```

### 포즈 장부

소분자에서 포즈의 출발점은 `pose_select` 가 아니라 **`dock`** 이다. pose_select 가 주는 것은
리간드 없는 **수용체 모델들**이고, 리간드 포즈는 그 각각에 도킹해서 생긴다. 그래서 풀이
(수용체 모델 수 x 포즈 수) 로 늘어나고, 포즈 ID 에 `<수용체>__<도킹포즈>` 로 출처를 남긴다 —
포즈 간 차이가 리간드 때문인지 수용체 때문인지 구별해야 하기 때문이다.

축소는 **수용체 모델별로 층화**한다. 순위 상위 N 개를 그냥 자르면 한 수용체 모델의 포즈가
전부를 차지할 수 있고, 그러면 수용체 앙상블을 끌고 온 이유가 사라진다.

```
cofold → pose_select  수용체 모델 N개 → n_refine 로 축소
      → fix → dock    모델마다 포즈 M개 → 풀 N x M → n_refine 로 층화 축소
      → relax → mlip  → n_md 로 층화 축소 → sqm_score → membrane_md
```

### 리간드 유무 관문

소분자인데 입력 구조에 리간드가 없으면 `refine_mlip`·`membrane_md`·`sqm_score` 가
**서브프로세스를 띄우기 전에** 멈춘다. 이 관문이 없으면 `refine_mlip` 이
"No ligand detected" 경고만 내고 통과해 **리간드 없는 계가 막 MD 까지 간다**.

## 포즈 타당성 검사 (2026-12-16)

`dockmd/validate/pose_validity.py`, 깔때기에서 `dock` 바로 뒤의 `pose_check` 단계.
요구사항 C 를 실제로 집행한다 — 그전까지 `validation.require_posebusters: "all"` 은
설정에만 있고 **config 밖에서 읽는 곳이 0 곳**이었다. 설정은 전 항목 필수라고
선언하는데 아무것도 검사하지 않는, 이 저장소가 이름 붙인 '자기 증명 가드' 상태.

- **소분자**: PoseBusters `dock` 구성 22개 항목. 같은 리간드의 실험 구조를
  `validation.reference_ligand_sdf` 로 주면 `redock` 구성이 되어 RMSD 항목이 붙는다.
- **펩타이드**: PoseBusters 는 소분자용이라 쓸 수 없다. 기하는 **MolProbity** 가 맡고
  (`validation.molprobity_engine`, 기본 `auto`), 포켓 검사는 여기서 한다.
  - MolProbity 를 쓰는 이유: 충돌을 수소까지 붙여 전원자 접촉으로 잰다. clashscore 가
    wwPDB 표준 지표인 이유다. 내장 검사는 중원자 vdW 합 × 0.75 근사라 덜 민감하다.
  - 프로그램을 **따로** 돌린다 (`phenix.clashscore` 등, 없으면 `molprobity.*` 후보).
    `phenix.molprobity` 하나로 묶으면 참조 분포가 없을 때 전부 날아간다 — cctbx-base
    2025.11 단독으로 실측 확인했다 (molprobity.molprobity: 참조 분포 없음,
    molprobity.clashscore: probe 바이너리 없음, clashscore2: monomer library 없음).
    Phenix 설치본에는 셋 다 들어 있다.
  - 출력은 `--json` 으로 받는다. 다섯 프로그램 모두 지원하고, 검증 클래스에
    `as_JSON()` 이 있다. 텍스트 형식은 판마다 바뀐다.
  - **MolProbity 가 없으면 내장 근사로 물러서되 `engine` 을 결과에 남긴다.** 거친
    근사로 통과한 것이 정식 검증을 통과한 것으로 보이면 안 된다.
  - 내장 검사: 사슬 연속성 (CA-CA 3.4-4.2 Å), 펩타이드 결합 길이 (1.20-1.50 Å),
    내부 충돌, **수용체와의 충돌**, 수용체에 닿기는 하는가 (최소거리 ≤ 5 Å).
  - **MolProbity 가 대신 못 하는 것**: 포켓 안에 있는가. 기하가 완벽한 채로 20 Å
    떨어진 펩타이드에 만점을 준다. `contacts_receptor` 를 남겨 둔 이유다.
  - **전역 clashscore 는 게이트가 아니다.** 수용체 내부의 원래 충돌과 계면 충돌을
    섞으므로 '이 포즈가 충돌하는가' 의 답이 아니다. 참고 수치로만 적고, 포즈 판정은
    계면 충돌로 한다. MolProbity 로 포즈별 충돌을 판정하려면 clashscore JSON 의
    충돌 목록에서 펩타이드 원자가 낀 것만 걸러야 한다.
  - 미해결: ramachandran / rotamer / cis_peptide 는 JSON 스키마를 확인하지 못해
    `not_evaluated` 로 둔다 (`pose_validity.py` 의 `TODO(MolProbity JSON 스키마)`).
    JSON 파일 경로는 `details["molprobity_json_files"]` 에 남으므로, MolProbity 가
    도는 기계에서 그 파일을 열어 판정 코드로 바꾸면 된다.
- **세 상태를 가른다: 통과 / 실패 / 미평가.** 미평가는 통과로 세지 않는다. CA 만 있는
  구조는 결합 길이를 잴 수 없으므로 `pass` 가 아니라 `incomplete` 이고, 무엇을 재지
  못했는지 JSON 에 남는다.
- **`np.False_ is False` 는 거짓이다.** PoseBusters 는 numpy 불리언을 돌려주므로
  `value is False` 로 판정하면 **모든 실패가 통과로 집계된다**. 이 모듈을 만들며 실제로
  한 번 밟았다. 판정은 `_tristate` 만 거친다.
- **탈락한 포즈는 떨구되 실행은 잇는다** (`Stage.filters_poses`). 포즈 하나가 실패했다고
  전체를 멈추면 앙상블의 의미가 없다. 전부 탈락하면 멈춘다. 종료코드로 `fail`(1) 과
  `incomplete`(3) 을 가르므로, 판정하지 못한 포즈는 탈락시키지 않고 경고만 남긴다.
- `pass` 가 도달 가능한지도 확인했다. 늘 실패하는 게이트는 늘 통과하는 것만큼 쓸모없다.

### 타당성 검사가 답하지 않는 것

PoseBusters 와 MolProbity 는 **"이 구조가 물리적으로 가능한가"** 를 본다.
**"이게 실제 결합 포즈인가" 는 보지 않는다.** 화학적으로 완벽하고 충돌 없는 포즈가
엉뚱한 포켓에 앉아 있어도 둘 다 통과한다 — Zhang 2026 의 253건 중 55건이 그 경우다
(포켓 중심이 5 Å 이상 어긋남). 필요조건이지 충분조건이 아니다.

실제 포즈인지는 아래 둘이 답한다.

**실험 구조가 있을 때 — `vs_exp`**
- 소분자: 리간드 RMSD + 결합부위 RMSD (`resname` 으로 찾는다)
- 펩타이드: `--peptide-chain` 으로 **체인**을 줘야 한다. 펩타이드는 표준 아미노산
  잔기라 `resname` 으로 안 걸린다. 주지 않으면 리간드 지표가 모두 '해당 없음' 이
  되고 `judge` 가 그 항목을 기준에서 빼므로, **9 Å 어긋난 펩타이드가 골격만으로
  '통과'** 가 된다 (실측 확인). 수용체로 겹친 뒤 제자리 RMSD 로 재며
  (`superpose.inplace_rmsd`), 잔기 번호는 `pred_resid = exp_resid + offset` 규약을
  적용한다 — 빼먹으면 공통 잔기 0 개로 조용히 비교 불가가 된다.

**실험 구조가 없을 때 — 앙상블 수렴 (`validation.pose_rmsd_cutoff`)**
`pose_select` 가 집행하고 `pose_consensus.json` 에 남긴다.
**평균이 아니라 최대 쌍거리**로 판정한다. 평균은 두 무리로 갈린 앙상블을 가린다 —
cofold 에서 실측으로 무리 사이 2.1 Å 인데 평균의 전체 폭은 0.017 Å 였다.
수렴하지 않으면 경고한다: 실험 구조가 없다면 앙상블 일치가 유일한 신뢰도 근거이므로,
그 상태의 대표 포즈 하나를 믿고 뒤 단계를 쌓으면 안 된다.

### 교차 도킹 — 다른 리간드가 결합해 있던 실험 구조에 도킹

```yaml
docking:
  receptor_source: experimental   # 기본은 cofold
  strip_resname: PRP              # 실험 구조에 결합해 있는 리간드
  reference_resname: PRP          # 박스 중심을 읽을 resname
```

`dock.py` 가 떼기 전 구조에서 박스 중심을 먼저 읽고(떼고 나면 중심을 못 찾는다)
`apo_builder.strip_ligand` 로 떼어낸 뒤 **그 수용체에** 도킹한다. 결과 `poses.json` 에
`cross_docking` 항목이 남는다 — 나중에 RMSD 가 나쁠 때 그 한 줄이 답이다.

주의 두 가지:
- resname 하나가 두 일을 하지 않게 갈랐다. 실험 구조 '안' 리간드(`reference_resname`)와
  도킹할 리간드(`ligand.resname`)는 교차 도킹에서 서로 다르다. 재도킹에서만 같다.
- 수용체가 하나이므로 cofold 포즈 앙상블이 수용체로 쓰이지 않는다. 포즈마다 같은
  도킹이 반복되므로 `--structure` 나 `--from dock` 을 쓰라고 설정 검증이 경고한다.
- 곁사슬이 원래 리간드 모양으로 굳어 있다. 문헌상 교차 도킹은 같은 리간드 재도킹보다
  정확도가 크게 떨어지므로(`docs/docking-benchmark-review.md`), `pose_check` 의 충돌
  항목이 주된 판별 수단이 된다.

## 3단계 — MD 궤적 · 결합 자유에너지 · 활성화 정량화 (2026-12-16)

CHARMM-GUI 막 삽입 → 생산 MD 뒤의 분석. 어떤 지표를 넣을지는 문헌에서 정했다.

| 모듈 | 내는 것 |
|---|---|
| `analysis/mmgbsa.py` | MM-GBSA/PBSA ΔG, 항별·잔기별 분해, 실험값 상관 |
| `analysis/trajectory.py` | 골격 RMSD, 리간드 제자리 RMSD, 잔기별·나선별 RMSF, 접촉 빈도, 수소결합 점유율, Rg |
| `analysis/rrcs.py` | 보존된 활성화 경로 34쌍의 RRCS / ΔRRCS |

### 문헌이 정한 기본값

- **GB 를 기본으로, 막 유전상수 7.0.** 막단백질 포함 벤치마크에서 MM/GBSA 가
  정확도·강건성·계산량 모두에서 권고됐고 정확도는 FEP 에 필적한다. 포켓이 지질과
  잔기에 둘러싸이므로 막·내부 유전상수가 둘 다 중요하며, 3 보다 큰 막 유전상수가
  대부분의 계에서 유리했다 (Wang 2022). 7.0 은 Amber 매뉴얼 권고값.
- **엔트로피는 꺼 둔다.** 분해항에 엔트로피를 더했더니 실험값과의 상관이 오히려
  떨어졌다 (Sevim 2026, 프리프린트).
- **분해항을 독립으로 읽지 말 것.** 정전기↔극성 용매화, 반데르발스↔비극성
  용매화가 강하게 상관하고(둘 다 계면 매몰을 반영) PC1 하나가 분산의 약 71% 를
  설명한다. 그래서 항은 보고하되 상관 구조를 함께 적고, **잔기별 분해**를 더
  정보량 있는 축으로 둔다. OR1A1 연구도 잔기별 에너지와 접촉 빈도를 나란히 놓아
  서로를 교차 검증했다 (Liu 2025).
- **RMSF 는 TM 나선별로 묶어** 본다 (Liu 2025 의 방식).
- **리간드 RMSD 는 수용체로 겹친 뒤 제자리**로 잰다. 리간드만 겹치면 포켓을
  벗어난 이동이 상쇄된다 — 실측으로, 리간드가 프레임당 1.5 Å 씩 빠져나가
  마지막에 10.50 Å 떨어진 궤적에서 수용체 골격 RMSD 는 0.0000 Å 였다.

### 집계 — 효능을 설명하는 구조적 특징 찾기

```bash
dockmd aggregate --run propionate=runs/prop --run acetate=runs/ace ... \
  --experimental efficacy.json --output aggregate.json
```

여러 리간드·변이의 실행 결과를 모아 효능과 대조한다. 단계가 아니라 별도 명령인
이유는 집계가 실행 하나가 아니라 여러 실행을 가로지르기 때문이다.

두 축을 본다.

1. **계 전체 지표** — ΔG_bind, 항별 에너지, 접촉 잔기 수, 수소결합, RMSD, ΔRRCS
2. **잔기별 지표** — 접촉 빈도와 MM-GBSA 잔기 기여를 리간드마다 모아,
   **어느 잔기의 접촉·기여가 효능을 따라가는지**를 잔기별로 상관낸다.
   구조적 특징을 짚으려면 이쪽이다.

#### 세 가지를 감추지 않는다

**EC50 은 역가이지 친화도가 아니다.** MM-GBSA 는 결합 친화도를 추정하는데,
작용제의 EC50 에는 친화도와 효능(활성화·커플링)이 함께 들어간다. 그래서
ΔG_calc 대 pEC50 의 상관은 '역가가 친화도를 따라간다' 는 가정 위에 서며, 작용제
에서 그 가정은 보장되지 않는다. 기본 판정은 **순위 상관**이고, 절대값 비교는
`--exp-kind delta_g_exp` 로 실험 ΔG 를 줄 때만 한다.

**다중 검정을 보정한다.** 리간드 5~10개에 지표 수십 개를 대조하면 우연한 상관이
반드시 나온다. 검정 수를 세고, **순열 검정**으로 p 를 내고(표본이 작아 정규 근사
p 는 쓰지 않는다. 리간드 8개 이하는 전수 순열), Benjamini-Hochberg 로 보정한
`q_bh` 를 함께 보고한다. 보정 후에도 남는 것이 없다면 그것은 '상관이 없다' 가
아니라 **'이 표본으로는 가려낼 수 없다'** 이다.

**없는 값은 0 이 아니라 제외한다.** 어떤 리간드에 mmgbsa 결과가 없으면 그 지표의
n 이 줄 뿐, 0 으로 채워 상관에 들어가지 않는다.

실측 확인: 리간드 6개에 신호를 심고(잔기 109 의 접촉·기여와 ΔG 가 효능을 따라감)
돌렸더니 잔기 109 접촉이 rho=+1.000, q=0.044 로 남고, 잡음으로 둔 잔기 112·258 은
q≈0.99~1.00 으로 걸러졌다. mmgbsa 를 지운 리간드 하나 때문에 ΔG 관련 지표는
n=5, 궤적 지표는 n=6 으로 갈렸다.

### 저장되는 것 — 사후 분석의 재료

요약 JSON 만 남기면 사후 분석을 할 수 없다. 그래서 각 단계 디렉터리에 원자료를
함께 쓴다.

| 파일 | 내용 |
|---|---|
| `traj/frames.npz` | 프레임별 골격 RMSD · 리간드 제자리 RMSD · Rg, 잔기별 RMSF, **CA 좌표 (프레임 x 잔기 x 3)**, 접촉 행렬 (잔기 x 리간드원자), 프레임별 접촉 (프레임 x 잔기) |
| `traj/contact_matrix.csv` | 잔기 x 리간드원자 접촉 빈도 — Liu 2025 의 heatmap 을 그릴 수 있는 형태 |
| `traj/hbonds.csv` | 수소결합 전체 (JSON 에는 상위 50개만) |
| `mmgbsa/mmgbsa_per_frame.npz` | 프레임별 에너지 항 |
| `mmgbsa/FINAL_*_MMPBSA.csv` | gmx_MMPBSA 원본 — 잔기별 분해 전체 (JSON 에는 상위 N개만, `truncated_in_json` 으로 표시) |

이것으로 할 수 있는 사후 분석 (실측 확인):
- **구간을 다시 잘라** RMSF 재계산 — 전체 구간은 파이프라인 값을 정확히 재현하고
  (0.6582 Å), 뒤 절반만은 다른 값(0.6307 Å)이 나온다.
- **평형화 구간을 버리고** MM-GBSA 다시 평균 — 첫 프레임을 버리니 −42.200 →
  −43.000 kcal/mol.
- **리간드 원자 단위 접촉** — 잔기별로 접으면 사라지는 축.
- **접촉의 시간 변화** — 빈도로 접으면 '언제 닿았는가' 가 사라진다.

두 가지 규칙을 지킨다. 비교하지 못한 프레임의 리간드 RMSD 는 **0 이 아니라 NaN**
이다(0 은 '완벽히 제자리' 로 읽힌다). JSON 이 잘린 목록을 실을 때는 전체 파일의
경로와 `truncated_in_json` 을 함께 적는다.

### RRCS — 활성화를 연속값으로

Zhou 2019 가 class A GPCR 234개 구조에서 찾은 34개 잔기 쌍. 접촉의 유무가 아니라
세기를 재므로 곁사슬 재배치까지 잡히고, **'이 구조가 얼마나 활성형에 가까운가'
를 연속값으로** 준다 — 효능 데이터를 설명하는 구조적 특징을 찾는 데 쓸 형태다.
DRY ionic lock, PIF/toggle switch, Na+ pocket, NPxxY 등은 이름을 붙여 보고한다.

규칙 두 가지를 구현에 반영했다. 서열에서 4잔기 이내로 가까운 쌍은 **곁사슬
중원자만** 센다(골격은 활성화 중 거의 변하지 않아 변화와 무관한 상수에 묻힌다).
ΔRRCS 에서 어느 한쪽이 없는 쌍은 **0 이 아니라 None** 이다(0 으로 두면 재지 못한
쌍이 '안정된 쌍' 으로 보고된다).

**미해결**: 접촉 점수의 거리 임계값을 확인하지 못했다. Zhou 2019 는
"plateau-linear-plateau" 라고만 쓰고 수치는 Figure 2—figure supplement 1a 와
GPCR–CoINPocket 에 둔다. 본문·PMC 어디에도 없고 GPCRana 논문은 전문이 열리지
않았다. 기본값(3.23 / 4.63)은 **널리 쓰이는 값이지 논문에서 확인한 값이 아니며**,
쓴 값이 결과 JSON 에 남는다. 다만 리간드·변이 비교에서 알고 싶은 것은 *같은
임계값으로 계산한 ΔRRCS 의 순위*이므로, 임계값이 달라도 순위 비교는 성립한다.
논문 절대값과 나란히 놓을 때만 문제가 되며, 그때는 `--contact-score-verified`
와 함께 확인한 값을 넣으면 된다.

## 변이 자유에너지 (FEP)

```
ΔΔG_binding = ΔG_mut(holo) − ΔG_mut(apo)
```

- **apo 는 따로 예측하지 않는다.** 검증된 holo에서 리간드만 제거하고
  재용매화·중화·topology 재작성 후 더 길게 재평형화한다.
- 변이는 `pmx mutate` 가 **하이브리드 잔기**로 만든다. Rosetta는 누락 원자 복원용.
- `pmx mutate --keep_resid` 와 **체인 ID 필수** (기본값은 잔기를 1번부터 재번호하므로
  다중 체인 시스템에서 변이가 엉뚱한 잔기에 들어간다).
- pmx는 단백질 외 분자를 버리므로, 막 시스템은
  단백질만 추출 → 하이브리드 생성 → 체인별 `.itp` 를 원래 `topol.top` 에 교체하는
  방식으로 지질·리간드 섹션을 보존한다.

## 변이 자유에너지 — 전체 경로

```
mutate/spec.py        변이 명세. BW(5x43) ↔ (chain, resid), 전하변화 분류
       ↓              pmx 3열 파일: "A 205 ALA"   ※ --keep_resid 필수
mutate/hybrid.py      pmx mutate → pdb2gmx → pmx gentop (B-state 채우기)
       ↓              체인별 *_Protein_chain_X.itp 산출
fep/topology_splice   막 topol.top 의 단백질 itp 만 교체 (지질·리간드 보존)
       ↓
fep/apo_builder       holo 에서 리간드 제거 → 잔여 전하 중화 → topol 파생
       ↓              ※ apo 를 따로 예측하지 않는다
fep/pmx_protein setup 4다리 × N반복 디렉터리 + mdp + run_fep.sh 생성
       ↓              (실제 MD 는 클러스터)
fep/analyse           BAR/Crooks, 일 분포 겹침 진단
       ↓
fep/cycle             ΔΔG = ΔG_mut(holo) − ΔG_mut(apo), 포즈 간 부호 일관성
```

`dockmd fep --config <cfg>` 가 이 순서를 명령까지 포함해 출력한다.

### 결정적 항목 (놓치면 조용히 틀린다)

| 항목 | 왜 |
|---|---|
| `pmx mutate --keep_resid` + 체인 ID | 기본값은 잔기를 1번부터 재번호 → 다중 체인에서 변이가 엉뚱한 잔기에 들어감 |
| `pmx gentop` | B-state 를 채우는 단계. 빠뜨리면 변환이 일어나지 않음 |
| 스냅샷은 `.trr` | `.xtc` 에는 속도가 없어 평형 앙상블을 대표하지 못함 |
| `sc-coul = yes` | 쿨롱 soft-core. 없으면 끝점 특이점으로 일 값 발산 |
| 일 분포 겹침 | 겹치지 않으면 전이가 너무 빠른 것 → `transition_ps` 를 늘림 |
| apo 재평형화 > holo | 폐쇄형 포켓은 리간드가 빠지면 무너지고 이완이 느림 |
| 전하 변화 변이 | Ewald 유한크기 보정 또는 공동 연금술 이온 필요 → 별도 프로토콜 |

### 보고 수위

예측 구조 기반 FEP 에서 방어 가능한 주장은 절대 ΔΔG 값이 아니라 **분류와 순위**다.
`cycle.py` 의 임계값 1 kcal/mol 미만은 `indistinguishable` 로 분류하고,
포즈마다 부호가 뒤집히면 `pose_dependent` 로 표시해 결론에서 제외한다.

## 공통 기반 (타깃 무관)

타깃 특이 정보는 **전부 `receptor.json` 한 곳**에 있다. 타깃을 바꾸는 일 = 그 파일을
새로 만드는 일, 그뿐이다. 하류 모듈은 resid 를 직접 쓰지 않고 BW 로 묻는다.

```
dockmd/receptor.py            BW↔resid, 체인 역할 선언, 리간드 식별자
dockmd/ternary/chains.py      체인 식별 — 수용체는 BW 앵커 조회, 나머지는 선언+검증
dockmd/ternary/decompose.py   구성요소 하나를 떼고 상자를 재유효화
```

### BW 표기

세 형식이 섞여 들어오며 전부 정규형 `"3.50"` 으로 받는다.
`"3x50"`(사용자·mutate.spec) · `"3.50x50"`(core.gpcrdb 출력) · `"3.50"`.

### 왜 receptor.json 으로 굳히는가

BW 할당은 서열·PDB·모티프에 따라 달라질 수 있다. strip 단계와 지표 단계가 각자 다시
할당하면 **서로 다른 잔기를 R3.50 으로 믿고도 아무 오류 없이 끝난다.** 재현성이 아니라
정합성을 위해 한 번 할당한 매핑을 파일로 굳히고 이후 단계는 그 파일만 읽는다.

### 분해 — 무엇을 떼느냐가 ΔΔG 의 의미를 정한다

| 떼는 것 | 모듈 | ΔΔG 의 의미 |
|---|---|---|
| 리간드 | `fep/apo_builder.py` | 변이의 **친화도** 효과 |
| Gα | `ternary/decompose.py` + `fep/strip/` | 변이의 **커플링** 효과 (효능에 인접) |

같은 pmx 기계(`fep/cycle.py`)가 둘 다 처리한다. `partition="ligand" | "gprotein"` 으로
구별하며, 그 값이 결과 문자열에 실린다 — 커플링 ΔΔG 에 "binding" 라벨이 붙지 않도록.

커플링 ΔΔG 는 효능이 아니다. 효능이 알려진 변이체로 검증(holdout)하기 전에는 외삽이다.

### 복구된 strip 순서 (2026-12-16)

이 순서는 원래 `build_golffree_arms.sh` 에 있었고 **그 파일은 저장소에 없다.** 각 모듈의
usage 서명과 산출물 이름에서 데이터 흐름을 따라 복구한 13단계를 `decompose.py` 에
적어 두었다. 복구이지 원본이 아니므로 처음 돌릴 때 단계별 산출물을 확인할 것.
`python -m dockmd.ternary.decompose plan --receptor receptor.json --role g_alpha` 로 출력된다.

그 전에 체인 역할과 원자수를 부모 구조에서 한 번 기록해 두어야 한다(2026-12-16 추가).
```
python -m dockmd.ternary.chains --receptor receptor.json --structure parent.gro --record
```
`decompose.strip_env()` 가 그 원자수를 `GOLFFREE_GA_ATOMS` 로 넘긴다. 기록이 없으면
크기 검사를 건너뛴다는 경고만 뜨고 지나가므로, 지울 체인이 맞는지 확인되지 않는다.

또한 strip 모듈 7개(`strip_build`, `strip_fillvoid`, `strip_neutralise`, `strip_index`,
`strip_topol`, `void_audit`, `resolvate_test`)는 함수도 `if __name__` 가드도 없이 최상단에서
`sys.argv` 를 읽는다. 서브프로세스로는 돌지만 **import 하면 즉시 실행된다.**
`decompose.py` 는 서브프로세스로 구동하므로 당장은 문제가 없다.

### 타깃 일반화가 공짜였던 이유

`strip_chains.py` 가 이미 `GOLFFREE_REC_RESID` / `GOLFFREE_REC_RESNAME` /
`GOLFFREE_GA_ATOMS` 환경변수 오버라이드를 받게 돼 있었다. `decompose.strip_env()` 가
Receptor 정의에서 그 값을 계산해 환경에 넣으므로 **strip 모듈은 한 줄도 고치지 않았다.**

남은 타깃 의존성은 고치지 않았고 고칠 필요도 없다 — "수용체가 첫 원자 블록" 전제와
하류 인덱스 이동량은 둘 다 실패할 수 있는 가드로 지켜지므로 전제가 깨지면 멈춘다.

## 실행 워크플로

단계 순서는 `dockmd/cli.py` 의 `STAGES` **한 곳에서만** 정의된다. phase 번호는 쓰지 않는다.

```
cofold ─ pose_select ─[sqm_score]─ fix ─[refine_redock]─[refine_relax]─ refine_mlip
                                                                            │
                                            ★ CHARMM-GUI 막 삽입 (수동 게이트)
                                                                            │
                                               membrane_md ─ qc ─ rest2
```

* `[...]` 는 선택 단계 — `--enable` 로 켠다.
* `refine_redock` 은 `ligand.type=small_molecule` 일 때만 적용된다(펩타이드는 재도킹하지 않음).
* **`refine_mlip`(AIMNet2) 은 막 삽입 _전_** 에 돈다. 기존 셸의 실제 순서가 그렇다.
* `membrane_md` 앞에서 `membrane.charmm_dir` 가 비어 있으면 안내를 출력하고 **exit 2** 로 멈춘다.
  CHARMM-GUI 작업 후 `--from membrane_md` 로 이어서 돌린다.

```bash
dockmd plan    --config config/example.yaml          # 실행될 단계만 출력
dockmd run     --config config/example.yaml
dockmd run     --config config/example.yaml --from membrane_md
dockmd run     --config config/example.yaml --from refine_mlip --structure fixed.pdb
dockmd analyse --config config/example.yaml --topology sys.gro --trajectory prod.xtc
dockmd fep     --config config/example.yaml          # 구현 현황 출력
```

`--set key.path=value` 로 설정을 덮어쓸 수 있다 (예: `--set md.prod_ns=500`).

### conda 환경

`cofold` 와 `refine_redock` 은 모듈 내부에서 `conda run -n ...` 을 직접 호출하므로
CLI 가 다시 감싸지 않는다. `envs:` 설정은 `uses_env` 가 지정된 단계
(`refine_mlip`, `membrane_md`, `qc`, `rest2`, `sqm_score`) 에만 적용된다.

### 아직 연결되지 않은 것

| 단계 | 상태 |
|---|---|
| `refine_redock`(SurfDock), `refine_relax`(Rosetta) | 모듈은 있으나 기존 셸 흐름에 없었음 → 선택 단계로 노출 |
| `fep/strip/` | OR51E2-Golf 하드코딩(`resid 124 and name CA`)이 남아 있다. `apo_builder.py` 가 일반화 버전이므로, strip 계열은 참고용 |
| ablation | `refine_mlip` 있이/없이 benchmark 비교 (양자 단계 정당화) |
| `validate/` | PoseBusters, 오르토스테릭 포켓 판정, `dockmd benchmark` |

## 분석·선별 계층 (2026-12 추가)

직접 구현하는 대신 확립된 도구를 재사용한다.

| 모듈 | 외부 도구 | 쓰는 자리 |
|---|---|---|
| `analysis/fingerprint.py` | ProLIF | 변이 효과 보고의 **1차 지표**. Δscore 대신 lost/gained 접촉 |
| `analysis/water.py` | MDAnalysis only | 탈용매화, apo 재평형화 수렴 판정(물 개수 평탄역) |
| `fep/endpoint.py` | gmx_MMPBSA | FEP 앞단 필터. **순위·부호만** 쓰고 절대값은 보고하지 않는다 |
| `fep/ligand_rbfe.py` | PyAutoFEP | 저분자 유사체 시리즈. pmx 는 단백질·펩타이드 잔기 변이 담당 |
| `validate/sqm_score.py` | xtb (GFN2) | 포즈 게이트 보강. 절단 포켓 근사라 **같은 수용체의 포즈끼리만** 비교 |

의존성 설치:

```bash
conda install -c conda-forge prolif mdanalysis gmx_mmpbsa xtb
# PyAutoFEP 은 별도: https://github.com/luancarvalhomartins/PyAutoFEP
```

### 아직 하지 않은 것: ablation

`refine_mlip`(AIMNet2) 단계가 값을 하는지는 **있이/없이 benchmark 를 돌려
실험 구조 대비 포즈 RMSD 를 비교**해야 입증된다. 두 경로가 이미 다 있으므로
benchmark 2회분 비용이면 된다. 이게 없으면 "왜 양자 단계를 넣었나"에 답할 근거가 없다.

## 검증 우선순위

구조 예측 기반 FEP는 **포즈와 포켓 정확도**가 지배한다(전역 골격 오차는 이중 차이에서
상쇄된다). 따라서 신규 타깃에 쓰기 전에 실험 구조가 있는 사례로 회귀 테스트를 통과해야 한다.

지금 있는 것은 `target.experimental_structure` 에 실험 구조를 주면 `vs_exp` 단계가
골격·리간드·펩타이드 RMSD 를 기준과 대조하는 것까지다. **self-docking 회귀 테스트는
아직 없다** (남은 작업의 `dockmd benchmark`). 예전 README 는 `validation.reference_pdb`
를 지정하면 돈다고 적었으나 그런 설정 키는 코드에 없었다.

예측 구조 기반에서 방어 가능한 주장은 절대 ΔΔG 값이 아니라 **분류와 순위**다.

## 남은 작업

**빈 판정 자리** — 설정이 선언하는데 코드가 읽지 않거나, 재지 못해 `not_evaluated`
로 둔 것. 읽히는 척해서 없는 것보다 나쁘므로 따로 센다.

| 항목 | 내용 |
|---|---|
| MolProbity JSON 스키마 | `pose_validity.py` 의 `TODO(MolProbity JSON 스키마)`. ramachandran / rotamer / cis_peptide 가 `not_evaluated` 다. JSON 파일 경로는 `details["molprobity_json_files"]` 에 남으므로 MolProbity 가 도는 기계에서 열어 보고 판정 코드로 바꿀 것 |
| 포즈별 충돌 판정 | 전역 clashscore 는 수용체 내부의 원래 충돌과 계면 충돌을 섞으므로 게이트가 아니다. clashscore JSON 의 충돌 목록에서 펩타이드·리간드 원자가 낀 것만 걸러야 한다 |
| RRCS 접촉 점수 임계값 | 논문 본문에 수치가 없어 확인하지 못했다. 같은 임계값으로 계산한 ΔRRCS 의 순위 비교는 성립하지만 절대값은 확인이 필요하다 (`--contact-score-verified`) |
| 오르토스테릭 포켓 판정 | 요구사항 C 중 유일하게 남은 것. PoseBusters 전 항목과 포즈 간 RMSD 분산은 들어갔다 |
| 포즈 앙상블 폭 게이트 | 집계가 포즈를 평균으로 접는다. `delta_g_bind_spread` 로 폭을 기록하지만, 폭이 큰 리간드를 상관에서 빼거나 경고할 기준이 없다 — cofold 에서 평균이 이봉분포를 가렸던 것과 같은 문제다 |

**아직 돌려보지 않은 것**

| 항목 | 내용 |
|---|---|
| 실데이터 실행 | `consensus_info.json`, `native_poses.json`, `pose_validity.json` 어디에도 없다. 지금까지의 검증은 전부 합성 데이터와 dry-run 이다 |
| smina 플래그 | 실제 설치본에 대조된 적이 없다. 명령 문자열이 맞는지는 설치된 기계에서 확인해야 한다 |
| 8F76 측정 | 리간드 없이 cofold → 도킹 → `vs_exp` RMSD. OR 에서 smina 가 쓸 만한지, 그리고 새로 넣은 검사들이 실제 구조에서 거짓 양성·음성을 내지 않는지를 한꺼번에 본다 |

**정리**

| 항목 | 내용 |
|---|---|
| `dockmd benchmark` | self-docking 회귀 테스트와 세션마다 손으로 돌리던 검증을 명령으로 묶기 |
| `structure/plddt.py` | 범용 pLDDT 추출기. 원본은 OR 이름·경로가 하드코딩되어 있었고 `papers/` 와 함께 삭제됐다 |

## 타깃별 분석 (공통 기반 아님)

Golf 계면 지표(접촉 4.5 Å, 면적 프록시 6 Å, α5tip–R3.50 클램프, ICL2→Golf 삽입 깊이),
AHD 경첩각, 효능 사다리 통계는 OR51E2+Golf 전용이다. ICL2 는 BW 로 옮길 수 있지만
Golf 쪽 잔기 번호에는 BW 체계가 없다. 특정 타깃에서 필요해질 때 그 타깃에 맞춰 옮긴다.

원본이 있던 `papers/or51e2_temporal/` 는 삭제됐다. 공통 기반이 참조하지 않는 것을 확인한 뒤였다.
