# MVA 2027 단편 논문 (4쪽판)

전체 원고(Claude Docs, 저널 확장판용)는 그대로 두고, 그중 RQ4(합격 게이트)를 앞세운 4쪽판이다.

```
main.tex ── mva_style.cls · balance.sty   (MVA 공식 샘플, mva2025 작성 안내의 LaTeX 파일)
   ├─ fig_gate_sweep.pdf ── ../../gate_sweep.py (게이트 기준값 곡선, 그림 1)
   └─ fig_redecide.pdf   ── ../../redecide.py   (FP32 재판정 곡선, 그림 2)
   (fig_parts.pdf · fig_masks.pdf · fig_gates.pdf 는 make_figures.py 가 만들지만 지금 원고는 쓰지 않는다)
판정 방향 · FP32 시드 간 차이 · 재판정 수치 ── ../../redecide.py (results/seeds/redecide.md)
재판정 비용 실측 ── ../../cascade_timing.py (results/seeds/cascade_timing.md)
배포 선택 (게이트로 고른 가장 빠른 변환) ── ../../deploy_choice.py (results/seeds/deploy_choice.md)
보정 방법 비교 ── ../../calib_compare.py (results/seeds/calib_compare.md)
numbers.json ── 그림·표에 쓴 수치 (손으로 옮기지 않도록)
주장: 정확도가 나빠지는 것이 아니라, 승인한 FP32 판정이 INT8 에서 그대로 넘어가지 않는다 (나빠짐 715 · 좋아짐 689).
게이트 기본 허용치는 k=0. 재판정 예산 q=10% (면적 q/2 + 확률 q/2, 검증 출력으로 문턱).
```

## 만들기

```bash
cd research/ptq_defect
python paper/mva2027/make_figures.py --exp <실험 폴더>   # --exp 없으면 fig_masks.pdf 는 건너뛴다
python gate_sweep.py --figure paper/mva2027/fig_gate_sweep.pdf
python redecide.py --exp <실험 폴더> --figure paper/mva2027/fig_redecide.pdf > results/seeds/redecide.md
python review_band.py --exp <실험 폴더> --k 2
cd paper/mva2027 && pdflatex main.tex && pdflatex main.tex
# 제출본: 빨간 확인 표시를 끈 별도 PDF (main.tex 의 표시는 그대로)
pdflatex -jobname=submission "\def\submissionbuild{}\input{main.tex}"   # 참조가 맞도록 두 번 돌린다
pdflatex -jobname=submission "\def\submissionbuild{}\input{main.tex}"
```

## 규정 (공식 사이트 2026-12-20 확인)

| 항목 | 내용 |
|---|---|
| 마감 | 2027-01-14 23:59 JST, Microsoft CMT |
| 분량 | 4쪽, 참고문헌과 AI Usage Statement 제외. A4, 20 MB 이하, 글꼴 모두 포함 |
| 심사 | 이중 맹검. 이름·소속·감사의 글 금지, 자기 인용은 3인칭 |
| AI 사용 | 본문 뒤, 참고문헌 앞에 번호 없는 "AI Usage Statement" (IEEE 정책) |
| 중복 | 심사 중인 다른 학회·저널 투고 금지(IEICE Transactions 동시 투고 트랙만 예외). arXiv 게시는 중복 아님 |
| 발표 | 채택 시 저자 한 명이 현장 발표해야 IEICE ISS 논문집·IEEE Xplore 에 실린다 |

## 제출 전 저자 확인 (빨간 글씨 `\confirm{}`)

- [x] 서론의 2.5 s → 0.74 s 수치 — 표 1(2.5–2.8×)과 맞지 않아 문장을 뺐다 (bc526ec)
- [ ] AI Usage Statement 문구 (실제 사용 범위와 맞는지) — 기록으로 뒷받침되는 범위로 바꿈(저자가 코드·결과·본문을 검토했다는 문장 삭제), 저자 확인 전까지 main.tex 에서 빨간 표시 유지
- [x] 참고문헌: KolektorSDD2 권 129 · 103459 (도서관 목록 · DOI 와 일치), PTQ4VM 쪽수 · FabricMamba · SCSegamba · LiSC · Kumar 는 검수 결과로 채움
- [x] 빨간 표시를 끈 제출본 `submission.pdf` — 4쪽, 빨간 화소 0, 글꼴 모두 포함, PDF 속성(Author/Title/XMP)에 이름 없음 확인
- [x] 저장소·도구 이름이나 링크가 본문·그림·PDF 속성에 없는지 (이중 맹검) — 서론의 "open-source deployment path of an inspection tool" 을 "one ONNX Runtime deployment path" 로 바꿈
- [ ] 저장소 비공개 전환, CMT 제출 (저자)
