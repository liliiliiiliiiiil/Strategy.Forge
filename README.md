# Strategy.Forge

매매 전략 검증 모음. 연구마다 `studies/<이름>/` 폴더를 하나씩 두고, 여러 연구가 같이 쓰는 코드는 `common/`에 둔다.

| 연구 | 질문 | 보고서 |
| --- | --- | --- |
| `studies/rs_breakout` | 52주 신고가 돌파 순간의 RS 점수에 따라 이후 성과가 달라지는가 (20일 고정 보유) | [report.md](studies/rs_breakout/report.md) |
| `studies/rs_breakout` (2단계) | 청산 규칙(손절·20일선·최대 보유)을 넣으면 RS·진입 방식(A·B·C)에 따라 달라지는가 | [report_exit_rules.md](studies/rs_breakout/report_exit_rules.md) |
| `studies/soxx_fear_greed` | SOXX용 Fear & Greed 합성 점수(6개 지표)의 극단 구간 이후 수익률이 무조건부와 다른가 → **종료(검증 실패)** | [results.md](studies/soxx_fear_greed/docs/results.md) |
| `studies/breakout_vs_pullback` | 블로그의 "52주 신고가 돌파 매수 vs 10일선 눌림 매수" 백테스트 수치가 재현되는가 → **코드만 작성, 미실행** | [criteria.md](studies/breakout_vs_pullback/docs/criteria.md) |

## 필요한 참고 폴더 (읽기 전용)

이 리포만으로는 돌지 않는다. 아래 두 폴더가 PC에 있어야 하고, 경로는 `config.yaml`에 적는다.

| 폴더 | 쓰는 것 |
| --- | --- |
| **Stock-Scanner** (GitHub 리포) | `results/*.csv` — 실제로 발송된 후보 목록 (재현 검증용). 판정 로직은 이 리포에 옮겨 구현했고 import하지 않는다 |
| **Trend Following Backtest** (로컬 폴더) | `krx_data/` — 2006~ 전 종목 일봉(상장폐지 포함). `engine/data/local_krx.py`(수정주가 복원), `engine/indicators.py`(RS 공식)를 `sys.path`에 추가해 그대로 import한다 |

두 폴더의 파일은 수정하지 않는다. 엔진을 import할 때도 바이트코드(`__pycache__`)를 쓰지 않게 해 두었다.

## 설치

```bash
python -m venv --system-site-packages .venv
.venv/Scripts/python -m pip install -r requirements.txt
cp config.example.yaml config.yaml   # 그리고 경로 수정
```

## 실행 (rs_breakout)

모든 명령은 리포 루트에서 실행한다. 기준값은 `studies/rs_breakout/config.yaml`에 있다.

```bash
.venv/Scripts/python -m studies.rs_breakout.validate   # 1) 운영 스캐너 재현 검증
.venv/Scripts/python -m studies.rs_breakout.events     # 2) 후보 → 체결 이벤트 (국장·미장)
.venv/Scripts/python -m studies.rs_breakout.analyze    # 3) 구간별 통계 + 히스토그램
.venv/Scripts/python -m studies.rs_breakout.charts     # 4) 사례 차트
.venv/Scripts/python -m studies.rs_breakout.exit_rules    # 5) 2단계: 청산 규칙 매매 (A·B·C, 비용 전/후)
.venv/Scripts/python -m studies.rs_breakout.exit_analyze  # 6) 2단계 통계·판정
.venv/Scripts/python -m studies.rs_breakout.charts --exit # 7) 2단계 사례 차트 12장
.venv/Scripts/python -m pytest tests -q                # 미래참조 검사 (실데이터, 약 3분)
```

미장 가격은 첫 실행 때 yfinance로 받아 `data/us/`에 캐시한다. 산출물은 `output/rs_breakout/`에 쌓이고, 보고서에 쓰는 표·그림만 `studies/rs_breakout/`에 커밋한다.

## 커밋하지 않는 것

`data/`, `output/`, `config.yaml`, `.env` (API 키). `.gitignore` 참조.
