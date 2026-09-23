"""Trend Following Backtest 엔진 import 래퍼.

엔진의 `local_krx.py`(수정주가 복원)와 `indicators.py`(RS 공식)는 테스트로 검증된 코드라
복사하지 않고 config.yaml의 경로를 sys.path에 추가해 그대로 쓴다.

그 폴더는 읽기 전용이다. import가 `__pycache__`를 쓰지 않도록 바이트코드 기록을 끄고,
`engine.config`의 기본 KRX 경로(다른 PC 기준)는 쓰지 않고 호출마다 krx_dir을 넘긴다.
"""
import sys

from common.config import paths


def _ensure_path() -> None:
    root = str(paths()["tfb_root"])
    if root not in sys.path:
        sys.dont_write_bytecode = True
        sys.path.insert(0, root)


def local_krx():
    _ensure_path()
    from engine.data import local_krx as m
    return m


def indicators():
    _ensure_path()
    from engine import indicators as m
    return m
