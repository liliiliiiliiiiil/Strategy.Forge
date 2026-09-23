"""리포 루트 config.yaml(외부 경로)과 연구별 config.yaml(기준값)을 읽는다."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths() -> dict:
    """외부 폴더 경로. 상대경로(data_dir 등)는 리포 루트 기준으로 푼다."""
    p = ROOT / "config.yaml"
    if not p.exists():
        raise FileNotFoundError("config.yaml이 없습니다. config.example.yaml을 복사해 경로를 고치세요.")
    raw = load_yaml(p)["paths"]
    out = {}
    for k, v in raw.items():
        v = Path(v)
        out[k] = v if v.is_absolute() else ROOT / v
    return out
