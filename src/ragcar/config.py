"""Carga de configuración YAML con sobrescritura por claves con puntos (p. ej. 'retrieval.top_k')."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = "configs/base.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def get_dotted(cfg: dict, key: str, default: Any = None) -> Any:
    node: Any = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def with_overrides(cfg: dict, overrides: dict[str, Any]) -> dict:
    new = copy.deepcopy(cfg)
    for k, v in overrides.items():
        set_dotted(new, k, v)
    return new


def resolve(path: str | Path) -> Path:
    """Rutas relativas se interpretan desde la raíz del repo."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
