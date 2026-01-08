# src/hsf/utils/results_io.py

import json
from pathlib import Path
from typing import Any, Dict, List, Iterable, Tuple, Optional


Record = Dict[str, Any]


def load_jsonl(path: str) -> List[Record]:
    """
    读取 metrics.jsonl，返回记录列表（每行一个 dict）。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    records: List[Record] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    records.append(rec)
            except json.JSONDecodeError:
                # 忽略坏行，必要时可以在这里 print warning
                continue
    return records


def filter_records(records: Iterable[Record], **conds: Any) -> List[Record]:
    """
    简单条件过滤。
    例如：filter_records(records, variant="hsf", phase="phaseB")
    会保留所有 rec["variant"] == "hsf" 且 rec["phase"] == "phaseB" 的记录。
    """
    out: List[Record] = []
    for r in records:
        ok = True
        for k, v in conds.items():
            if k not in r or r[k] != v:
                ok = False
                break
        if ok:
            out.append(r)
    return out


def group_by(records: Iterable[Record], key: str) -> Dict[Any, List[Record]]:
    """
    按某个字段分组，例如 group_by(records, "variant") -> {variant_value: [records]}。
    """
    groups: Dict[Any, List[Record]] = {}
    for r in records:
        if key not in r:
            continue
        v = r[key]
        groups.setdefault(v, []).append(r)
    return groups


def sort_by(records: Iterable[Record], key: str) -> List[Record]:
    """
    按某个 key 排序，不存在该 key 的记录排最后。
    """
    def _key(r: Record) -> Tuple[int, Any]:
        if key not in r:
            return (1, None)
        return (0, r[key])

    return sorted(records, key=_key)


def get_last_by(records: Iterable[Record], key: str) -> Optional[Record]:
    """
    按 key 排序后返回最后一个记录，例如按 epoch 排序取最后一轮。
    """
    sorted_recs = sort_by(records, key)
    if not sorted_recs:
        return None
    return sorted_recs[-1]
