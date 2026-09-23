"""数据加载与预处理"""
import hashlib
import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_data(input_path: str, cfg: dict) -> pd.DataFrame:
    """加载专利数据，支持单文件、多文件、目录"""
    p = Path(input_path)
    files = _resolve_files(p)
    frames = []
    for f in files:
        df = _read_single(f, cfg)
        frames.append(df)
    if not frames:
        raise ValueError(f"未找到可加载的数据文件: {input_path}")
    data = pd.concat(frames, ignore_index=True)
    data = _normalize_columns(data, cfg)
    _validate_required(data, cfg)
    data = _dedup_by_id(data)
    data = _clean_text(data)
    return data


def _resolve_files(p: Path) -> list[Path]:
    if p.is_file():
        return [p]
    if p.is_dir():
        exts = {".xlsx", ".xls", ".csv"}
        return sorted(f for f in p.iterdir() if f.suffix.lower() in exts)
    raise FileNotFoundError(f"路径不存在: {p}")


def _read_single(f: Path, cfg: dict) -> pd.DataFrame:
    suffix = f.suffix.lower()
    if suffix == ".csv":
        for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
            try:
                return pd.read_csv(f, encoding=enc, dtype=str)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        raise ValueError(f"无法解码 CSV: {f}")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(f, dtype=str, engine="openpyxl" if suffix == ".xlsx" else None)
    raise ValueError(f"不支持的文件格式: {suffix}")


def _normalize_columns(data: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    col_map = cfg.get("columns", {})
    rename = {v: k for k, v in col_map.items() if v in data.columns}
    data = data.rename(columns=rename)
    return data


def _validate_required(data: pd.DataFrame, cfg: dict):
    required = ["id", "title", "abstract", "claims"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"数据缺少必需列: {missing}。请在 config.yaml columns 中映射这些列。")


def _dedup_by_id(data: pd.DataFrame) -> pd.DataFrame:
    dup_mask = data.duplicated(subset=["id"], keep="first")
    n_dup = dup_mask.sum()
    if n_dup > 0:
        logger.warning(f"发现 {n_dup} 条 id 重复记录，保留首条")
        data = data[~dup_mask].copy()
    return data.reset_index(drop=True)


def _clean_text(data: pd.DataFrame) -> pd.DataFrame:
    text_cols = ["title", "abstract", "claims"]
    for col in text_cols:
        if col in data.columns:
            data[col] = data[col].apply(_clean_single_text)
    return data


def _clean_single_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # 去除首尾包裹引号（CSV 导出常见）
    text = text.strip()
    if text.startswith('"') and text.endswith('"') and len(text) > 1:
        text = text[1:-1]
    # 去 HTML 标签
    text = re.sub(r"<[^>]+>", "", text)
    # 全角空格统一
    text = text.replace("　", " ")
    # 多空白合并（保留换行符，否则权项切分会失败）
    text = re.sub(r"[^\S\n]+", " ", text)
    # 多个连续换行合并为一个
    text = re.sub(r"\n{2,}", "\n", text)
    # 统一换行符
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def dedup_by_family(data: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """按族去重，返回去重后的 DataFrame 和 {族id: [全部成员申请号]} 映射"""
    # 注意：load_data() 已把原始列名映射为内部名（见 _normalize_columns），
    # 因此这里必须用内部名判断，否则会永远跳过族去重。
    cfg_cols = cfg.get("columns", {})
    family_col = "family_id" if cfg_cols.get("family_id") else None
    app_no_col = "application_no" if cfg_cols.get("application_no") else None

    if not family_col or family_col not in data.columns:
        logger.info("未配置 family_id 列，跳过族去重")
        return data, {}

    if not app_no_col or app_no_col not in data.columns:
        logger.warning("未配置 application_no 列，族展开将无法生成申请号清单")
        return data, {}

    family_map: dict[str, list[str]] = {}
    for _, row in data.iterrows():
        fid = row.get(family_col)
        app_no = row.get(app_no_col, "")
        if pd.notna(fid) and str(fid).strip():
            fid = str(fid).strip()
            family_map.setdefault(fid, []).append(str(app_no).strip())

    # 每族保留一条：优先法律状态含"授权/实质审查"，同级取申请号最小
    legal_col = "legal_status"
    invalid_kw = cfg.get("legal_status_invalid_keywords", [])

    def _pick_representative(group: pd.DataFrame) -> int:
        preferred_mask = group[legal_col].apply(
            lambda x: isinstance(x, str) and any(k in x for k in ["授权", "实质审查"])
        ) if legal_col in group.columns else pd.Series([False] * len(group))

        candidates = group[preferred_mask] if preferred_mask.any() else group
        if app_no_col in candidates.columns:
            idx = candidates[app_no_col].idxmin()
        else:
            idx = candidates.index[0]
        return idx

    keep_idx = data.groupby(family_col, dropna=False).apply(_pick_representative)
    result = data.loc[keep_idx].copy()
    removed = len(data) - len(result)
    if removed > 0:
        logger.info(f"族去重：{len(data)} → {len(result)}（去除 {removed} 件）")
    return result, family_map


def filter_invalid_legal_status(data: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按法律状态过滤失效件，返回 (有效件, 失效件)"""
    legal_col = "legal_status"
    if legal_col not in data.columns:
        return data, pd.DataFrame(columns=data.columns)

    invalid_kw = cfg.get("legal_status_invalid_keywords", [])
    if not invalid_kw:
        return data, pd.DataFrame(columns=data.columns)

    mask = data[legal_col].apply(
        lambda x: isinstance(x, str) and any(k in x for k in invalid_kw)
    )
    invalid = data[mask].copy()
    valid = data[~mask].copy()
    if len(invalid) > 0:
        logger.info(f"法律状态失效跳过: {len(invalid)} 件")
    return valid, invalid


def compute_input_hash(row: pd.Series) -> str:
    """计算输入摘要哈希（SHA-256 前 8 位）"""
    parts = f"{row.get('id','')}|{row.get('title','')}|{row.get('abstract','')}|{row.get('claims','')}"
    return hashlib.sha256(parts.encode("utf-8")).hexdigest()[:8]
