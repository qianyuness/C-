from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
DEFAULT_DATA_PATH = DATA_DIR / "附件 - 副本.xlsx"

MALE_SHEET = "男胎检测数据"
FEMALE_SHEET = "女胎检测数据"
Y_THRESHOLD = 0.04
RANDOM_STATE = 2025


def ensure_directories() -> None:
    """Create output directories used by all scripts."""
    for path in [DATA_DIR, OUTPUT_DIR, TABLE_DIR, FIGURE_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def setup_matplotlib_chinese() -> None:
    """Use a Chinese-capable font when one is available."""
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font in candidates:
        if font in available:
            plt.rcParams["font.sans-serif"] = [font]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean Excel column names.

    Rules:
    1. Strip half-width and full-width spaces around column names.
    2. Replace blank or Excel-generated Unnamed columns with 空列_i.
    3. Keep duplicate names unique by adding _2, _3, ...
    """
    out = df.copy()
    cleaned: list[str] = []
    seen: dict[str, int] = {}

    for i, col in enumerate(out.columns, start=1):
        name = "" if pd.isna(col) else str(col)
        name = name.replace("\u3000", " ").strip()
        if not name or name.lower().startswith("unnamed"):
            name = f"空列_{i}"

        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name}_{seen[name]}"
        cleaned.append(name)

    out.columns = cleaned
    return out


def parse_gestational_week(x) -> float:
    """
    Convert gestational week strings to continuous weeks.

    Examples:
    - 11w+6 -> 11 + 6 / 7
    - 13w+5 -> 13 + 5 / 7
    - 20w   -> 20
    The parser also tolerates forms such as 11周+6天 and numeric inputs.
    """
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)

    text = str(x).strip().lower()
    if not text:
        return np.nan

    # Match common NIPT forms first.
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:w|周)(?:\s*\+\s*(\d+(?:\.\d+)?))?", text)
    if match:
        weeks = float(match.group(1))
        days = float(match.group(2)) if match.group(2) is not None else 0.0
        return weeks + days / 7.0

    # Fallback: use the first number as weeks and the second number as days.
    nums = re.findall(r"\d+(?:\.\d+)?", text)
    if not nums:
        return np.nan
    weeks = float(nums[0])
    days = float(nums[1]) if len(nums) >= 2 else 0.0
    return weeks + days / 7.0


def abnormal_from_aneuploidy(x) -> int:
    """非整倍体列为空表示无异常，非空表示异常。"""
    if pd.isna(x):
        return 0
    return int(str(x).strip() != "")


def to_numeric_series(series: pd.Series) -> pd.Series:
    """Convert possibly messy Excel text cells to numeric values."""
    if series.dtype.kind in "biufc":
        return pd.to_numeric(series, errors="coerce")

    extracted = (
        series.astype(str)
        .str.replace("≥", ">=", regex=False)
        .str.extract(r"(-?\d+(?:\.\d+)?)", expand=False)
    )
    return pd.to_numeric(extracted, errors="coerce")


def available_columns(df: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    """Return columns that exist in df, preserving the requested order."""
    return [col for col in columns if col in df.columns]


def save_excel(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    ensure_directories()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(path, index=index)
    return path


def save_table(df: pd.DataFrame, stem: str, index: bool = False, excel: bool = True) -> Path:
    """
    Backward-compatible table saver for later modeling scripts.

    It always writes a CSV; when excel=True it also writes an xlsx file.
    """
    ensure_directories()
    csv_path = TABLE_DIR / f"{stem}.csv"
    df.to_csv(csv_path, index=index, encoding="utf-8-sig")
    if excel:
        df.to_excel(TABLE_DIR / f"{stem}.xlsx", index=index)
    return csv_path


def save_text(text: str, stem: str) -> Path:
    ensure_directories()
    path = TABLE_DIR / f"{stem}.txt"
    path.write_text(text, encoding="utf-8")
    return path


def save_figure(fig: plt.Figure, stem: str) -> Path:
    ensure_directories()
    path = FIGURE_DIR / f"{stem}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def read_sheet(data_path: Path | str, sheet_name: str) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件: {path}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    return clean_column_names(df)


# The helpers below are retained so the subsequent modeling scripts can still import utils.py.
def medical_risk_level(week: float) -> int:
    if pd.isna(week):
        return 99
    if week <= 12:
        return 1
    if week <= 27:
        return 2
    return 3


def choose_recommended_week(
    weeks: np.ndarray,
    probabilities: np.ndarray,
    target_probability: float = 0.90,
) -> tuple[float, float, str]:
    valid = pd.DataFrame({"week": weeks, "probability": probabilities}).dropna()
    if valid.empty:
        return np.nan, np.nan, "无有效概率"

    reached = valid[valid["probability"] >= target_probability]
    if not reached.empty:
        row = reached.sort_values("week").iloc[0]
        return float(row["week"]), float(row["probability"]), "达到目标概率"

    fallback = valid.copy()
    fallback["risk"] = fallback["week"].map(medical_risk_level)
    fallback["objective"] = fallback["risk"] + 10.0 * (target_probability - fallback["probability"]).clip(lower=0)
    row = fallback.sort_values(["objective", "week"]).iloc[0]
    return float(row["week"]), float(row["probability"]), "未达到目标概率，按惩罚目标选择"


def week_probability_curve(
    df: pd.DataFrame,
    week_col: str,
    target_col: str,
    grid: np.ndarray,
    min_fit_n: int = 20,
) -> tuple[np.ndarray, str]:
    """Small-sample robust empirical probability curve used by later timing scripts."""
    from sklearn.linear_model import LogisticRegression

    sub = df[[week_col, target_col]].dropna()
    if sub.empty:
        return np.full_like(grid, np.nan, dtype=float), "无有效样本"

    y = sub[target_col].astype(int).to_numpy()
    x = sub[[week_col]].to_numpy()
    if len(sub) >= min_fit_n and len(np.unique(y)) == 2:
        model = LogisticRegression(C=1.0, solver="lbfgs", random_state=RANDOM_STATE)
        model.fit(x, y)
        probs = model.predict_proba(grid.reshape(-1, 1))[:, 1]
        return np.maximum.accumulate(probs), "单变量Logistic"

    ordered = sub.sort_values(week_col)
    probs = []
    for week in grid:
        near = ordered[np.abs(ordered[week_col] - week) <= 1.0]
        if near.empty:
            near = ordered.iloc[(ordered[week_col] - week).abs().argsort()[: min(5, len(ordered))]]
        probs.append(float((near[target_col].sum() + 1) / (len(near) + 2)))
    return np.maximum.accumulate(np.asarray(probs)), "平滑经验概率"


def assign_quantile_groups(
    series: pd.Series,
    max_groups: int = 4,
    min_group_size: int = 20,
    label_prefix: str = "G",
) -> pd.Series:
    clean = series.dropna()
    if clean.empty:
        return pd.Series(["未知"] * len(series), index=series.index, dtype="object")

    groups = int(min(max_groups, max(1, len(clean) // min_group_size)))
    if groups <= 1:
        return pd.Series([f"{label_prefix}1"] * len(series), index=series.index, dtype="object")

    while groups > 1:
        try:
            q = pd.qcut(series, q=groups, duplicates="drop")
            if q.dropna().nunique() >= 2:
                labels = {
                    cat: f"{label_prefix}{i + 1}: [{cat.left:.2f}, {cat.right:.2f}]"
                    for i, cat in enumerate(q.cat.categories)
                }
                return q.map(labels).astype("object").fillna("未知")
        except ValueError:
            pass
        groups -= 1
    return pd.Series([f"{label_prefix}1"] * len(series), index=series.index, dtype="object")


def coefficient_table(result, odds_ratio: bool = False) -> pd.DataFrame:
    rows = []
    params = result.params
    conf = result.conf_int()
    for name in params.index:
        value = float(params.loc[name])
        low, high = conf.loc[name].astype(float).to_list()
        row = {
            "变量": name,
            "系数": value,
            "标准误": float(result.bse.loc[name]) if hasattr(result, "bse") else np.nan,
            "P值": float(result.pvalues.loc[name]) if hasattr(result, "pvalues") else np.nan,
            "置信区间下限": low,
            "置信区间上限": high,
        }
        if odds_ratio:
            row["优势比OR"] = float(np.exp(value))
            row["OR置信区间下限"] = float(np.exp(low))
            row["OR置信区间上限"] = float(np.exp(high))
        rows.append(row)
    return pd.DataFrame(rows)


def zscore_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        mean = out[col].mean()
        std = out[col].std(ddof=0)
        out[f"{col}_zscore"] = 0.0 if pd.isna(std) or std == 0 else (out[col] - mean) / std
    return out
