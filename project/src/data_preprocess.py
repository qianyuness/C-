from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import (
    DEFAULT_DATA_PATH,
    FEMALE_SHEET,
    FIGURE_DIR,
    MALE_SHEET,
    TABLE_DIR,
    Y_THRESHOLD,
    abnormal_from_aneuploidy,
    available_columns,
    ensure_directories,
    parse_gestational_week,
    read_sheet,
    save_figure,
    save_table,
    setup_matplotlib_chinese,
    to_numeric_series,
)


NUMERIC_COLUMNS = [
    "年龄",
    "身高",
    "体重",
    "检测抽血次数",
    "孕妇BMI",
    "原始读段数",
    "在参考基因组上比对的比例",
    "重复读段的比例",
    "唯一比对的读段数",
    "GC含量",
    "13号染色体的Z值",
    "18号染色体的Z值",
    "21号染色体的Z值",
    "X染色体的Z值",
    "Y染色体的Z值",
    "Y染色体浓度",
    "X染色体浓度",
    "13号染色体的GC含量",
    "18号染色体的GC含量",
    "21号染色体的GC含量",
    "被过滤掉读段数的比例",
    "怀孕次数",
    "生产次数",
]


def load_data(data_path: Path | str = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取男胎和女胎两个工作表，并保留未建模筛选的原始记录。"""
    male_raw = read_sheet(data_path, MALE_SHEET)
    female_raw = read_sheet(data_path, FEMALE_SHEET)
    return male_raw, female_raw


def normalize_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert known numeric columns to numeric dtype.

    Missing values are intentionally kept. For small samples, deleting all rows with any
    missing value would waste information; each later model should filter only its own
    core variables before fitting.
    """
    out = df.copy()
    for col in available_columns(out, NUMERIC_COLUMNS):
        out[col] = to_numeric_series(out[col])

    if ("孕妇BMI" not in out.columns or out["孕妇BMI"].isna().all()) and {"身高", "体重"}.issubset(out.columns):
        height_m = out["身高"] / 100.0
        out["孕妇BMI"] = out["体重"] / np.square(height_m)

    return out


def preprocess_male(male_raw: pd.DataFrame) -> pd.DataFrame:
    """男胎数据预处理：新增孕周数和Y达标，不整体删除缺失行。"""
    male = normalize_numeric_columns(male_raw)
    if "检测孕周" not in male.columns:
        raise KeyError("男胎数据缺少列：检测孕周")
    if "Y染色体浓度" not in male.columns:
        raise KeyError("男胎数据缺少列：Y染色体浓度")

    male["孕周数"] = male["检测孕周"].map(parse_gestational_week)
    male["Y达标"] = (male["Y染色体浓度"] >= Y_THRESHOLD).astype("Int64")

    # Compatibility aliases for later modeling scripts.
    male["Y浓度达标"] = male["Y达标"]
    if "染色体的非整倍体" in male.columns:
        male["异常标记"] = male["染色体的非整倍体"].map(abnormal_from_aneuploidy)
    return male


def preprocess_female(female_raw: pd.DataFrame) -> pd.DataFrame:
    """女胎数据预处理：新增孕周数和异常标签，不整体删除缺失行。"""
    female = normalize_numeric_columns(female_raw)
    if "检测孕周" not in female.columns:
        raise KeyError("女胎数据缺少列：检测孕周")
    if "染色体的非整倍体" not in female.columns:
        raise KeyError("女胎数据缺少列：染色体的非整倍体")

    female["孕周数"] = female["检测孕周"].map(parse_gestational_week)
    female["异常标签"] = female["染色体的非整倍体"].map(abnormal_from_aneuploidy).astype("Int64")

    # Compatibility alias for later modeling scripts.
    female["异常标记"] = female["异常标签"]
    return female


def build_missing_summary(male: pd.DataFrame, female: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset_name, df in [("男胎检测数据", male), ("女胎检测数据", female)]:
        for col in df.columns:
            rows.append(
                {
                    "数据集": dataset_name,
                    "字段": col,
                    "缺失数量": int(df[col].isna().sum()),
                    "缺失率": float(df[col].isna().mean()),
                    "非缺失数量": int(df[col].notna().sum()),
                    "总记录数": int(len(df)),
                }
            )
    return pd.DataFrame(rows)


def save_basic_summary(male: pd.DataFrame, female: pd.DataFrame) -> None:
    """输出基础描述统计和缺失值统计。"""
    ensure_directories()
    male.describe(include="all").transpose().to_excel(TABLE_DIR / "male_describe.xlsx")
    female.describe(include="all").transpose().to_excel(TABLE_DIR / "female_describe.xlsx")
    build_missing_summary(male, female).to_excel(TABLE_DIR / "missing_summary.xlsx", index=False)

    # Extra CSV copies are useful for version comparison; xlsx files above satisfy the task.
    save_table(male, "clean_male_data")
    save_table(female, "clean_female_data")


def plot_basic_figures(male: pd.DataFrame, female: pd.DataFrame) -> None:
    """保存三个基础图形到 outputs/figures。"""
    ensure_directories()
    setup_matplotlib_chinese()

    if {"孕周数", "Y染色体浓度"}.issubset(male.columns):
        plot_df = male[["孕周数", "Y染色体浓度"]].dropna()
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(plot_df["孕周数"], plot_df["Y染色体浓度"], alpha=0.75, s=28)
        ax.axhline(Y_THRESHOLD, color="red", linestyle="--", linewidth=1.2, label="Y浓度=0.04")
        ax.set_xlabel("孕周数")
        ax.set_ylabel("Y染色体浓度")
        ax.set_title("男胎Y染色体浓度 vs 孕周数")
        ax.legend()
        save_figure(fig, "male_y_concentration_vs_week")

    if {"孕妇BMI", "Y染色体浓度"}.issubset(male.columns):
        plot_df = male[["孕妇BMI", "Y染色体浓度"]].dropna()
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(plot_df["孕妇BMI"], plot_df["Y染色体浓度"], alpha=0.75, s=28)
        ax.axhline(Y_THRESHOLD, color="red", linestyle="--", linewidth=1.2, label="Y浓度=0.04")
        ax.set_xlabel("孕妇BMI")
        ax.set_ylabel("Y染色体浓度")
        ax.set_title("男胎Y染色体浓度 vs BMI")
        ax.legend()
        save_figure(fig, "male_y_concentration_vs_bmi")

    if "异常标签" in female.columns:
        counts = female["异常标签"].value_counts(dropna=False).sort_index()
        labels = ["无异常" if idx == 0 else "异常" if idx == 1 else str(idx) for idx in counts.index]
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(labels, counts.values, color=["#4C78A8", "#F58518"][: len(counts)])
        ax.set_xlabel("异常标签")
        ax.set_ylabel("记录数")
        ax.set_title("女胎异常标签数量")
        ax.bar_label(bars, padding=3)
        save_figure(fig, "female_abnormal_label_count")


def run_preprocess(data_path: Path | str = DEFAULT_DATA_PATH) -> dict[str, pd.DataFrame]:
    """Main preprocessing entry point used by main.py and later modeling modules."""
    ensure_directories()
    male_raw, female_raw = load_data(data_path)

    # Deep copies preserve the original worksheet data in memory for audit or later checks.
    male_original = male_raw.copy(deep=True)
    female_original = female_raw.copy(deep=True)

    male = preprocess_male(male_raw)
    female = preprocess_female(female_raw)

    save_basic_summary(male, female)
    plot_basic_figures(male, female)

    return {
        "male_raw": male_original,
        "female_raw": female_original,
        "male": male,
        "female": female,
    }


if __name__ == "__main__":
    run_preprocess()
