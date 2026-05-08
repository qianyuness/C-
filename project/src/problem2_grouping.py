from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_preprocess import run_preprocess
from .utils import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    TABLE_DIR,
    Y_THRESHOLD,
    ensure_directories,
    save_figure,
    setup_matplotlib_chinese,
)


GROUP_COL = "孕妇代码"
WEEK_COL = "孕周数"
BMI_COL = "孕妇BMI"
Y_COL = "Y染色体浓度"
PASS_COL = "Y达标"


@dataclass(frozen=True)
class SegmentResult:
    start: int
    end: int
    n: int
    bmi_min: float
    bmi_max: float
    bmi_mean: float
    reached_rate: float
    best_week: float
    risk: float
    p_fail: float
    time_risk_value: float


def time_risk(t: float) -> float:
    """Clinical timing penalty used in the problem statement."""
    if t <= 12:
        return 1.0
    if t <= 27:
        return 3.0
    return 10.0


def time_risk_array(t: np.ndarray) -> np.ndarray:
    return np.where(t <= 12, 1.0, np.where(t <= 27, 3.0, 10.0))


def clip_week(t: float, lower: float = 10.0, upper: float = 25.0) -> float:
    if pd.isna(t):
        return np.nan
    return float(np.clip(t, lower, upper))


def make_subject_level(male: pd.DataFrame, y_col: str = Y_COL) -> pd.DataFrame:
    """
    Aggregate repeated male-fetus tests to one row per pregnant woman.

    BMI choice: this script uses each woman's average BMI across valid detection records.
    This is more stable than a single first-test BMI when repeated weights or rounded BMI
    values fluctuate, while still keeping one BMI value per woman for grouping.

    Missing values are not globally deleted in preprocessing. Here we only keep records
    that are required for estimating the subject-level endpoint: code, week, BMI and Y.
    """
    required = [GROUP_COL, WEEK_COL, BMI_COL, y_col]
    missing = [col for col in required if col not in male.columns]
    if missing:
        raise KeyError(f"问题2缺少必要字段: {missing}")

    data = male[required].dropna(subset=[GROUP_COL, WEEK_COL, BMI_COL, y_col]).copy()
    data[PASS_COL] = (data[y_col] >= Y_THRESHOLD).astype(int)
    data = data.sort_values([GROUP_COL, WEEK_COL])

    rows = []
    for code, sub in data.groupby(GROUP_COL, sort=False):
        sub = sub.sort_values(WEEK_COL)
        pass_rows = sub[sub[PASS_COL] == 1]
        has_reached = not pass_rows.empty
        first_reach_week = float(pass_rows[WEEK_COL].iloc[0]) if has_reached else np.nan
        last_week = float(sub[WEEK_COL].max())
        observed_week = first_reach_week if has_reached else last_week

        rows.append(
            {
                GROUP_COL: code,
                "记录数": int(len(sub)),
                "平均BMI": float(sub[BMI_COL].mean()),
                "首次BMI": float(sub[BMI_COL].iloc[0]),
                "首次检测孕周": float(sub[WEEK_COL].iloc[0]),
                "末次检测孕周": last_week,
                "是否达标": int(has_reached),
                "最早达标孕周": first_reach_week,
                "右删失": int(not has_reached),
                "观察孕周": observed_week,
                "BMI取值说明": "采用该孕妇所有有效检测记录的平均BMI",
            }
        )

    return pd.DataFrame(rows)


def empirical_bmi_grouping(
    subject: pd.DataFrame,
    quantile: float = 0.90,
    lower_week: float = 10.0,
    upper_week: float = 25.0,
) -> pd.DataFrame:
    """Method 1: fixed BMI intervals suggested by the contest statement."""
    bins = [-np.inf, 20, 28, 32, 36, 40, np.inf]
    labels = ["BMI<20", "[20,28)", "[28,32)", "[32,36)", "[36,40)", "[40,+∞)"]
    df = subject.copy()
    df["经验BMI分组"] = pd.cut(df["平均BMI"], bins=bins, labels=labels, right=False)

    rows = []
    for group in labels:
        sub = df[df["经验BMI分组"].astype(str) == group]
        if sub.empty:
            continue
        reached = sub[sub["是否达标"] == 1]["最早达标孕周"].dropna()
        if reached.empty:
            recommended = upper_week
            status = "无达标样本，保守取上限"
        else:
            recommended = clip_week(reached.quantile(quantile), lower_week, upper_week)
            status = f"取达标样本最早达标孕周{int(quantile * 100)}%分位数"

        rows.append(
            {
                "BMI分组": group,
                "样本数": int(len(sub)),
                "平均BMI": float(sub["平均BMI"].mean()),
                "达标人数": int(sub["是否达标"].sum()),
                "达标比例": float(sub["是否达标"].mean()),
                "最早达标时间均值": float(reached.mean()) if not reached.empty else np.nan,
                "最早达标时间中位数": float(reached.median()) if not reached.empty else np.nan,
                "最早达标时间75%分位数": float(reached.quantile(0.75)) if not reached.empty else np.nan,
                "最早达标时间90%分位数": float(reached.quantile(0.90)) if not reached.empty else np.nan,
                "建议NIPT时点": recommended,
                "建议规则": status,
                "统计说明": "达标时间统计仅基于已达标孕妇；右删失样本计入达标比例但不参与达标时间分位数。",
            }
        )

    return pd.DataFrame(rows)


def estimate_p_fail_at_t(group: pd.DataFrame, t: float) -> float:
    """
    Estimate P(Y not qualified at time t).

    Conservative censoring rule: if a woman never qualified in observed records, her
    qualification time is treated as later than the observed range, so she contributes
    to failure probability for all candidate t in [10, 25].
    """
    if group.empty:
        return np.nan
    event = group["是否达标"].to_numpy(dtype=bool)
    observed_week = group["观察孕周"].to_numpy(dtype=float)
    fail = np.where(event, observed_week > t, True)
    return float(fail.mean())


def group_risk_curve(
    group: pd.DataFrame,
    week_grid: np.ndarray,
    lambda_fail: float = 10.0,
) -> pd.DataFrame:
    event = group["是否达标"].to_numpy(dtype=bool)
    observed_week = group["观察孕周"].to_numpy(dtype=float)
    p_fail = fail_probability_curve_from_arrays(event, observed_week, week_grid)
    tr = time_risk_array(week_grid)
    return pd.DataFrame(
        {
            "检测时点": week_grid.astype(float),
            "time_risk": tr,
            "未达标概率": p_fail,
            "风险值": tr + lambda_fail * p_fail,
        }
    )


def fail_probability_curve_from_arrays(
    event: np.ndarray,
    observed_week: np.ndarray,
    week_grid: np.ndarray,
) -> np.ndarray:
    if len(event) == 0:
        return np.full(len(week_grid), np.nan)
    fail = np.where(event[:, None], observed_week[:, None] > week_grid[None, :], True)
    return fail.mean(axis=0)


def optimal_time_from_arrays(
    event: np.ndarray,
    observed_week: np.ndarray,
    week_grid: np.ndarray,
    lambda_fail: float = 10.0,
) -> tuple[float, float, float, float]:
    p_fail = fail_probability_curve_from_arrays(event, observed_week, week_grid)
    tr = time_risk_array(week_grid)
    risk = tr + lambda_fail * p_fail
    best_idx = int(np.nanargmin(risk))
    return (
        float(week_grid[best_idx]),
        float(risk[best_idx]),
        float(p_fail[best_idx]),
        float(tr[best_idx]),
    )


def optimal_time_for_group(
    group: pd.DataFrame,
    week_grid: np.ndarray,
    lambda_fail: float = 10.0,
) -> tuple[float, float, float, float]:
    event = group["是否达标"].to_numpy(dtype=bool)
    observed_week = group["观察孕周"].to_numpy(dtype=float)
    return optimal_time_from_arrays(event, observed_week, week_grid, lambda_fail=lambda_fail)


def _valid_boundaries(sorted_subject: pd.DataFrame) -> set[int]:
    bmi = sorted_subject["平均BMI"].to_numpy(dtype=float)
    boundaries = {0, len(sorted_subject)}
    for i in range(1, len(sorted_subject)):
        if bmi[i] > bmi[i - 1]:
            boundaries.add(i)
    return boundaries


def precompute_segments(
    sorted_subject: pd.DataFrame,
    week_grid: np.ndarray,
    min_group_size: int,
    lambda_fail: float,
) -> dict[tuple[int, int], SegmentResult]:
    n = len(sorted_subject)
    boundaries = _valid_boundaries(sorted_subject)
    cache: dict[tuple[int, int], SegmentResult] = {}
    bmi = sorted_subject["平均BMI"].to_numpy(dtype=float)
    event = sorted_subject["是否达标"].to_numpy(dtype=bool)
    observed_week = sorted_subject["观察孕周"].to_numpy(dtype=float)

    fail_matrix = np.where(event[:, None], observed_week[:, None] > week_grid[None, :], True).astype(float)
    cum_fail = np.vstack([np.zeros((1, len(week_grid))), np.cumsum(fail_matrix, axis=0)])
    cum_bmi = np.concatenate([[0.0], np.cumsum(bmi)])
    cum_event = np.concatenate([[0.0], np.cumsum(event.astype(float))])
    tr = time_risk_array(week_grid)

    for start in sorted(boundaries):
        for end in sorted(boundaries):
            if end <= start or end - start < min_group_size:
                continue
            size = end - start
            p_fail_curve = (cum_fail[end] - cum_fail[start]) / size
            risk_curve = tr + lambda_fail * p_fail_curve
            best_idx = int(np.nanargmin(risk_curve))
            cache[(start, end)] = SegmentResult(
                start=start,
                end=end,
                n=int(size),
                bmi_min=float(bmi[start]),
                bmi_max=float(bmi[end - 1]),
                bmi_mean=float((cum_bmi[end] - cum_bmi[start]) / size),
                reached_rate=float((cum_event[end] - cum_event[start]) / size),
                best_week=float(week_grid[best_idx]),
                risk=float(risk_curve[best_idx]),
                p_fail=float(p_fail_curve[best_idx]),
                time_risk_value=float(tr[best_idx]),
            )
    return cache


def optimize_bmi_groups(
    subject: pd.DataFrame,
    min_group_size: int = 10,
    min_groups: int = 3,
    max_groups: int = 5,
    lambda_fail: float = 10.0,
    lower_week: float = 10.0,
    upper_week: float = 25.0,
    step: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Method 2: ordered BMI grouping by dynamic programming.

    The objective is the weighted total risk across all women. A segment's group risk is
    multiplied by its group size so that a small group cannot dominate the overall plan.
    """
    usable = subject.dropna(subset=["平均BMI", "观察孕周", "是否达标"]).sort_values("平均BMI").reset_index(drop=True)
    n = len(usable)
    if n < min_groups * min_group_size:
        raise ValueError(f"样本量不足以划分 {min_groups} 组，每组至少 {min_group_size} 人。当前孕妇数: {n}")

    week_grid = np.round(np.arange(lower_week, upper_week + 1e-9, step), 3)
    segments = precompute_segments(usable, week_grid, min_group_size=min_group_size, lambda_fail=lambda_fail)
    boundaries = sorted(_valid_boundaries(usable))

    best_solution = None
    solution_logs = []

    for k in range(min_groups, max_groups + 1):
        if n < k * min_group_size:
            continue
        dp = np.full((k + 1, n + 1), np.inf)
        prev = np.full((k + 1, n + 1), -1, dtype=int)
        dp[0, 0] = 0.0

        for g in range(1, k + 1):
            for end in boundaries:
                if end < g * min_group_size:
                    continue
                for start in boundaries:
                    if start >= end or start < (g - 1) * min_group_size:
                        continue
                    segment = segments.get((start, end))
                    if segment is None or not np.isfinite(dp[g - 1, start]):
                        continue
                    cost = dp[g - 1, start] + segment.risk * segment.n
                    if cost < dp[g, end]:
                        dp[g, end] = cost
                        prev[g, end] = start

        if not np.isfinite(dp[k, n]):
            continue

        cuts = []
        end = n
        for g in range(k, 0, -1):
            start = int(prev[g, end])
            if start < 0:
                break
            cuts.append((start, end))
            end = start
        cuts = list(reversed(cuts))
        if len(cuts) != k:
            continue

        mean_risk = float(dp[k, n] / n)
        solution_logs.append({"组数": k, "总风险": float(dp[k, n]), "平均风险": mean_risk, "切分": str(cuts)})
        if best_solution is None or mean_risk < best_solution["mean_risk"]:
            best_solution = {"k": k, "cuts": cuts, "total_risk": float(dp[k, n]), "mean_risk": mean_risk}

    if best_solution is None:
        raise RuntimeError("未找到满足最小组样本数约束的BMI优化分组方案。")

    assigned = usable.copy()
    group_rows = []
    curve_rows = []
    for group_id, (start, end) in enumerate(best_solution["cuts"], start=1):
        segment = segments[(start, end)]
        group_name = f"优化BMI组{group_id}"
        assigned.loc[start : end - 1, "优化BMI分组"] = group_name
        sub = assigned.iloc[start:end]
        curve = group_risk_curve(sub, week_grid, lambda_fail=lambda_fail)
        curve.insert(0, "BMI分组", group_name)
        curve_rows.append(curve)

        group_rows.append(
            {
                "BMI分组": group_name,
                "BMI下界": segment.bmi_min,
                "BMI上界": segment.bmi_max,
                "样本数": segment.n,
                "平均BMI": segment.bmi_mean,
                "达标比例": segment.reached_rate,
                "最佳NIPT时点": segment.best_week,
                "组内风险值": segment.risk,
                "最佳时点未达标概率": segment.p_fail,
                "最佳时点time_risk": segment.time_risk_value,
                "lambda_fail": lambda_fail,
                "总体平均风险": best_solution["mean_risk"],
                "说明": "右删失样本在风险函数中保守计为候选时点仍未达标。",
            }
        )

    optimized = pd.DataFrame(group_rows)
    risk_curves = pd.concat(curve_rows, ignore_index=True)
    search_log = pd.DataFrame(solution_logs)
    return assigned, optimized, risk_curves, pd.DataFrame(solution_logs)


def save_optimized_outputs(
    subject: pd.DataFrame,
    empirical: pd.DataFrame,
    optimized: pd.DataFrame,
    risk_curves: pd.DataFrame,
    search_log: pd.DataFrame | None = None,
) -> None:
    subject.to_excel(TABLE_DIR / "problem2_subject_level.xlsx", index=False)
    empirical.to_excel(TABLE_DIR / "problem2_empirical_groups.xlsx", index=False)
    with pd.ExcelWriter(TABLE_DIR / "problem2_optimized_groups.xlsx", engine="openpyxl") as writer:
        optimized.to_excel(writer, sheet_name="优化分组结果", index=False)
        risk_curves.to_excel(writer, sheet_name="风险曲线", index=False)
        if search_log is not None and not search_log.empty:
            search_log.to_excel(writer, sheet_name="候选组数比较", index=False)


def assign_subject_groups(subject: pd.DataFrame, grouped_subject: pd.DataFrame) -> pd.DataFrame:
    return subject.merge(grouped_subject[[GROUP_COL, "优化BMI分组"]], on=GROUP_COL, how="left")


def run_error_analysis(
    male: pd.DataFrame,
    grouped_subject: pd.DataFrame,
    week_grid: np.ndarray,
    lambda_fail: float = 10.0,
    iterations: int = 500,
    error_levels: tuple[float, ...] = (0.05, 0.10, 0.15),
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Monte Carlo measurement-error analysis.

    The optimized BMI groups are fixed to the baseline grouping, while Y concentration is
    perturbed and each group's best time is recalculated. Fixing groups makes the reported
    time variation attributable to measurement error rather than to changing group labels.
    """
    base = male.dropna(subset=[GROUP_COL, WEEK_COL, BMI_COL, Y_COL]).sort_values([GROUP_COL, WEEK_COL]).copy()
    sigma_base = float(base[Y_COL].std(ddof=1))
    rng = np.random.default_rng(random_state)
    group_lookup = dict(grouped_subject[[GROUP_COL, "优化BMI分组"]].drop_duplicates().to_numpy())

    codes = base[GROUP_COL].to_numpy()
    weeks = base[WEEK_COL].to_numpy(dtype=float)
    y_values = base[Y_COL].to_numpy(dtype=float)
    group_slices = []
    start = 0
    while start < len(base):
        end = start + 1
        while end < len(base) and codes[end] == codes[start]:
            end += 1
        group_slices.append((codes[start], start, end))
        start = end

    detail_rows = []
    for level in error_levels:
        sigma = sigma_base * level
        for iteration in range(iterations):
            simulated_y = y_values + rng.normal(0, sigma, size=len(y_values))
            by_group: dict[str, list[tuple[bool, float]]] = {}
            for code, start, end in group_slices:
                group_name = group_lookup.get(code)
                if group_name is None or pd.isna(group_name):
                    continue
                local_pass = np.flatnonzero(simulated_y[start:end] >= Y_THRESHOLD)
                if len(local_pass):
                    event = True
                    observed = float(weeks[start + int(local_pass[0])])
                else:
                    event = False
                    observed = float(weeks[end - 1])
                by_group.setdefault(str(group_name), []).append((event, observed))

            for group_name, values in by_group.items():
                event_arr = np.asarray([item[0] for item in values], dtype=bool)
                observed_arr = np.asarray([item[1] for item in values], dtype=float)
                best_t, risk, p_fail, tr = optimal_time_from_arrays(
                    event_arr,
                    observed_arr,
                    week_grid,
                    lambda_fail=lambda_fail,
                )
                detail_rows.append(
                    {
                        "误差水平": f"{int(level * 100)}%",
                        "sigma": sigma,
                        "模拟次数": iteration + 1,
                        "BMI分组": group_name,
                        "最佳NIPT时点": best_t,
                        "风险值": risk,
                        "未达标概率": p_fail,
                        "time_risk": tr,
                    }
                )

    details = pd.DataFrame(detail_rows)
    summary = (
        details.groupby(["误差水平", "sigma", "BMI分组"], as_index=False)
        .agg(
            最佳时点均值=("最佳NIPT时点", "mean"),
            最佳时点标准差=("最佳NIPT时点", "std"),
            最佳时点中位数=("最佳NIPT时点", "median"),
            风险均值=("风险值", "mean"),
            模拟次数=("最佳NIPT时点", "count"),
        )
        .sort_values(["误差水平", "BMI分组"])
    )

    with pd.ExcelWriter(TABLE_DIR / "problem2_error_analysis.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="误差分析汇总", index=False)
        details.to_excel(writer, sheet_name="模拟明细", index=False)
    return summary, details


def plot_bmi_vs_time(subject: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    reached = subject[subject["是否达标"] == 1]
    censored = subject[subject["是否达标"] == 0]
    ax.scatter(reached["平均BMI"], reached["最早达标孕周"], alpha=0.75, s=30, label="已达标")
    ax.scatter(censored["平均BMI"], censored["观察孕周"], alpha=0.75, s=34, marker="x", label="右删失：末次未达标")
    ax.set_xlabel("平均BMI")
    ax.set_ylabel("最早达标孕周 / 末次观察孕周")
    ax.set_title("BMI与最早达标时间")
    ax.legend()
    save_figure(fig, "problem2_bmi_vs_earliest_time")


def plot_group_boxplot(grouped_subject: pd.DataFrame) -> None:
    data = []
    labels = []
    for group_name, sub in grouped_subject.groupby("优化BMI分组"):
        values = sub["观察孕周"].dropna()
        if values.empty:
            continue
        data.append(values)
        labels.append(str(group_name))
    if not data:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, labels=labels, showfliers=True)
    ax.set_xlabel("优化BMI分组")
    ax.set_ylabel("观察孕周（达标或右删失）")
    ax.set_title("各BMI组达标时间箱线图")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save_figure(fig, "problem2_group_time_boxplot")


def plot_risk_curves(risk_curves: pd.DataFrame) -> None:
    if risk_curves.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for group_name, sub in risk_curves.groupby("BMI分组"):
        ax.plot(sub["检测时点"], sub["风险值"], linewidth=1.8, label=str(group_name))
    ax.axvline(12, color="gray", linestyle="--", linewidth=1.0, label="12周")
    ax.set_xlabel("检测时点 t（周）")
    ax.set_ylabel("Risk(t)")
    ax.set_title("风险函数随检测时点变化曲线")
    ax.legend(fontsize=8)
    save_figure(fig, "problem2_risk_curves")


def plot_error_distribution(error_details: pd.DataFrame) -> None:
    if error_details.empty:
        return
    levels = list(error_details["误差水平"].drop_duplicates())
    fig, axes = plt.subplots(1, len(levels), figsize=(5 * len(levels), 4.5), sharey=True)
    if len(levels) == 1:
        axes = [axes]

    for ax, level in zip(axes, levels):
        sub = error_details[error_details["误差水平"] == level]
        labels = list(sub["BMI分组"].drop_duplicates())
        data = [sub[sub["BMI分组"] == label]["最佳NIPT时点"].dropna() for label in labels]
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(f"检测误差 {level}")
        ax.set_xlabel("BMI分组")
        ax.tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("最佳NIPT时点")
    save_figure(fig, "problem2_error_best_time_distribution")


def run_problem2(
    male: pd.DataFrame | None = None,
    data_path: Path | str = DEFAULT_DATA_PATH,
    min_group_size: int = 10,
    lambda_fail: float = 10.0,
    empirical_quantile: float = 0.90,
    mc_iterations: int = 500,
) -> dict[str, pd.DataFrame]:
    ensure_directories()
    setup_matplotlib_chinese()
    if male is None:
        male = run_preprocess(data_path)["male"]

    subject = make_subject_level(male)
    empirical = empirical_bmi_grouping(subject, quantile=empirical_quantile)

    week_grid = np.round(np.arange(10.0, 25.0 + 1e-9, 0.1), 3)
    grouped_subject, optimized, risk_curves, search_log = optimize_bmi_groups(
        subject,
        min_group_size=min_group_size,
        min_groups=3,
        max_groups=5,
        lambda_fail=lambda_fail,
        lower_week=10.0,
        upper_week=25.0,
        step=0.1,
    )
    subject_with_group = assign_subject_groups(subject, grouped_subject)

    save_optimized_outputs(subject_with_group, empirical, optimized, risk_curves, search_log=search_log)
    error_summary, error_details = run_error_analysis(
        male,
        grouped_subject,
        week_grid=week_grid,
        lambda_fail=lambda_fail,
        iterations=mc_iterations,
    )

    plot_bmi_vs_time(subject_with_group)
    plot_group_boxplot(subject_with_group)
    plot_risk_curves(risk_curves)
    plot_error_distribution(error_details)

    return {
        "subject": subject_with_group,
        "empirical": empirical,
        "optimized": optimized,
        "risk_curves": risk_curves,
        "search_log": search_log,
        "error_summary": error_summary,
        "error_details": error_details,
    }


if __name__ == "__main__":
    run_problem2()
