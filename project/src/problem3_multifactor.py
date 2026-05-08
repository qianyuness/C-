from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak.*", category=UserWarning)

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_preprocess import run_preprocess
from .utils import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    TABLE_DIR,
    Y_THRESHOLD,
    available_columns,
    ensure_directories,
    save_figure,
    setup_matplotlib_chinese,
)


GROUP_COL = "孕妇代码"
WEEK_COL = "孕周数"
BMI_COL = "孕妇BMI"
Y_COL = "Y染色体浓度"
LABEL_COL = "Y达标"
CAT_COL = "IVF妊娠"

NUMERIC_FEATURE_CANDIDATES = [
    "孕周数",
    "孕妇BMI",
    "年龄",
    "身高",
    "体重",
    "检测抽血次数",
    "GC含量",
    "原始读段数",
    "在参考基因组上比对的比例",
    "重复读段的比例",
    "唯一比对的读段数",
    "被过滤掉读段数的比例",
]


class ConstantProbabilityClassifier(BaseEstimator, ClassifierMixin):
    """Fallback used when a simulated label has only one class."""

    def __init__(self, probability: float):
        self.probability = float(probability)
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        n = len(X)
        p = np.clip(self.probability, 0.0, 1.0)
        return np.column_stack([np.full(n, 1 - p), np.full(n, p)])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@dataclass(frozen=True)
class SegmentTiming:
    start: int
    end: int
    n: int
    bmi_min: float
    bmi_max: float
    bmi_mean: float
    best_week: float
    best_risk: float
    best_probability: float
    time_risk_value: float


def time_risk_array(t: np.ndarray) -> np.ndarray:
    return np.where(t <= 12, 1.0, np.where(t <= 27, 3.0, 10.0))


def positive_probability(model, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        cls = int(model.classes_[0]) if hasattr(model, "classes_") else 0
        return np.ones(len(X)) if cls == 1 else np.zeros(len(X))
    return proba[:, 1]


def select_features(male: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numeric = available_columns(male, NUMERIC_FEATURE_CANDIDATES)
    categorical = [CAT_COL] if CAT_COL in male.columns else []
    return numeric + categorical, numeric, categorical


def prepare_model_frame(male: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], list[str]]:
    """
    Build the modeling frame.

    Rows missing the label, gestational week or BMI are removed for this model only.
    Other numeric and categorical missing values are handled inside the sklearn pipeline.
    """
    feature_cols, numeric_cols, categorical_cols = select_features(male)
    required = [Y_COL, WEEK_COL, BMI_COL]
    missing = [col for col in required if col not in male.columns]
    if missing:
        raise KeyError(f"问题3缺少必要字段: {missing}")

    model_df = male[[*feature_cols, Y_COL]].dropna(subset=required).copy()
    y = (model_df[Y_COL] >= Y_THRESHOLD).astype(int)
    X = model_df[feature_cols].copy()
    return X, y, feature_cols, numeric_cols, categorical_cols


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(numeric_cols: list[str], categorical_cols: list[str], scale_numeric: bool) -> ColumnTransformer:
    transformers = []
    if numeric_cols:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric_cols))
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", make_one_hot_encoder()),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_logistic_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_rf_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=6,
                    min_samples_leaf=8,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )


def get_feature_names(pipe: Pipeline, feature_cols: list[str]) -> list[str]:
    preprocessor = pipe.named_steps["preprocess"]
    try:
        raw = preprocessor.get_feature_names_out(feature_cols)
        return [str(name).replace("num__", "").replace("cat__", "") for name in raw]
    except Exception:
        return feature_cols


def safe_metrics(y_true: pd.Series, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    out = {
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "ROC_AUC": np.nan,
    }
    if pd.Series(y_true).nunique() == 2:
        out["ROC_AUC"] = float(roc_auc_score(y_true, prob))
    return out


def evaluate_and_fit_models(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    models = {
        "Logistic回归": make_logistic_pipeline(numeric_cols, categorical_cols),
        "RandomForest": make_rf_pipeline(numeric_cols, categorical_cols),
    }
    fitted: dict[str, object] = {}
    metric_rows = []
    roc_rows = []

    class_counts = y.value_counts().to_dict()
    min_class = int(y.value_counts().min()) if y.nunique() == 2 else 0

    for name, estimator in models.items():
        if y.nunique() < 2:
            fitted_model = ConstantProbabilityClassifier(float(y.mean())).fit(X, y)
            prob = positive_probability(fitted_model, X)
            eval_method = "仅有一个类别，使用常数概率模型"
        else:
            if min_class >= 2:
                n_splits = min(5, min_class)
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
                prob = cross_val_predict(clone(estimator), X, y, cv=cv, method="predict_proba")[:, 1]
                eval_method = f"StratifiedKFold({n_splits})交叉验证"
            else:
                prob = clone(estimator).fit(X, y).predict_proba(X)[:, 1]
                eval_method = "少数类不足，降级为训练集内评估"
            fitted_model = clone(estimator).fit(X, y)

        fitted[name] = fitted_model
        metrics = safe_metrics(y, prob)
        metric_rows.append(
            {
                "模型": name,
                "评估方式": eval_method,
                "样本数": int(len(y)),
                "阳性数": int(y.sum()),
                "阴性数": int(len(y) - y.sum()),
                "类别分布": str(class_counts),
                **metrics,
                "小样本说明": "类别不平衡或少数类过少时，交叉验证和ROC-AUC波动较大，应结合误差分析解释。",
            }
        )

        if y.nunique() == 2:
            fpr, tpr, _ = roc_curve(y, prob)
            roc_rows.extend({"模型": name, "FPR": float(f), "TPR": float(t)} for f, t in zip(fpr, tpr))

    return fitted, pd.DataFrame(metric_rows), pd.DataFrame(roc_rows)


def feature_importance_tables(
    fitted: dict[str, object],
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    logistic_rows = []
    rf_rows = []

    logistic = fitted.get("Logistic回归")
    if isinstance(logistic, Pipeline):
        names = get_feature_names(logistic, feature_cols)
        coef = logistic.named_steps["model"].coef_[0]
        logistic_rows = [
            {"模型": "Logistic回归", "特征": name, "标准化系数": float(value), "绝对系数": float(abs(value))}
            for name, value in zip(names, coef)
        ]

    rf = fitted.get("RandomForest")
    if isinstance(rf, Pipeline):
        names = get_feature_names(rf, feature_cols)
        importance = rf.named_steps["model"].feature_importances_
        rf_rows = [
            {"模型": "RandomForest", "特征": name, "重要性": float(value)}
            for name, value in zip(names, importance)
        ]

    logistic_df = pd.DataFrame(logistic_rows).sort_values("绝对系数", ascending=False) if logistic_rows else pd.DataFrame()
    rf_df = pd.DataFrame(rf_rows).sort_values("重要性", ascending=False) if rf_rows else pd.DataFrame()
    return logistic_df, rf_df


def make_representative_subjects(male: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """
    One representative row per pregnant woman.

    Numeric features use per-woman means, including BMI. IVF mode uses the modal category.
    During timing search, the representative row's gestational week is replaced by t.
    """
    required = [GROUP_COL, BMI_COL]
    missing = [col for col in required if col not in male.columns]
    if missing:
        raise KeyError(f"问题3孕妇层面汇总缺少字段: {missing}")

    usable = male.dropna(subset=[GROUP_COL, BMI_COL]).copy()
    rows = []
    numeric_cols = [col for col in feature_cols if col != CAT_COL]
    for code, sub in usable.groupby(GROUP_COL):
        row = {GROUP_COL: code}
        for col in numeric_cols:
            row[col] = float(sub[col].mean()) if col in sub.columns else np.nan
        if CAT_COL in feature_cols:
            mode = sub[CAT_COL].dropna().mode()
            row[CAT_COL] = mode.iloc[0] if not mode.empty else np.nan
        row["平均BMI"] = float(sub[BMI_COL].mean())
        rows.append(row)

    subjects = pd.DataFrame(rows).dropna(subset=["平均BMI"]).sort_values("平均BMI").reset_index(drop=True)
    if WEEK_COL in feature_cols and WEEK_COL not in subjects.columns:
        subjects[WEEK_COL] = np.nan
    return subjects


def predict_probability_matrix(
    model,
    subjects: pd.DataFrame,
    feature_cols: list[str],
    week_grid: np.ndarray,
) -> np.ndarray:
    base = subjects[feature_cols].copy()
    repeated = base.loc[base.index.repeat(len(week_grid))].reset_index(drop=True)
    repeated[WEEK_COL] = np.tile(week_grid, len(base))
    prob = positive_probability(model, repeated)
    return prob.reshape(len(base), len(week_grid))


def valid_bmi_boundaries(subjects: pd.DataFrame) -> list[int]:
    bmi = subjects["平均BMI"].to_numpy(dtype=float)
    boundaries = {0, len(subjects)}
    for i in range(1, len(subjects)):
        if bmi[i] > bmi[i - 1]:
            boundaries.add(i)
    return sorted(boundaries)


def precompute_segment_timing(
    subjects: pd.DataFrame,
    prob_matrix: np.ndarray,
    week_grid: np.ndarray,
    min_group_size: int,
    p_target: float,
    lambda_fail: float,
) -> dict[tuple[int, int], SegmentTiming]:
    bmi = subjects["平均BMI"].to_numpy(dtype=float)
    cum_prob = np.vstack([np.zeros((1, len(week_grid))), np.cumsum(prob_matrix, axis=0)])
    cum_bmi = np.concatenate([[0.0], np.cumsum(bmi)])
    tr = time_risk_array(week_grid)
    boundaries = valid_bmi_boundaries(subjects)
    cache: dict[tuple[int, int], SegmentTiming] = {}

    for start in boundaries:
        for end in boundaries:
            if end <= start or end - start < min_group_size:
                continue
            n = end - start
            p_group = (cum_prob[end] - cum_prob[start]) / n
            risk = tr + lambda_fail * np.maximum(0.0, p_target - p_group)
            best_idx = int(np.nanargmin(risk))
            cache[(start, end)] = SegmentTiming(
                start=start,
                end=end,
                n=int(n),
                bmi_min=float(bmi[start]),
                bmi_max=float(bmi[end - 1]),
                bmi_mean=float((cum_bmi[end] - cum_bmi[start]) / n),
                best_week=float(week_grid[best_idx]),
                best_risk=float(risk[best_idx]),
                best_probability=float(p_group[best_idx]),
                time_risk_value=float(tr[best_idx]),
            )
    return cache


def optimize_continuous_bmi_groups(
    subjects: pd.DataFrame,
    prob_matrix: np.ndarray,
    week_grid: np.ndarray,
    min_group_size: int = 10,
    min_groups: int = 3,
    max_groups: int = 5,
    p_target: float = 0.90,
    lambda_fail: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    subjects = subjects.sort_values("平均BMI").reset_index(drop=True)
    n = len(subjects)
    feasible_max = min(max_groups, max(1, n // max(1, min_group_size)))
    feasible_min = min(min_groups, feasible_max)
    if feasible_max < 1:
        raise ValueError("没有可用于BMI分组的孕妇样本。")

    segments = precompute_segment_timing(
        subjects,
        prob_matrix,
        week_grid,
        min_group_size=max(1, min_group_size),
        p_target=p_target,
        lambda_fail=lambda_fail,
    )
    boundaries = valid_bmi_boundaries(subjects)
    solution_logs = []
    best_solution = None

    for k in range(feasible_min, feasible_max + 1):
        dp = np.full((k + 1, n + 1), np.inf)
        prev = np.full((k + 1, n + 1), -1, dtype=int)
        dp[0, 0] = 0.0
        for group_id in range(1, k + 1):
            for end in boundaries:
                for start in boundaries:
                    if start >= end:
                        continue
                    segment = segments.get((start, end))
                    if segment is None or not np.isfinite(dp[group_id - 1, start]):
                        continue
                    cost = dp[group_id - 1, start] + segment.best_risk * segment.n
                    if cost < dp[group_id, end]:
                        dp[group_id, end] = cost
                        prev[group_id, end] = start

        if not np.isfinite(dp[k, n]):
            continue

        cuts = []
        end = n
        for group_id in range(k, 0, -1):
            start = int(prev[group_id, end])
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
        # Conservative fallback: all subjects in one BMI interval.
        best_solution = {"k": 1, "cuts": [(0, n)], "total_risk": np.nan, "mean_risk": np.nan}

    tr = time_risk_array(week_grid)
    assigned = subjects.copy()
    group_rows = []
    timing_rows = []
    curve_rows = []

    for i, (start, end) in enumerate(best_solution["cuts"], start=1):
        group_name = f"多因素BMI组{i}"
        assigned.loc[start : end - 1, "多因素BMI分组"] = group_name
        n_group = end - start
        p_group = prob_matrix[start:end].mean(axis=0)
        risk = tr + lambda_fail * np.maximum(0.0, p_target - p_group)
        best_idx = int(np.nanargmin(risk))
        bmi_min = float(assigned.loc[start:end - 1, "平均BMI"].min())
        bmi_max = float(assigned.loc[start:end - 1, "平均BMI"].max())
        bmi_mean = float(assigned.loc[start:end - 1, "平均BMI"].mean())

        group_rows.append(
            {
                "BMI分组": group_name,
                "BMI下界": bmi_min,
                "BMI上界": bmi_max,
                "样本数": int(n_group),
                "平均BMI": bmi_mean,
                "BMI区间说明": "按平均BMI排序后得到的连续区间",
            }
        )
        timing_rows.append(
            {
                "BMI分组": group_name,
                "最佳NIPT时点": float(week_grid[best_idx]),
                "最佳时点平均达标概率": float(p_group[best_idx]),
                "最佳时点风险值": float(risk[best_idx]),
                "最佳时点time_risk": float(tr[best_idx]),
                "p_target": p_target,
                "lambda_fail": lambda_fail,
                "总体平均风险": best_solution["mean_risk"],
            }
        )
        curve_rows.extend(
            {
                "BMI分组": group_name,
                "孕周数": float(t),
                "平均达标概率": float(p),
                "风险值": float(r),
                "time_risk": float(tt),
            }
            for t, p, r, tt in zip(week_grid, p_group, risk, tr)
        )

    return assigned, pd.DataFrame(group_rows), pd.DataFrame(timing_rows), pd.DataFrame(curve_rows), pd.DataFrame(solution_logs)


def calculate_timing_for_fixed_groups(
    model,
    subjects: pd.DataFrame,
    feature_cols: list[str],
    week_grid: np.ndarray,
    p_target: float,
    lambda_fail: float,
) -> pd.DataFrame:
    prob_matrix = predict_probability_matrix(model, subjects, feature_cols, week_grid)
    tr = time_risk_array(week_grid)
    rows = []
    for group_name, idx in subjects.groupby("多因素BMI分组").groups.items():
        indices = list(idx)
        if not indices:
            continue
        p_group = prob_matrix[indices].mean(axis=0)
        risk = tr + lambda_fail * np.maximum(0.0, p_target - p_group)
        best_idx = int(np.nanargmin(risk))
        rows.append(
            {
                "BMI分组": group_name,
                "最佳NIPT时点": float(week_grid[best_idx]),
                "最佳时点平均达标概率": float(p_group[best_idx]),
                "最佳时点风险值": float(risk[best_idx]),
            }
        )
    return pd.DataFrame(rows)


def calculate_timing_from_probability_matrix(
    subjects: pd.DataFrame,
    prob_matrix: np.ndarray,
    week_grid: np.ndarray,
    p_target: float,
    lambda_fail: float,
) -> pd.DataFrame:
    tr = time_risk_array(week_grid)
    rows = []
    for group_name, idx in subjects.groupby("多因素BMI分组").groups.items():
        indices = list(idx)
        if not indices:
            continue
        p_group = prob_matrix[indices].mean(axis=0)
        risk = tr + lambda_fail * np.maximum(0.0, p_target - p_group)
        best_idx = int(np.nanargmin(risk))
        rows.append(
            {
                "BMI分组": group_name,
                "最佳NIPT时点": float(week_grid[best_idx]),
                "最佳时点平均达标概率": float(p_group[best_idx]),
                "最佳时点风险值": float(risk[best_idx]),
            }
        )
    return pd.DataFrame(rows)


def run_error_analysis(
    male: pd.DataFrame,
    baseline_subjects: pd.DataFrame,
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    week_grid: np.ndarray,
    p_target: float = 0.90,
    lambda_fail: float = 10.0,
    iterations: int = 300,
    error_levels: tuple[float, ...] = (0.05, 0.10, 0.15),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perturb Y concentration, retrain the Logistic model, and recompute timing.

    Baseline BMI intervals are fixed so that each group's simulated timing distribution
    is comparable across iterations. This isolates measurement-error impact from the
    additional randomness of changing group boundaries.
    """
    model_df = male[[*feature_cols, Y_COL]].dropna(subset=[Y_COL, WEEK_COL, BMI_COL]).copy()
    X = model_df[feature_cols].copy()
    y_original_value = model_df[Y_COL].to_numpy(dtype=float)
    y_std = float(np.nanstd(y_original_value, ddof=1))
    rng = np.random.default_rng(RANDOM_STATE)

    # The preprocessing stage is unsupervised, so it can be fit once and reused. Each
    # simulation still retrains a fresh LogisticRegression on the simulated labels.
    preprocessor = make_preprocessor(numeric_cols, categorical_cols, scale_numeric=True).fit(X)
    x_transformed = preprocessor.transform(X)

    subject_base = baseline_subjects[feature_cols].copy()
    subject_grid = subject_base.loc[subject_base.index.repeat(len(week_grid))].reset_index(drop=True)
    subject_grid[WEEK_COL] = np.tile(week_grid, len(subject_base))
    subject_grid_transformed = preprocessor.transform(subject_grid)

    detail_rows = []
    for level in error_levels:
        sigma = y_std * level
        for iteration in range(1, iterations + 1):
            y_sim = (y_original_value + rng.normal(0, sigma, size=len(y_original_value)) >= Y_THRESHOLD).astype(int)
            if len(np.unique(y_sim)) < 2:
                prob_matrix = np.full((len(baseline_subjects), len(week_grid)), float(y_sim.mean()))
            else:
                model = LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ).fit(x_transformed, y_sim)
                prob_flat = model.predict_proba(subject_grid_transformed)[:, 1]
                prob_matrix = prob_flat.reshape(len(baseline_subjects), len(week_grid))

            timing = calculate_timing_from_probability_matrix(
                baseline_subjects,
                prob_matrix,
                week_grid,
                p_target=p_target,
                lambda_fail=lambda_fail,
            )
            for _, row in timing.iterrows():
                detail_rows.append(
                    {
                        "误差水平": f"{int(level * 100)}%",
                        "sigma": sigma,
                        "模拟次数": iteration,
                        "BMI分组": row["BMI分组"],
                        "最佳NIPT时点": row["最佳NIPT时点"],
                        "最佳时点平均达标概率": row["最佳时点平均达标概率"],
                        "最佳时点风险值": row["最佳时点风险值"],
                    }
                )

    details = pd.DataFrame(detail_rows)
    summary = (
        details.groupby(["误差水平", "sigma", "BMI分组"], as_index=False)
        .agg(
            最佳时点均值=("最佳NIPT时点", "mean"),
            最佳时点标准差=("最佳NIPT时点", "std"),
            最佳时点2_5分位数=("最佳NIPT时点", lambda s: float(np.quantile(s, 0.025))),
            最佳时点97_5分位数=("最佳NIPT时点", lambda s: float(np.quantile(s, 0.975))),
            平均达标概率均值=("最佳时点平均达标概率", "mean"),
            风险均值=("最佳时点风险值", "mean"),
            模拟次数=("最佳NIPT时点", "count"),
        )
        .sort_values(["误差水平", "BMI分组"])
    )
    return summary, details


def save_outputs(
    metrics: pd.DataFrame,
    roc_data: pd.DataFrame,
    logistic_importance: pd.DataFrame,
    rf_importance: pd.DataFrame,
    group_table: pd.DataFrame,
    timing_table: pd.DataFrame,
    curve_table: pd.DataFrame,
    search_log: pd.DataFrame,
    error_summary: pd.DataFrame,
    error_details: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(TABLE_DIR / "problem3_model_metrics.xlsx", engine="openpyxl") as writer:
        metrics.to_excel(writer, sheet_name="模型评估", index=False)
        roc_data.to_excel(writer, sheet_name="ROC曲线数据", index=False)

    with pd.ExcelWriter(TABLE_DIR / "problem3_feature_importance.xlsx", engine="openpyxl") as writer:
        logistic_importance.to_excel(writer, sheet_name="Logistic标准化系数", index=False)
        rf_importance.to_excel(writer, sheet_name="RandomForest重要性", index=False)

    with pd.ExcelWriter(TABLE_DIR / "problem3_bmi_groups.xlsx", engine="openpyxl") as writer:
        group_table.to_excel(writer, sheet_name="BMI分组", index=False)
        search_log.to_excel(writer, sheet_name="候选组数比较", index=False)

    with pd.ExcelWriter(TABLE_DIR / "problem3_best_timing.xlsx", engine="openpyxl") as writer:
        timing_table.to_excel(writer, sheet_name="最佳时点", index=False)
        curve_table.to_excel(writer, sheet_name="概率与风险曲线", index=False)

    with pd.ExcelWriter(TABLE_DIR / "problem3_error_analysis.xlsx", engine="openpyxl") as writer:
        error_summary.to_excel(writer, sheet_name="误差分析汇总", index=False)
        error_details.to_excel(writer, sheet_name="模拟明细", index=False)


def plot_roc(roc_data: pd.DataFrame) -> None:
    if roc_data.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for model_name, sub in roc_data.groupby("模型"):
        ax.plot(sub["FPR"], sub["TPR"], linewidth=1.8, label=model_name)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("假阳性率")
    ax.set_ylabel("真阳性率")
    ax.set_title("问题3模型ROC曲线")
    ax.legend()
    save_figure(fig, "problem3_roc_curve")


def plot_feature_importance(logistic_importance: pd.DataFrame, rf_importance: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if not logistic_importance.empty:
        top = logistic_importance.head(12).sort_values("绝对系数")
        axes[0].barh(top["特征"], top["标准化系数"])
        axes[0].set_title("Logistic标准化系数")
    else:
        axes[0].set_axis_off()

    if not rf_importance.empty:
        top = rf_importance.head(12).sort_values("重要性")
        axes[1].barh(top["特征"], top["重要性"])
        axes[1].set_title("RandomForest特征重要性")
    else:
        axes[1].set_axis_off()

    save_figure(fig, "problem3_feature_importance")


def plot_group_curves(curve_table: pd.DataFrame) -> None:
    if curve_table.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for group_name, sub in curve_table.groupby("BMI分组"):
        ax.plot(sub["孕周数"], sub["平均达标概率"], linewidth=1.8, label=str(group_name))
    ax.axhline(0.90, color="red", linestyle="--", linewidth=1.0, label="p_target=0.90")
    ax.set_xlabel("孕周数")
    ax.set_ylabel("组内平均达标概率")
    ax.set_ylim(0, 1.02)
    ax.set_title("各BMI组p_group(t)随孕周变化")
    ax.legend(fontsize=8)
    save_figure(fig, "problem3_group_probability_curves")

    fig, ax = plt.subplots(figsize=(8, 5))
    for group_name, sub in curve_table.groupby("BMI分组"):
        ax.plot(sub["孕周数"], sub["风险值"], linewidth=1.8, label=str(group_name))
    ax.axvline(12, color="gray", linestyle="--", linewidth=1.0, label="12周")
    ax.set_xlabel("孕周数")
    ax.set_ylabel("Risk(t)")
    ax.set_title("各BMI组Risk(t)随孕周变化")
    ax.legend(fontsize=8)
    save_figure(fig, "problem3_group_risk_curves")


def plot_error_boxplot(error_details: pd.DataFrame) -> None:
    if error_details.empty:
        return
    levels = list(error_details["误差水平"].drop_duplicates())
    fig, axes = plt.subplots(1, len(levels), figsize=(5 * len(levels), 4.8), sharey=True)
    if len(levels) == 1:
        axes = [axes]

    for ax, level in zip(axes, levels):
        sub = error_details[error_details["误差水平"] == level]
        labels = list(sub["BMI分组"].drop_duplicates())
        data = [sub[sub["BMI分组"] == label]["最佳NIPT时点"] for label in labels]
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(f"检测误差 {level}")
        ax.tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("最佳NIPT时点")
    save_figure(fig, "problem3_error_timing_boxplot")


def run_problem3(
    male: pd.DataFrame | None = None,
    data_path: Path | str = DEFAULT_DATA_PATH,
    min_group_size: int = 10,
    p_target: float = 0.90,
    lambda_fail: float = 10.0,
    mc_iterations: int = 300,
) -> dict[str, pd.DataFrame]:
    ensure_directories()
    setup_matplotlib_chinese()
    if male is None:
        male = run_preprocess(data_path)["male"]

    X, y, feature_cols, numeric_cols, categorical_cols = prepare_model_frame(male)
    fitted, metrics, roc_data = evaluate_and_fit_models(X, y, numeric_cols, categorical_cols)
    logistic_importance, rf_importance = feature_importance_tables(fitted, feature_cols)

    logistic_model = fitted["Logistic回归"]
    subjects = make_representative_subjects(male, feature_cols)
    week_grid = np.round(np.arange(10.0, 25.0 + 1e-9, 0.1), 3)
    prob_matrix = predict_probability_matrix(logistic_model, subjects, feature_cols, week_grid)
    grouped_subjects, group_table, timing_table, curve_table, search_log = optimize_continuous_bmi_groups(
        subjects,
        prob_matrix,
        week_grid,
        min_group_size=min_group_size,
        min_groups=3,
        max_groups=5,
        p_target=p_target,
        lambda_fail=lambda_fail,
    )

    error_summary, error_details = run_error_analysis(
        male,
        grouped_subjects,
        feature_cols,
        numeric_cols,
        categorical_cols,
        week_grid,
        p_target=p_target,
        lambda_fail=lambda_fail,
        iterations=mc_iterations,
    )

    save_outputs(
        metrics,
        roc_data,
        logistic_importance,
        rf_importance,
        group_table,
        timing_table,
        curve_table,
        search_log,
        error_summary,
        error_details,
    )
    plot_roc(roc_data)
    plot_feature_importance(logistic_importance, rf_importance)
    plot_group_curves(curve_table)
    plot_error_boxplot(error_details)

    return {
        "metrics": metrics,
        "logistic_importance": logistic_importance,
        "rf_importance": rf_importance,
        "groups": group_table,
        "timing": timing_table,
        "curves": curve_table,
        "error_summary": error_summary,
        "error_details": error_details,
    }


if __name__ == "__main__":
    run_problem3()
