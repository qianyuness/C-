from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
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
    abnormal_from_aneuploidy,
    available_columns,
    clean_column_names,
    ensure_directories,
    parse_gestational_week,
    save_figure,
    setup_matplotlib_chinese,
    to_numeric_series,
)


LABEL_COL = "异常标签"
ANEUPLOIDY_COL = "染色体的非整倍体"
CAT_COL = "IVF妊娠"

Z_RULE_COLS = ["13号染色体的Z值", "18号染色体的Z值", "21号染色体的Z值"]
Z_PLOT_COLS = ["13号染色体的Z值", "18号染色体的Z值", "21号染色体的Z值"]
NUMERIC_FEATURE_CANDIDATES = [
    "13号染色体的Z值",
    "18号染色体的Z值",
    "21号染色体的Z值",
    "X染色体的Z值",
    "X染色体浓度",
    "GC含量",
    "13号染色体的GC含量",
    "18号染色体的GC含量",
    "21号染色体的GC含量",
    "原始读段数",
    "在参考基因组上比对的比例",
    "重复读段的比例",
    "唯一比对的读段数",
    "被过滤掉读段数的比例",
    "孕妇BMI",
    "年龄",
    "身高",
    "体重",
    "孕周数",
    "怀孕次数",
    "生产次数",
]
THRESHOLD_CANDIDATES = [2.5, 3.0, 3.5]

_MODEL_CONTEXT: dict[str, object] = {}


class ConstantProbabilityClassifier(BaseEstimator, ClassifierMixin):
    """Fallback classifier for degenerate one-class data."""

    def __init__(self, probability: float):
        self.probability = float(probability)
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        p = float(np.clip(self.probability, 0.0, 1.0))
        return np.column_stack([np.full(len(X), 1 - p), np.full(len(X), p)])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def positive_probability(model, X: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        cls = int(model.classes_[0]) if hasattr(model, "classes_") else 0
        return np.ones(len(X)) if cls == 1 else np.zeros(len(X))
    return proba[:, 1]


def ensure_label(female: pd.DataFrame) -> pd.DataFrame:
    out = female.copy()
    if LABEL_COL in out.columns:
        out[LABEL_COL] = pd.to_numeric(out[LABEL_COL], errors="coerce").fillna(0).astype(int)
    elif ANEUPLOIDY_COL in out.columns:
        out[LABEL_COL] = out[ANEUPLOIDY_COL].map(abnormal_from_aneuploidy).astype(int)
    else:
        raise KeyError(f"女胎数据缺少标签来源列：{ANEUPLOIDY_COL}")
    return out


def normalize_new_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare raw or preprocessed female records for prediction."""
    out = clean_column_names(df)
    if "孕周数" not in out.columns and "检测孕周" in out.columns:
        out["孕周数"] = out["检测孕周"].map(parse_gestational_week)

    for col in available_columns(out, NUMERIC_FEATURE_CANDIDATES):
        out[col] = to_numeric_series(out[col])

    if "孕妇BMI" not in out.columns and {"身高", "体重"}.issubset(out.columns):
        height_m = to_numeric_series(out["身高"]) / 100.0
        out["孕妇BMI"] = to_numeric_series(out["体重"]) / np.square(height_m)
    return out


def select_features(female: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numeric_cols = available_columns(female, NUMERIC_FEATURE_CANDIDATES)
    categorical_cols = [CAT_COL] if CAT_COL in female.columns else []
    return numeric_cols + categorical_cols, numeric_cols, categorical_cols


def make_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", make_one_hot_encoder())]),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_logistic_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(numeric_cols, categorical_cols)),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=3000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_rf_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(numeric_cols, categorical_cols)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=5,
                    min_samples_leaf=5,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )


def get_feature_names(pipe: Pipeline, feature_cols: list[str]) -> list[str]:
    try:
        raw = pipe.named_steps["preprocess"].get_feature_names_out(feature_cols)
        return [str(name).replace("num__", "").replace("cat__", "") for name in raw]
    except Exception:
        return feature_cols


def safe_binary_metrics(y_true: pd.Series, pred: np.ndarray, prob: np.ndarray | None = None) -> dict[str, float | str]:
    metrics: dict[str, float | str] = {
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "ROC_AUC": np.nan,
        "ROC_AUC说明": "",
    }
    if prob is not None and pd.Series(y_true).nunique() == 2:
        metrics["ROC_AUC"] = float(roc_auc_score(y_true, prob))
    elif prob is not None:
        metrics["ROC_AUC说明"] = "真实标签只有单一类别，无法计算ROC-AUC"
    return metrics


def evaluate_rule_thresholds(female: pd.DataFrame, thresholds: list[float] | None = None) -> tuple[pd.DataFrame, float]:
    thresholds = thresholds or THRESHOLD_CANDIDATES
    z_cols = available_columns(female, Z_RULE_COLS)
    y = female[LABEL_COL].astype(int)
    if not z_cols:
        rows = [{"阈值": t, "可用Z列": "", "Accuracy": np.nan, "Precision": np.nan, "Recall": np.nan, "F1": np.nan, "说明": "缺少13/18/21号染色体Z值"} for t in thresholds]
        return pd.DataFrame(rows), float(thresholds[1])

    score = female[z_cols].abs().max(axis=1).fillna(0)
    rows = []
    for threshold in thresholds:
        pred = (score > threshold).astype(int).to_numpy()
        metrics = safe_binary_metrics(y, pred)
        rows.append({"阈值": threshold, "可用Z列": ", ".join(z_cols), **metrics})

    table = pd.DataFrame(rows)
    best = table.sort_values(["F1", "Recall", "Accuracy"], ascending=[False, False, False]).iloc[0]
    table["是否最佳阈值"] = table["阈值"].eq(best["阈值"])
    return table, float(best["阈值"])


def prepare_model_data(female: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], list[str]]:
    female = ensure_label(normalize_new_data(female))
    feature_cols, numeric_cols, categorical_cols = select_features(female)
    if not feature_cols:
        raise ValueError("没有可用于女胎异常判定的特征列。")
    model_df = female[[*feature_cols, LABEL_COL]].dropna(subset=[LABEL_COL]).copy()
    return model_df[feature_cols], model_df[LABEL_COL].astype(int), feature_cols, numeric_cols, categorical_cols


def evaluate_model(name: str, estimator, X: pd.DataFrame, y: pd.Series) -> tuple[object, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if y.nunique() < 2:
        model = ConstantProbabilityClassifier(float(y.mean())).fit(X, y)
        prob = positive_probability(model, X)
        method = "仅有一个类别，使用常数概率模型"
    else:
        min_class = int(y.value_counts().min())
        if min_class >= 2:
            n_splits = min(5, min_class)
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
            prob = cross_val_predict(clone(estimator), X, y, cv=cv, method="predict_proba")[:, 1]
            method = f"StratifiedKFold({n_splits})交叉验证"
        else:
            model_tmp = clone(estimator).fit(X, y)
            prob = positive_probability(model_tmp, X)
            method = "少数类样本不足，降级为训练集内评估"
        model = clone(estimator).fit(X, y)

    pred = (prob >= 0.5).astype(int)
    metrics = pd.DataFrame(
        [
            {
                "方法": name,
                "评估方式": method,
                "样本数": int(len(y)),
                "异常样本数": int(y.sum()),
                "正常样本数": int(len(y) - y.sum()),
                **safe_binary_metrics(y, pred, prob),
            }
        ]
    )
    cm = confusion_matrix(y, pred, labels=[0, 1])
    cm_table = pd.DataFrame(
        [
            {"方法": name, "真实类别": "正常", "预测正常": int(cm[0, 0]), "预测异常": int(cm[0, 1])},
            {"方法": name, "真实类别": "异常", "预测正常": int(cm[1, 0]), "预测异常": int(cm[1, 1])},
        ]
    )
    roc_data = pd.DataFrame()
    if y.nunique() == 2:
        fpr, tpr, _ = roc_curve(y, prob)
        roc_data = pd.DataFrame({"方法": name, "FPR": fpr, "TPR": tpr})
    return model, metrics, cm_table, roc_data


def logistic_coefficients(model, feature_cols: list[str]) -> pd.DataFrame:
    if not isinstance(model, Pipeline):
        return pd.DataFrame()
    names = get_feature_names(model, feature_cols)
    coef = model.named_steps["model"].coef_[0]
    table = pd.DataFrame(
        {
            "特征": names,
            "标准化系数": coef,
            "OR值_exp_coef": np.exp(np.clip(coef, -30, 30)),
            "绝对系数": np.abs(coef),
            "解释": "OR>1表示该特征增加时模型更倾向判为异常；OR<1表示更倾向判为正常。系数基于标准化/one-hot后的特征。",
        }
    )
    return table.sort_values("绝对系数", ascending=False)


def rf_feature_importance(model, feature_cols: list[str]) -> pd.DataFrame:
    if not isinstance(model, Pipeline):
        return pd.DataFrame()
    names = get_feature_names(model, feature_cols)
    importance = model.named_steps["model"].feature_importances_
    table = pd.DataFrame({"特征": names, "重要性": importance})
    return table.sort_values("重要性", ascending=False)


def make_prediction_table(
    female: pd.DataFrame,
    feature_cols: list[str],
    logistic_model,
    rf_model,
    best_threshold: float,
) -> pd.DataFrame:
    out = ensure_label(normalize_new_data(female))
    for col in feature_cols:
        if col not in out.columns:
            out[col] = np.nan
    z_cols = available_columns(out, Z_RULE_COLS)
    rule_score = out[z_cols].abs().max(axis=1).fillna(0) if z_cols else pd.Series(0.0, index=out.index)
    rule_pred = (rule_score > best_threshold).astype(int)

    X = out[feature_cols]
    logistic_prob = positive_probability(logistic_model, X)
    rf_prob = positive_probability(rf_model, X)
    final_pred = ((logistic_prob >= 0.5) | (rule_pred.to_numpy() == 1)).astype(int)

    keep_cols = available_columns(
        out,
        [
            "序号",
            "孕妇代码",
            "检测孕周",
            "孕周数",
            "孕妇BMI",
            "年龄",
            "13号染色体的Z值",
            "18号染色体的Z值",
            "21号染色体的Z值",
            "X染色体的Z值",
            ANEUPLOIDY_COL,
            LABEL_COL,
        ],
    )
    pred = out[keep_cols].copy()
    pred["Z规则分数"] = rule_score
    pred["Z规则阈值"] = best_threshold
    pred["Z规则判定"] = rule_pred.to_numpy()
    pred["Logistic异常概率"] = logistic_prob
    pred["Logistic判定"] = (logistic_prob >= 0.5).astype(int)
    pred["RandomForest异常概率"] = rf_prob
    pred["RandomForest判定"] = (rf_prob >= 0.5).astype(int)
    pred["最终异常概率"] = logistic_prob
    pred["最终判定标签"] = final_pred
    pred["主要风险因素解释"] = build_explanations(out, feature_cols, logistic_model, best_threshold, logistic_prob, rule_score)
    return pred


def build_explanations(
    df: pd.DataFrame,
    feature_cols: list[str],
    logistic_model,
    best_threshold: float,
    prob: np.ndarray,
    rule_score: pd.Series,
) -> list[str]:
    explanations: list[str] = []
    contribution_text: list[str] | None = None

    if isinstance(logistic_model, Pipeline):
        try:
            feature_names = get_feature_names(logistic_model, feature_cols)
            transformed = logistic_model.named_steps["preprocess"].transform(df[feature_cols])
            coef = logistic_model.named_steps["model"].coef_[0]
            contributions = transformed * coef
            contribution_text = []
            for row in contributions:
                positive_idx = np.argsort(row)[::-1][:3]
                parts = [f"{feature_names[i]}贡献{row[i]:.2f}" for i in positive_idx if row[i] > 0]
                contribution_text.append("；".join(parts) if parts else "无明显正向模型贡献")
        except Exception:
            contribution_text = None

    for i, (_, row) in enumerate(df.iterrows()):
        parts = []
        for col in Z_RULE_COLS:
            if col in df.columns and pd.notna(row[col]) and abs(row[col]) > best_threshold:
                parts.append(f"{col}绝对值超过阈值{best_threshold}")
        if prob[i] >= 0.5:
            parts.append(f"Logistic异常概率{prob[i]:.3f}达到判定阈值")
        if rule_score.iloc[i] <= best_threshold and prob[i] < 0.5:
            parts.append("Z值规则和模型概率均未触发异常阈值")
        if contribution_text is not None:
            parts.append(contribution_text[i])
        explanations.append("；".join(parts))
    return explanations


def save_outputs(
    rule_metrics: pd.DataFrame,
    best_threshold: float,
    model_metrics: pd.DataFrame,
    confusion_tables: pd.DataFrame,
    logistic_coef: pd.DataFrame,
    feature_importance: pd.DataFrame,
    predictions: pd.DataFrame,
) -> None:
    with pd.ExcelWriter(TABLE_DIR / "problem4_rule_metrics.xlsx", engine="openpyxl") as writer:
        rule_metrics.to_excel(writer, sheet_name="阈值比较", index=False)
        pd.DataFrame([{"最佳阈值": best_threshold, "选择规则": "按F1、Recall、Accuracy依次降序选择"}]).to_excel(writer, sheet_name="最佳阈值", index=False)
    with pd.ExcelWriter(TABLE_DIR / "problem4_model_metrics.xlsx", engine="openpyxl") as writer:
        model_metrics.to_excel(writer, sheet_name="模型指标", index=False)
        confusion_tables.to_excel(writer, sheet_name="混淆矩阵", index=False)
    logistic_coef.to_excel(TABLE_DIR / "problem4_logistic_coefficients.xlsx", index=False)
    feature_importance.to_excel(TABLE_DIR / "problem4_feature_importance.xlsx", index=False)
    predictions.to_excel(TABLE_DIR / "problem4_predictions.xlsx", index=False)


def plot_z_boxplots(female: pd.DataFrame) -> None:
    cols = available_columns(female, Z_PLOT_COLS)
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4.5), sharey=True)
    if len(cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        normal = female.loc[female[LABEL_COL] == 0, col].dropna()
        abnormal = female.loc[female[LABEL_COL] == 1, col].dropna()
        ax.boxplot([normal, abnormal], labels=["正常", "异常"], showfliers=True)
        ax.axhline(3, color="red", linestyle="--", linewidth=1)
        ax.axhline(-3, color="red", linestyle="--", linewidth=1)
        ax.set_title(col)
    axes[0].set_ylabel("Z值")
    save_figure(fig, "problem4_z_boxplots")


def plot_correlation_heatmap(female: pd.DataFrame) -> None:
    cols = available_columns(female, [*NUMERIC_FEATURE_CANDIDATES, LABEL_COL])
    corr = female[cols].corr(numeric_only=True)
    if corr.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(corr.index, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("女胎异常判定特征相关性热力图")
    save_figure(fig, "problem4_correlation_heatmap")


def plot_confusion_matrix(predictions: pd.DataFrame) -> None:
    if LABEL_COL not in predictions.columns:
        return
    y = predictions[LABEL_COL].astype(int)
    pred = predictions["最终判定标签"].astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["预测正常", "预测异常"])
    ax.set_yticklabels(["真实正常", "真实异常"])
    ax.set_title("问题4最终判定混淆矩阵")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, "problem4_confusion_matrix")


def plot_roc_curves(roc_data: pd.DataFrame) -> None:
    if roc_data.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for method, sub in roc_data.groupby("方法"):
        ax.plot(sub["FPR"], sub["TPR"], linewidth=1.8, label=str(method))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("假阳性率")
    ax.set_ylabel("真阳性率")
    ax.set_title("问题4 ROC曲线")
    ax.legend()
    save_figure(fig, "problem4_roc_curve")


def plot_feature_importance(logistic_coef: pd.DataFrame, rf_importance: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if not logistic_coef.empty:
        top = logistic_coef.head(12).sort_values("绝对系数")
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
    save_figure(fig, "problem4_feature_importance")


def predict_female_abnormality(new_data: pd.DataFrame) -> pd.DataFrame:
    """
    Predict female-fetus abnormality for new records.

    Returns columns:
    1. 异常概率
    2. 判定标签
    3. 主要风险因素解释
    """
    if not _MODEL_CONTEXT:
        run_problem4()

    model = _MODEL_CONTEXT["logistic_model"]
    feature_cols = _MODEL_CONTEXT["feature_cols"]
    threshold = float(_MODEL_CONTEXT["best_threshold"])
    prepared = normalize_new_data(new_data)
    for col in feature_cols:
        if col not in prepared.columns:
            prepared[col] = np.nan

    z_cols = available_columns(prepared, Z_RULE_COLS)
    rule_score = prepared[z_cols].abs().max(axis=1).fillna(0) if z_cols else pd.Series(0.0, index=prepared.index)
    rule_pred = (rule_score > threshold).astype(int)
    prob = positive_probability(model, prepared[feature_cols])
    label = ((prob >= 0.5) | (rule_pred.to_numpy() == 1)).astype(int)
    explanation = build_explanations(prepared, feature_cols, model, threshold, prob, rule_score)
    return pd.DataFrame({"异常概率": prob, "判定标签": label, "主要风险因素解释": explanation}, index=new_data.index)


def run_problem4(female: pd.DataFrame | None = None, data_path: Path | str = DEFAULT_DATA_PATH) -> dict[str, pd.DataFrame]:
    ensure_directories()
    setup_matplotlib_chinese()
    if female is None:
        female = run_preprocess(data_path)["female"]

    female = ensure_label(normalize_new_data(female))
    X, y, feature_cols, numeric_cols, categorical_cols = prepare_model_data(female)

    rule_metrics, best_threshold = evaluate_rule_thresholds(female)
    logistic_model, logistic_metrics, logistic_cm, logistic_roc = evaluate_model(
        "Logistic回归",
        make_logistic_pipeline(numeric_cols, categorical_cols),
        X,
        y,
    )
    rf_model, rf_metrics, rf_cm, rf_roc = evaluate_model(
        "RandomForest",
        make_rf_pipeline(numeric_cols, categorical_cols),
        X,
        y,
    )

    predictions = make_prediction_table(female, feature_cols, logistic_model, rf_model, best_threshold)
    final_metrics = pd.DataFrame(
        [
            {
                "方法": "最终判定_Logistic或Z规则",
                "评估方式": "全样本规则与最终训练模型输出",
                "样本数": int(len(y)),
                "异常样本数": int(y.sum()),
                "正常样本数": int(len(y) - y.sum()),
                **safe_binary_metrics(predictions[LABEL_COL].astype(int), predictions["最终判定标签"].astype(int), predictions["最终异常概率"].to_numpy()),
            }
        ]
    )
    final_cm = confusion_matrix(predictions[LABEL_COL].astype(int), predictions["最终判定标签"].astype(int), labels=[0, 1])
    final_cm_table = pd.DataFrame(
        [
            {"方法": "最终判定_Logistic或Z规则", "真实类别": "正常", "预测正常": int(final_cm[0, 0]), "预测异常": int(final_cm[0, 1])},
            {"方法": "最终判定_Logistic或Z规则", "真实类别": "异常", "预测正常": int(final_cm[1, 0]), "预测异常": int(final_cm[1, 1])},
        ]
    )

    model_metrics = pd.concat([logistic_metrics, rf_metrics, final_metrics], ignore_index=True)
    confusion_tables = pd.concat([logistic_cm, rf_cm, final_cm_table], ignore_index=True)
    roc_data = pd.concat([logistic_roc, rf_roc], ignore_index=True)
    logistic_coef = logistic_coefficients(logistic_model, feature_cols)
    feature_importance = rf_feature_importance(rf_model, feature_cols)

    save_outputs(rule_metrics, best_threshold, model_metrics, confusion_tables, logistic_coef, feature_importance, predictions)
    plot_z_boxplots(female)
    plot_correlation_heatmap(female)
    plot_confusion_matrix(predictions)
    plot_roc_curves(roc_data)
    plot_feature_importance(logistic_coef, feature_importance)

    _MODEL_CONTEXT.clear()
    _MODEL_CONTEXT.update(
        {
            "logistic_model": logistic_model,
            "rf_model": rf_model,
            "feature_cols": feature_cols,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "best_threshold": best_threshold,
        }
    )

    return {
        "rule_metrics": rule_metrics,
        "model_metrics": model_metrics,
        "logistic_coefficients": logistic_coef,
        "feature_importance": feature_importance,
        "predictions": predictions,
    }


if __name__ == "__main__":
    run_problem4()
