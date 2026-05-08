from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.graphics.gofplots import qqplot
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .data_preprocess import run_preprocess
from .utils import (
    DEFAULT_DATA_PATH,
    FIGURE_DIR,
    TABLE_DIR,
    available_columns,
    ensure_directories,
    save_figure,
    setup_matplotlib_chinese,
)


Y_COL = "Y染色体浓度"
CORE_X = ["孕周数", "孕妇BMI"]
CONTROL_CANDIDATES = [
    "年龄",
    "身高",
    "体重",
    "GC含量",
    "原始读段数",
    "在参考基因组上比对的比例",
    "重复读段的比例",
    "唯一比对的读段数",
    "被过滤掉读段数的比例",
    "检测抽血次数",
]
GROUP_COL = "孕妇代码"


def _q(col: str) -> str:
    """Quote Chinese column names for statsmodels formula."""
    return f"Q('{col}')"


def _formula(y_col: str, variables: list[str], interaction: bool = False) -> str:
    terms = [_q(col) for col in variables]
    if interaction and {"孕周数", "孕妇BMI"}.issubset(variables):
        terms.append(f"{_q('孕周数')}:{_q('孕妇BMI')}")
    return f"{_q(y_col)} ~ " + " + ".join(terms)


def _model_data(df: pd.DataFrame, variables: list[str], need_group: bool = False) -> pd.DataFrame:
    cols = [Y_COL, *variables]
    if need_group and GROUP_COL in df.columns:
        cols.append(GROUP_COL)
    cols = list(dict.fromkeys(cols))
    return df[cols].dropna(subset=[Y_COL, *variables]).copy()


def _safe_fit_ols(df: pd.DataFrame, variables: list[str], interaction: bool = False):
    model_df = _model_data(df, variables, need_group=True)
    min_n = max(len(variables) + 3 + int(interaction), 8)
    if len(model_df) < min_n:
        return None, model_df
    result = smf.ols(_formula(Y_COL, variables, interaction=interaction), data=model_df).fit()
    return result, model_df


def _cluster_robust_result(result, model_df: pd.DataFrame):
    """Use cluster robust standard errors when the same pregnant woman has repeated tests."""
    if result is None or GROUP_COL not in model_df.columns:
        return None
    groups = model_df[GROUP_COL].astype(str)
    if groups.nunique() < 2 or groups.value_counts().max() < 2:
        return None
    return result.get_robustcov_results(cov_type="cluster", groups=groups)


def _series_from_result_values(values, names: list[str]) -> pd.Series:
    if isinstance(values, pd.Series):
        return values
    return pd.Series(values, index=names)


def _coefficient_rows(result, model_name: str, se_type: str, base_result=None) -> list[dict]:
    if result is None:
        return []
    base_result = base_result or result
    names = list(base_result.model.exog_names)
    params = _series_from_result_values(result.params, names)
    bse = _series_from_result_values(result.bse, names)
    tvalues = _series_from_result_values(result.tvalues, names)
    pvalues = _series_from_result_values(result.pvalues, names)

    rows = []
    for name in names:
        rows.append(
            {
                "模型": model_name,
                "标准误类型": se_type,
                "变量": name,
                "回归系数": float(params.loc[name]),
                "标准误": float(bse.loc[name]),
                "t值": float(tvalues.loc[name]),
                "p值": float(pvalues.loc[name]),
                "R²": float(base_result.rsquared),
                "调整R²": float(base_result.rsquared_adj),
                "AIC": float(base_result.aic),
                "BIC": float(base_result.bic),
                "样本量": int(base_result.nobs),
            }
        )
    return rows


def correlation_analysis(male: pd.DataFrame) -> dict[str, pd.DataFrame]:
    variables = [Y_COL, *CORE_X, *available_columns(male, CONTROL_CANDIDATES)]
    data = male[available_columns(male, variables)].copy()

    pearson_corr = data.corr(method="pearson")
    spearman_corr = data.corr(method="spearman")
    pearson_p = pd.DataFrame(np.nan, index=data.columns, columns=data.columns)
    spearman_p = pd.DataFrame(np.nan, index=data.columns, columns=data.columns)

    for x, y in combinations(data.columns, 2):
        pair = data[[x, y]].dropna()
        if len(pair) >= 3 and pair[x].nunique() > 1 and pair[y].nunique() > 1:
            pearson_p.loc[x, y] = pearson_p.loc[y, x] = stats.pearsonr(pair[x], pair[y]).pvalue
            spearman_p.loc[x, y] = spearman_p.loc[y, x] = stats.spearmanr(pair[x], pair[y]).pvalue
    np.fill_diagonal(pearson_p.values, 0.0)
    np.fill_diagonal(spearman_p.values, 0.0)

    return {
        "pearson_corr": pearson_corr,
        "pearson_p": pearson_p,
        "spearman_corr": spearman_corr,
        "spearman_p": spearman_p,
    }


def save_correlation(corr: dict[str, pd.DataFrame]) -> Path:
    path = TABLE_DIR / "problem1_correlation.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        corr["pearson_corr"].to_excel(writer, sheet_name="Pearson相关系数")
        corr["pearson_p"].to_excel(writer, sheet_name="Pearson_P值")
        corr["spearman_corr"].to_excel(writer, sheet_name="Spearman相关系数")
        corr["spearman_p"].to_excel(writer, sheet_name="Spearman_P值")
    return path


def forward_select_by_aic(male: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """
    AIC forward selection for model 5.

    Core variables are forced into the model; controls are added only when AIC improves.
    This keeps the model relatively conservative for a limited sample.
    """
    selected = CORE_X.copy()
    candidates = available_columns(male, CONTROL_CANDIDATES)
    rows = []

    base_result, base_df = _safe_fit_ols(male, selected)
    if base_result is None:
        return selected, pd.DataFrame([{"步骤": 0, "动作": "样本不足，无法筛选", "AIC": np.nan, "变量集合": ", ".join(selected)}])

    current_aic = float(base_result.aic)
    rows.append({"步骤": 0, "动作": "初始模型", "加入变量": "", "AIC": current_aic, "BIC": float(base_result.bic), "样本量": len(base_df), "变量集合": ", ".join(selected)})

    step = 1
    while candidates:
        trial_rows = []
        for var in candidates:
            trial_vars = selected + [var]
            result, model_df = _safe_fit_ols(male, trial_vars)
            if result is None:
                continue
            trial_rows.append((var, float(result.aic), float(result.bic), len(model_df), trial_vars))
        if not trial_rows:
            break

        best_var, best_aic, best_bic, best_n, best_vars = min(trial_rows, key=lambda item: item[1])
        if best_aic < current_aic - 1e-8:
            selected = best_vars
            candidates.remove(best_var)
            current_aic = best_aic
            rows.append({"步骤": step, "动作": "加入变量", "加入变量": best_var, "AIC": best_aic, "BIC": best_bic, "样本量": best_n, "变量集合": ", ".join(selected)})
            step += 1
        else:
            rows.append({"步骤": step, "动作": "停止：AIC不再下降", "加入变量": "", "AIC": current_aic, "BIC": np.nan, "样本量": np.nan, "变量集合": ", ".join(selected)})
            break

    return selected, pd.DataFrame(rows)


def fit_models(male: pd.DataFrame) -> tuple[dict[str, dict], pd.DataFrame]:
    selected_controls, selection_log = forward_select_by_aic(male)
    specs = {
        "模型1_Y~孕周数": {"variables": ["孕周数"], "interaction": False},
        "模型2_Y~BMI": {"variables": ["孕妇BMI"], "interaction": False},
        "模型3_Y~孕周数+BMI": {"variables": CORE_X, "interaction": False},
        "模型4_含孕周BMI交互": {"variables": CORE_X, "interaction": True},
        "模型5_AIC控制变量": {"variables": selected_controls, "interaction": False},
    }

    fitted: dict[str, dict] = {}
    coef_rows = []
    overview_rows = []

    for model_name, spec in specs.items():
        result, model_df = _safe_fit_ols(male, spec["variables"], interaction=spec["interaction"])
        robust = _cluster_robust_result(result, model_df)
        fitted[model_name] = {"result": result, "robust": robust, "data": model_df, **spec}

        if result is None:
            overview_rows.append({"模型": model_name, "状态": "样本不足", "样本量": len(model_df)})
            continue

        coef_rows.extend(_coefficient_rows(result, model_name, "普通OLS"))
        if robust is not None:
            coef_rows.extend(_coefficient_rows(robust, model_name, "按孕妇代码聚类稳健SE", base_result=result))

        overview_rows.append(
            {
                "模型": model_name,
                "状态": "已拟合",
                "公式": _formula(Y_COL, spec["variables"], interaction=spec["interaction"]),
                "样本量": int(result.nobs),
                "R²": float(result.rsquared),
                "调整R²": float(result.rsquared_adj),
                "AIC": float(result.aic),
                "BIC": float(result.bic),
                "是否有聚类稳健SE": robust is not None,
            }
        )

    regression = pd.DataFrame(coef_rows)
    overview = pd.DataFrame(overview_rows)
    return fitted, {"coefficients": regression, "overview": overview, "selection": selection_log}


def compute_vif_for_result(result, model_name: str) -> pd.DataFrame:
    if result is None:
        return pd.DataFrame()
    exog = pd.DataFrame(result.model.exog, columns=result.model.exog_names)
    rows = []
    for i, col in enumerate(exog.columns):
        if col.lower() in {"intercept", "const"}:
            continue
        try:
            vif = variance_inflation_factor(exog.values, i)
        except Exception:
            vif = np.nan
        rows.append({"模型": model_name, "变量": col, "VIF": float(vif) if pd.notna(vif) else np.nan})
    return pd.DataFrame(rows)


def compute_vif_tables(fitted: dict[str, dict]) -> pd.DataFrame:
    tables = []
    for model_name in ["模型3_Y~孕周数+BMI", "模型4_含孕周BMI交互", "模型5_AIC控制变量"]:
        tables.append(compute_vif_for_result(fitted[model_name]["result"], model_name))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def save_regression_outputs(regression_outputs: dict[str, pd.DataFrame], vif: pd.DataFrame) -> None:
    notes = pd.DataFrame(
        [
            {
                "说明": "若孕周数系数显著为正，表示在其他变量不变时，孕周越大，男胎Y染色体浓度平均越高，检测达到阈值的可能性通常更大；这是相关关系，不等同于因果证明。"
            },
            {
                "说明": "若BMI系数显著为负，表示在其他变量不变时，BMI越高，观测到的Y染色体浓度平均越低，可能与母体体量对胎儿游离DNA比例的稀释有关，但仍需谨慎解释。"
            },
            {
                "说明": "若孕周数和BMI交互项显著，表示孕周对Y浓度的影响会随BMI变化，或BMI影响会随孕周变化，因此不同BMI人群的最佳检测时点可能不同。"
            },
            {
                "说明": "小样本和重复检测会使p值、置信区间、AIC选择和正态残差假设更不稳定；多重比较、异常值、缺失机制和未观测混杂都可能影响显著性结论。"
            },
        ]
    )

    with pd.ExcelWriter(TABLE_DIR / "problem1_regression_summary.xlsx", engine="openpyxl") as writer:
        regression_outputs["overview"].to_excel(writer, sheet_name="模型整体指标", index=False)
        regression_outputs["coefficients"].to_excel(writer, sheet_name="回归系数", index=False)
        regression_outputs["selection"].to_excel(writer, sheet_name="模型5_AIC筛选", index=False)
        notes.to_excel(writer, sheet_name="解释说明", index=False)
    vif.to_excel(TABLE_DIR / "problem1_vif.xlsx", index=False)


def plot_scatter_with_fit(male: pd.DataFrame, x_col: str, file_stem: str, title: str) -> None:
    plot_df = male[[x_col, Y_COL]].dropna()
    if len(plot_df) < 3 or plot_df[x_col].nunique() < 2:
        return

    slope, intercept, r_value, p_value, _ = stats.linregress(plot_df[x_col], plot_df[Y_COL])
    xs = np.linspace(plot_df[x_col].min(), plot_df[x_col].max(), 100)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(plot_df[x_col], plot_df[Y_COL], alpha=0.7, s=24)
    ax.plot(xs, intercept + slope * xs, color="red", linewidth=1.6, label=f"线性拟合 p={p_value:.3g}")
    ax.set_xlabel(x_col)
    ax.set_ylabel(Y_COL)
    ax.set_title(title)
    ax.legend()
    save_figure(fig, file_stem)


def plot_prediction_heatmap(fitted: dict[str, dict]) -> None:
    model_info = fitted.get("模型4_含孕周BMI交互")
    result = model_info.get("result") if model_info else None
    data = model_info.get("data") if model_info else None
    if result is None or data is None or data.empty:
        return

    week_grid = np.linspace(data["孕周数"].quantile(0.02), data["孕周数"].quantile(0.98), 80)
    bmi_grid = np.linspace(data["孕妇BMI"].quantile(0.02), data["孕妇BMI"].quantile(0.98), 80)
    xx, yy = np.meshgrid(week_grid, bmi_grid)
    pred_df = pd.DataFrame({"孕周数": xx.ravel(), "孕妇BMI": yy.ravel()})
    zz = result.predict(pred_df).to_numpy().reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5))
    contour = ax.contourf(xx, yy, zz, levels=18, cmap="viridis")
    cbar = fig.colorbar(contour, ax=ax)
    cbar.set_label("预测Y染色体浓度")
    ax.set_xlabel("孕周数")
    ax.set_ylabel("孕妇BMI")
    ax.set_title("孕周数-BMI二维预测热力图")
    save_figure(fig, "problem1_week_bmi_prediction_heatmap")


def plot_residual_diagnostics(result) -> None:
    if result is None:
        return
    fitted = result.fittedvalues
    residuals = result.resid

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=25, edgecolor="white", alpha=0.85)
    ax.set_xlabel("残差")
    ax.set_ylabel("频数")
    ax.set_title("问题1回归残差直方图")
    save_figure(fig, "problem1_residual_hist")

    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    qqplot(residuals, line="45", fit=True, ax=ax)
    ax.set_title("问题1回归残差QQ图")
    save_figure(fig, "problem1_residual_qq")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(fitted, residuals, alpha=0.7, s=24)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.2)
    ax.set_xlabel("拟合值")
    ax.set_ylabel("残差")
    ax.set_title("拟合值 vs 残差")
    save_figure(fig, "problem1_fitted_vs_residual")


def plot_basic_relationships(male: pd.DataFrame, fitted: dict[str, dict]) -> None:
    plot_scatter_with_fit(male, "孕周数", "problem1_y_vs_week_fit", "Y染色体浓度 vs 孕周数")
    plot_scatter_with_fit(male, "孕妇BMI", "problem1_y_vs_bmi_fit", "Y染色体浓度 vs BMI")
    plot_prediction_heatmap(fitted)

    # Residual diagnostics use model 5 when available; otherwise model 3.
    diagnostic_result = fitted["模型5_AIC控制变量"]["result"] or fitted["模型3_Y~孕周数+BMI"]["result"]
    plot_residual_diagnostics(diagnostic_result)


def run_problem1(male: pd.DataFrame | None = None, data_path: Path | str = DEFAULT_DATA_PATH) -> dict[str, object]:
    """
    Run problem 1.

    Notes for interpretation:
    - A significantly positive gestational-week coefficient means Y concentration tends to
      increase with gestational age under the fitted model.
    - A significantly negative BMI coefficient means higher BMI is associated with lower
      observed Y concentration after controlling for included covariates.
    - A significant interaction means the week effect depends on BMI, so timing should not
      be described by one common slope for all BMI levels.
    - With limited and repeated-measure data, p-values are sensitive to model specification,
      outliers, missingness and unobserved confounding; significance is not clinical causality.
    """
    ensure_directories()
    setup_matplotlib_chinese()
    if male is None:
        male = run_preprocess(data_path)["male"]

    required = [Y_COL, *CORE_X]
    missing = [col for col in required if col not in male.columns]
    if missing:
        raise KeyError(f"问题1缺少必要字段: {missing}")

    corr = correlation_analysis(male)
    save_correlation(corr)

    fitted, regression_outputs = fit_models(male)
    vif = compute_vif_tables(fitted)
    save_regression_outputs(regression_outputs, vif)
    plot_basic_relationships(male, fitted)

    return {"correlation": corr, "models": fitted, "regression": regression_outputs, "vif": vif}


if __name__ == "__main__":
    run_problem1()
