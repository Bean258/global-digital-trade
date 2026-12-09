"""全球多经济体未来五年贸易预测（随机森林递归预测）。

未来宏观解释变量采用各经济体最近五个可用年度的历史趋势外推；
贸易目标采用逐年递归方式预测，上一年预测值作为下一年的滞后输入。
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MACRO_COLUMNS = [
    "GDP_USD",
    "人口",
    "互联网使用率_pct",
    "固定宽带订阅_每百人",
    "官方汇率_本币兑美元",
]

TARGET_LABELS = {
    "商品出口额_USD": "商品出口额",
    "商品进口额_USD": "商品进口额",
    "digital_service_export_USD": "数字服务出口额",
}

# 情景调整作用于历史趋势，而不是直接指定未来贸易额。
SCENARIO_ADJUSTMENTS = {
    "低增长情景": {
        "gdp_growth": -0.02,
        "population_growth": -0.005,
        "internet_slope": -1.0,
        "broadband_slope": -2.0,
        "fx_growth": 0.02,
    },
    "基准情景": {
        "gdp_growth": 0.0,
        "population_growth": 0.0,
        "internet_slope": 0.0,
        "broadband_slope": 0.0,
        "fx_growth": 0.0,
    },
    "高增长情景": {
        "gdp_growth": 0.02,
        "population_growth": 0.005,
        "internet_slope": 1.0,
        "broadband_slope": 2.0,
        "fx_growth": -0.02,
    },
}


def _recent_slope(history, column, log_scale=False):
    """用最近最多五个非空观测值估计年度趋势。"""
    if column not in history.columns:
        return 0.0, np.nan, None
    part = history[["year", column]].copy()
    part[column] = pd.to_numeric(part[column], errors="coerce")
    part["year"] = pd.to_numeric(part["year"], errors="coerce")
    part = part.replace([np.inf, -np.inf], np.nan).dropna()
    part = part.sort_values("year").tail(5)
    if part.empty:
        return 0.0, np.nan, None

    last_value = float(part.iloc[-1][column])
    last_year = int(part.iloc[-1]["year"])
    if len(part) < 2:
        return 0.0, last_value, last_year

    x = part["year"].to_numpy(dtype=float)
    y = part[column].to_numpy(dtype=float)
    if log_scale:
        positive = y > 0
        x, y = x[positive], y[positive]
        if len(y) < 2:
            return 0.0, last_value, last_year
        slope = float(np.polyfit(x, np.log(y), 1)[0])
    else:
        slope = float(np.polyfit(x, y, 1)[0])
    if not np.isfinite(slope):
        slope = 0.0
    return slope, last_value, last_year


def _project_macros(country_history, future_year, scenario):
    """根据历史趋势和情景调整，生成指定经济体某一未来年份的宏观变量。"""
    adjustment = SCENARIO_ADJUSTMENTS[scenario]
    projected = {}

    log_specs = {
        "GDP_USD": ("gdp_growth", -0.15, 0.20),
        "人口": ("population_growth", -0.03, 0.05),
        "官方汇率_本币兑美元": ("fx_growth", -0.10, 0.10),
    }
    for column, (adjustment_key, lower, upper) in log_specs.items():
        if column not in country_history.columns:
            continue
        slope, last_value, last_year = _recent_slope(country_history, column, log_scale=True)
        if not np.isfinite(last_value):
            projected[column] = np.nan
            continue
        historical_growth = float(np.exp(slope) - 1.0)
        growth = np.clip(
            historical_growth + adjustment[adjustment_key], lower, upper
        )
        steps = max(1, int(future_year) - int(last_year))
        projected[column] = max(0.0, last_value * ((1.0 + growth) ** steps))

    linear_specs = {
        "互联网使用率_pct": ("internet_slope", 0.0, 100.0),
        "固定宽带订阅_每百人": ("broadband_slope", 0.0, None),
    }
    for column, (adjustment_key, lower, upper) in linear_specs.items():
        if column not in country_history.columns:
            continue
        slope, last_value, last_year = _recent_slope(country_history, column, log_scale=False)
        if not np.isfinite(last_value):
            projected[column] = np.nan
            continue
        adjusted_slope = slope + adjustment[adjustment_key]
        steps = max(1, int(future_year) - int(last_year))
        value = last_value + adjusted_slope * steps
        if upper is None:
            projected[column] = max(lower, value)
        else:
            projected[column] = float(np.clip(value, lower, upper))

    return projected


def forecast_five_years(
    data,
    target,
    scenario="基准情景",
    n_estimators=400,
    max_depth=8,
    min_samples_leaf=3,
    random_state=42,
    current_year=None,
):
    """训练全球面板随机森林，并递归生成未来五年各经济体及全球汇总预测。

    为保证全球汇总年份可比，每个目标仅纳入基准年有该指标实际值的经济体。
    全球汇总是这些可用经济体的合计，不冒充完整世界统计总额。
    """
    if target not in TARGET_LABELS:
        raise ValueError(f"不支持的预测目标：{target}")
    if scenario not in SCENARIO_ADJUSTMENTS:
        raise ValueError(f"不支持的情景：{scenario}")
    required = {"country_code", "country_name", "year", target}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError("数据缺少必要字段：" + "、".join(missing))

    panel = data.copy()
    panel["country_code"] = panel["country_code"].astype("string").str.strip().str.upper()
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce")
    panel[target] = pd.to_numeric(panel[target], errors="coerce")
    panel = panel.replace([np.inf, -np.inf], np.nan)
    panel = panel.dropna(subset=["country_code", "year"])
    panel["year"] = panel["year"].astype(int)
    panel = panel[panel["country_code"].ne("")]
    panel = panel.sort_values(["country_code", "year"])
    panel = panel.drop_duplicates(["country_code", "year"], keep="last")

    valid_target = panel[target].notna() & panel[target].ge(0)
    if not valid_target.any():
        raise ValueError(f"当前数据没有有效的{TARGET_LABELS[target]}历史记录。")

    base_year = int(panel.loc[valid_target, "year"].max())
    historical = panel[panel["year"] <= base_year].copy()
    historical = historical[historical[target].isna() | historical[target].ge(0)]

    lag_column = f"{target}_lag1"
    previous = historical[["country_code", "year", target]].copy()
    previous["year"] = previous["year"] + 1
    previous = previous.rename(columns={target: lag_column})
    training = historical.merge(
        previous,
        on=["country_code", "year"],
        how="left",
        validate="one_to_one",
    )
    training = training.dropna(subset=[target, lag_column])
    training = training[(training[target] >= 0) & (training[lag_column] >= 0)]

    if len(training) < 50:
        raise ValueError(
            f"能够用于递归预测训练的连续年度记录只有{len(training):,}条，至少需要50条。"
            "请扩大数据年份范围，或检查各经济体是否存在连续年度数据。"
        )

    macro_features = [
        column for column in MACRO_COLUMNS
        if column in training.columns and training[column].notna().any()
    ]
    numeric_features = ["year"] + macro_features + [lag_column]
    feature_columns = numeric_features + ["country_code"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            ("country", OneHotEncoder(handle_unknown="ignore"), ["country_code"]),
        ],
        remainder="drop",
    )
    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=int(n_estimators),
                    max_depth=int(max_depth),
                    min_samples_leaf=int(min_samples_leaf),
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    X_train = training[feature_columns].copy()
    y_train = training[target].astype(float)
    model.fit(X_train, np.log1p(y_train))

    # 以目标指标最新可用年份作为共同预测起点，确保各经济体预测年份一致。
    base_rows = historical[
        historical["year"].eq(base_year)
        & historical[target].notna()
        & historical[target].ge(0)
    ].copy()
    if base_rows.empty:
        raise ValueError("最新可用年份没有可用于启动未来预测的经济体记录。")

    if current_year is None:
        current_year = int(pd.Timestamp.now().year)
    forecast_origin_year = max(base_year, int(current_year))
    forecast_end_year = forecast_origin_year + 5

    country_forecasts = []
    bridge_forecasts = []
    for _, base_row in base_rows.iterrows():
        code = str(base_row["country_code"])
        country_history = historical[historical["country_code"].eq(code)].copy()
        last_target = float(base_row[target])
        raw_country_name = base_row.get("country_name", "")
        country_name = code if pd.isna(raw_country_name) else str(raw_country_name).strip()
        if not country_name or country_name.lower() == "nan":
            country_name = code

        for future_year in range(base_year + 1, forecast_end_year + 1):
            macro_values = _project_macros(country_history, future_year, scenario)
            row = {
                "year": future_year,
                lag_column: last_target,
                "country_code": code,
            }
            for column in macro_features:
                row[column] = macro_values.get(column, np.nan)
            future_X = pd.DataFrame([row], columns=feature_columns)
            predicted_log = float(model.predict(future_X)[0])
            prediction = float(np.expm1(np.clip(predicted_log, 0.0, 40.0)))
            prediction = max(0.0, prediction) if np.isfinite(prediction) else np.nan
            if not np.isfinite(prediction):
                raise ValueError(f"{country_name}在{future_year}年的预测结果不是有效数值。")

            record = {
                "country_code": code,
                "country_name": country_name,
                "year": future_year,
                "预测值_USD": prediction,
                "预测目标": TARGET_LABELS[target],
                "预测情景": scenario,
                "基准年份": base_year,
            }
            if future_year <= forecast_origin_year:
                # 数据年份落后于当前年份时，先递归补齐中间年份；这些值不作为未来五年结果展示。
                bridge_forecasts.append(record)
            else:
                country_forecasts.append(record)
            # 递归：本年预测值成为下一年的滞后贸易额。
            last_target = prediction

    forecast_df = pd.DataFrame(country_forecasts)
    bridge_df = pd.DataFrame(bridge_forecasts)
    global_forecast = (
        forecast_df.groupby("year", as_index=False)
        .agg(
            全球汇总预测值_USD=("预测值_USD", "sum"),
            参与汇总经济体数=("country_code", "nunique"),
        )
        .sort_values("year")
    )
    global_bridge = (
        bridge_df.groupby("year", as_index=False)
        .agg(
            过渡年份估算值_USD=("预测值_USD", "sum"),
            参与估算经济体数=("country_code", "nunique"),
        )
        .sort_values("year")
        if not bridge_df.empty
        else pd.DataFrame(columns=["year", "过渡年份估算值_USD", "参与估算经济体数"])
    )

    eligible_codes = set(base_rows["country_code"].astype(str))
    historical_global = (
        historical[
            historical["country_code"].astype(str).isin(eligible_codes)
            & historical[target].notna()
            & historical[target].ge(0)
        ]
        .groupby("year", as_index=False)
        .agg(
            历史实际值_USD=(target, "sum"),
            历史覆盖经济体数=("country_code", "nunique"),
        )
        .sort_values("year")
    )

    return {
        "target": target,
        "target_label": TARGET_LABELS[target],
        "scenario": scenario,
        "base_year": base_year,
        "forecast_origin_year": forecast_origin_year,
        "forecast_start_year": forecast_origin_year + 1,
        "forecast_end_year": forecast_end_year,
        "country_count": int(base_rows["country_code"].nunique()),
        "training_samples": int(len(training)),
        "forecast": forecast_df,
        "bridge_forecast": bridge_df,
        "global_forecast": global_forecast,
        "global_bridge": global_bridge,
        "historical_global": historical_global,
        "model": model,
        "parameters": {
            "n_estimators": int(n_estimators),
            "max_depth": int(max_depth),
            "min_samples_leaf": int(min_samples_leaf),
        },
        "scenario_note": (
            "宏观变量按各经济体最近最多五个可用年度的历史趋势外推；"
            "低/高增长情景分别对GDP、人口、互联网普及率、宽带和汇率趋势施加调整。"
        ),
    }
