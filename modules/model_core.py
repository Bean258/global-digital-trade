"""三个贸易预测目标共用的随机森林建模核心。"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_CANDIDATES = [
    "year",
    "GDP_USD",
    "人口",
    "互联网使用率_pct",
    "固定宽带订阅_每百人",
    "官方汇率_本币兑美元",
]


def train_random_forest(
    data,
    target,
    test_share=0.20,
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=3,
    random_state=42,
):
    """按年份留出测试集，训练随机森林并返回指标、预测结果和特征重要性。"""
    if target not in data.columns:
        raise ValueError(f"数据中不存在预测目标：{target}")

    model_data = data.copy()
    model_data["year"] = pd.to_numeric(model_data["year"], errors="coerce")
    model_data[target] = pd.to_numeric(model_data[target], errors="coerce")
    model_data = model_data.dropna(subset=["country_code", "year"])
    model_data["year"] = model_data["year"].astype(int)
    model_data = model_data.sort_values(["country_code", "year"])
    model_data = model_data.drop_duplicates(["country_code", "year"], keep="last")
    lag_col = f"{target}_lag1"
    # 只匹配严格上一自然年度，避免把跨年度缺口误当作一期滞后。
    previous = model_data[["country_code", "year", target]].copy()
    previous["year"] = previous["year"] + 1
    previous = previous.rename(columns={target: lag_col})
    model_data = model_data.merge(
        previous, on=["country_code", "year"], how="left", validate="one_to_one"
    )

    numeric_features = [
        col for col in NUMERIC_CANDIDATES + [lag_col]
        if col in model_data.columns and model_data[col].notna().any()
    ]
    categorical_features = ["country_code"]

    model_data[target] = pd.to_numeric(model_data[target], errors="coerce")
    model_data = model_data.replace([np.inf, -np.inf], np.nan)
    model_data = model_data.dropna(subset=[target])
    model_data = model_data[model_data[target] >= 0]

    years = np.sort(model_data["year"].dropna().unique())
    if len(years) < 8:
        raise ValueError("可用于建模的年份不足8年，无法进行合理的时间留出测试。")

    n_test_years = max(2, int(np.ceil(len(years) * float(test_share))))
    n_test_years = min(n_test_years, len(years) - 2)
    test_years = years[-n_test_years:]
    train = model_data[~model_data["year"].isin(test_years)]
    test = model_data[model_data["year"].isin(test_years)]

    if len(train) < 50 or len(test) < 10:
        raise ValueError(
            f"训练记录{len(train):,}条、测试记录{len(test):,}条，数量不足。"
            "请扩大年份范围或检查WTO与WDI匹配情况。"
        )
    if not numeric_features:
        raise ValueError("没有可用于训练的数值型解释变量，请检查WDI指标获取情况。")

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            ("country", OneHotEncoder(handle_unknown="ignore"), categorical_features),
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

    feature_columns = numeric_features + categorical_features
    X_train = train[feature_columns]
    X_test = test[feature_columns]
    y_train = train[target].astype(float)
    y_test = test[target].astype(float)

    # 与原程序一致：对偏态贸易金额使用log1p训练，再通过expm1还原美元金额。
    model.fit(X_train, np.log1p(y_train.clip(lower=0)))
    rf_pred = np.maximum(0, np.expm1(model.predict(X_test)))

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    baseline_pred = np.maximum(
        0, baseline.predict(np.zeros((len(y_test), 1)))
    )

    def metric_row(name, actual, predicted):
        actual_array = np.asarray(actual, dtype=float)
        predicted_array = np.asarray(predicted, dtype=float)
        absolute_error = np.abs(actual_array - predicted_array)
        denominator = float(np.sum(np.abs(actual_array)))
        wape = float(np.sum(absolute_error) / denominator * 100.0) if denominator > 0 else np.nan
        rmsle = float(np.sqrt(mean_squared_error(
            np.log1p(np.maximum(actual_array, 0.0)),
            np.log1p(np.maximum(predicted_array, 0.0)),
        )))
        return {
            "模型": name,
            "MAE_USD": mean_absolute_error(actual_array, predicted_array),
            "RMSE_USD": np.sqrt(mean_squared_error(actual_array, predicted_array)),
            "R2": r2_score(actual_array, predicted_array),
            "WAPE_pct": wape,
            "MdAE_USD": median_absolute_error(actual_array, predicted_array),
            "RMSLE": rmsle,
        }

    metric_df = pd.DataFrame([
        metric_row("随机森林", y_test, rf_pred),
        metric_row("训练集均值基准", y_test, baseline_pred),
    ])

    result = test[
        ["country_code", "country_name", "year", target]
    ].copy()
    result = result.rename(columns={target: "实际值_USD"})
    result["随机森林预测值_USD"] = rf_pred
    result["均值基准预测值_USD"] = baseline_pred

    fitted_preprocessor = model.named_steps["preprocess"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    importances = model.named_steps["model"].feature_importances_
    importance = pd.DataFrame({
        "特征": feature_names,
        "重要性": importances,
    }).sort_values("重要性", ascending=False).head(20)
    importance["特征"] = (
        importance["特征"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("country__country_code_", "国家：", regex=False)
    )

    return {
        "model": model,
        "metrics": metric_df,
        "result": result.reset_index(drop=True),
        "importance": importance.reset_index(drop=True),
        "train_size": len(train),
        "test_size": len(test),
        "test_year_start": int(np.min(test_years)),
        "test_year_end": int(np.max(test_years)),
        "numeric_features": numeric_features,
        "parameters": {
            "test_share": float(test_share),
            "n_estimators": int(n_estimators),
            "max_depth": int(max_depth),
            "min_samples_leaf": int(min_samples_leaf),
        },
    }
