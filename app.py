import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="全球数字贸易智能预测平台", page_icon="🌐", layout="wide")
st.title("全球数字贸易智能预测平台")
st.caption("全球多经济体年度面板数据｜随机森林回归｜真实统计数据")

st.warning(
    "研究说明：本平台使用全球经济体年度面板数据。各指标的统计口径和覆盖年份可能不同，"
    "程序按经济体代码与年份合并，并保留完整数据。模型采用时间顺序测试，"
    "测试集为较晚年份。预测结果属于探索性分析，不代表因果关系或可靠的长期预测。"
)

WB_API = "https://api.worldbank.org/v2"

INDICATORS = {
    "TX.VAL.MRCH.CD.WT": "商品出口额_USD",
    "TM.VAL.MRCH.CD.WT": "商品进口额_USD",
    "NY.GDP.MKTP.CD": "GDP_USD",
    "SP.POP.TOTL": "人口",
    "IT.NET.USER.ZS": "互联网使用率_pct",
    "IT.NET.BBND.P2": "固定宽带订阅_每百人",
    "PA.NUS.FCRF": "官方汇率_本币兑美元",
}

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_wdi(indicator, start_year, end_year):
    url = f"{WB_API}/country/all/indicator/{indicator}"
    params = {
        "format": "json",
        "date": f"{start_year}:{end_year}",
        "per_page": 20000
    }
    response = requests.get(url, params=params, timeout=90)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        return pd.DataFrame(columns=["country_code", "year", indicator])
    records = []
    for item in payload[1]:
        country = item.get("country", {})
        iso2 = country.get("iso2Code")
        value = item.get("value")
        if iso2 and value is not None:
            records.append({
                "country_code": str(iso2).upper(),
                "country_name": country.get("value", ""),
                "year": int(item["date"]),
                indicator: float(value)
            })
    return pd.DataFrame(records)

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_all_wdi(start_year, end_year):
    merged = None
    failures = []
    for code, label in INDICATORS.items():
        try:
            part = fetch_wdi(code, start_year, end_year)
            part = part.rename(columns={code: label})
            keys = ["country_code", "country_name", "year"]
            if merged is None:
                merged = part
            else:
                merged = merged.merge(part, on=keys, how="outer")
        except Exception as exc:
            failures.append(f"{label}：{exc}")
    if merged is None:
        raise RuntimeError("世界银行WDI数据获取失败。")
    return merged, failures

def read_wto(file):
    raw = pd.read_csv(file)
    raw.columns = [str(c).strip().upper() for c in raw.columns]
    required = {"FLOW", "REPORTER_CODE", "REPORTER_NAME", "PARTNER",
                "YEAR", "INDICATOR", "VALUE"}
    if not required.issubset(raw.columns):
        raise ValueError(
            "WTO文件列名不完整。需要包含：FLOW、REPORTER_CODE、REPORTER_NAME、"
            "PARTNER、YEAR、INDICATOR、VALUE。请上传WTO原始批量CSV。"
        )
    raw = raw[
        raw["FLOW"].astype(str).str.upper().eq("X")
        & raw["PARTNER"].astype(str).str.lower().eq("world")
        & raw["INDICATOR"].astype(str).str.upper().eq("DDS")
    ].copy()
    raw["country_code"] = raw["REPORTER_CODE"].astype(str).str.upper()
    raw["country_name"] = raw["REPORTER_NAME"].astype(str)
    raw["year"] = pd.to_numeric(raw["YEAR"], errors="coerce")
    raw["digital_service_export_USD"] = (
        pd.to_numeric(raw["VALUE"], errors="coerce") * 1_000_000
    )
    raw = raw.dropna(subset=["year", "digital_service_export_USD"])
    raw["year"] = raw["year"].astype(int)
    return raw[[
        "country_code", "country_name", "year", "digital_service_export_USD"
    ]].drop_duplicates(["country_code", "year"])

st.subheader("1. 数据来源与参数")
st.markdown(
    "- 商品出口额、商品进口额：世界银行WDI指标，来源标注为WTO商品贸易统计。\n"
    "- 数字服务出口额：WTO Digitally Delivered Services Trade Dataset，"
    "仅保留出口（X）、全球伙伴（World）、数字交付服务总额（DDS），"
    "原始单位百万美元，程序转换为美元。\n"
    "- 宏观解释变量：世界银行WDI，包括GDP、人口、互联网使用率、固定宽带和官方汇率。"
)
st.caption(
    "官方数据入口："
    "[WTO数字服务数据库](https://data.wto.org/dataset/dideliveredservices)｜"
    "[世界银行指标API说明](https://datahelpdesk.worldbank.org/knowledgebase/articles/889392)"
)

left, right = st.columns(2)
with left:
    start_year = st.number_input("起始年份", min_value=2005, max_value=2025, value=2005)
with right:
    end_year = st.number_input("结束年份", min_value=2005, max_value=2025, value=2024)

wto_file = st.file_uploader(
    "上传WTO数字交付服务贸易原始批量CSV（DDS bulk download）",
    type=["csv"]
)
st.info(
    "请上传WTO下载的原始批量CSV，不要上传仅包含中国数据的整理文件。"
    "原始文件应包含多个经济体、年份、出口流向和DDS总项。"
)

if start_year > end_year:
    st.error("起始年份不能晚于结束年份。")
    st.stop()

if st.button("获取全球真实数据并构建面板", type="primary", disabled=wto_file is None):
    try:
        with st.spinner("正在读取WTO数字服务数据……"):
            digital = read_wto(wto_file)
            digital = digital[digital["year"].between(int(start_year), int(end_year))]
        if digital.empty:
            st.error("WTO文件中没有所选年份的全球DDS出口数据。")
            st.stop()

        progress = st.progress(0, text="正在获取世界银行WDI指标")
        wdi, failures = fetch_all_wdi(int(start_year), int(end_year))
        progress.progress(0.75, text="正在合并WTO与世界银行数据")
        data = wdi.merge(
            digital,
            on=["country_code", "country_name", "year"],
            how="inner"
        )
        data = data.sort_values(["country_code", "year"]).reset_index(drop=True)
        progress.progress(1.0, text="数据合并完成")
        progress.empty()

        if failures:
            st.warning("部分WDI指标获取失败：" + "；".join(failures))
        if data.empty:
            st.error(
                "没有匹配到共同的经济体和年份。请检查WTO原始CSV中的REPORTER_CODE"
                "是否为ISO两位国家代码，以及WDI接口是否可访问。"
            )
            st.stop()

        st.session_state["global_panel"] = data
        st.success(
            f"全球面板构建完成：{len(data):,}条经济体—年度记录，"
            f"{data['country_code'].nunique()}个经济体，"
            f"{data['year'].min()}—{data['year'].max()}年。"
        )
    except Exception as exc:
        st.error(f"数据处理失败：{exc}")

if "global_panel" in st.session_state:
    data = st.session_state["global_panel"].copy()
    st.subheader("2. 全球面板数据预览")
    a, b, c = st.columns(3)
    a.metric("经济体数量", f"{data['country_code'].nunique():,}")
    b.metric("经济体—年度记录", f"{len(data):,}")
    c.metric("年份跨度", f"{data['year'].min()}—{data['year'].max()}")
    st.dataframe(data.head(100), use_container_width=True)
    st.download_button(
        "下载全球合并面板CSV",
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name="全球数字贸易面板数据.csv",
        mime="text/csv"
    )

    st.subheader("3. 数据覆盖情况")
    coverage = data.groupby("year").agg(
        经济体数量=("country_code", "nunique"),
        记录数=("country_code", "size")
    ).reset_index()
    coverage_fig = px.line(
        coverage, x="year", y="经济体数量", markers=True,
        title="各年份可用经济体数量",
        labels={"year": "年份", "经济体数量": "经济体数量"}
    )
    coverage_fig.update_layout(template="plotly_white")
    st.plotly_chart(coverage_fig, use_container_width=True)

    st.subheader("4. 随机森林建模与评估")
    target_map = {
        "商品出口额_USD": "商品出口额",
        "商品进口额_USD": "商品进口额",
        "digital_service_export_USD": "数字服务出口额"
    }
    target = st.selectbox(
        "选择预测目标", list(target_map.keys()),
        format_func=lambda x: target_map[x]
    )
    test_share = st.slider("测试集年份比例", 0.1, 0.4, 0.2, 0.05)
    trees = st.slider("随机森林树的数量", 100, 600, 300, 50)
    depth = st.slider("树的最大深度", 3, 20, 8)
    min_leaf = st.slider("叶节点最小样本数", 1, 10, 3)

    if st.button("训练随机森林并与基准模型比较"):
        model_data = data.copy().sort_values(["country_code", "year"])
        model_data["country_id"] = pd.factorize(model_data["country_code"])[0]
        lag_col = f"{target}_lag1"
        model_data[lag_col] = model_data.groupby("country_code")[target].shift(1)

        features = [
            "year", "country_id", "GDP_USD", "人口",
            "互联网使用率_pct", "固定宽带订阅_每百人",
            "官方汇率_本币兑美元", lag_col
        ]
        model_data[features] = model_data[features].apply(pd.to_numeric, errors="coerce")
        model_data = model_data.replace([np.inf, -np.inf], np.nan)
        model_data = model_data.dropna(subset=[target] + features)

        years = np.sort(model_data["year"].unique())
        if len(years) < 8:
            st.error("可用于建模的年份不足8年，无法进行合理的时间留出测试。")
            st.stop()
        n_test_years = max(2, int(np.ceil(len(years) * test_share)))
        test_years = years[-n_test_years:]
        train = model_data[~model_data["year"].isin(test_years)]
        test = model_data[model_data["year"].isin(test_years)]

        if len(train) < 50 or len(test) < 10:
            st.error(
                f"训练记录{len(train)}条、测试记录{len(test)}条，数量不足。"
                "请扩大年份范围或检查数据覆盖。"
            )
            st.stop()

        X_train, y_train = train[features], train[target].astype(float)
        X_test, y_test = test[features], test[target].astype(float)

        # 贸易金额通常右偏且跨越多个数量级，log1p有助于降低极端值影响。
        y_train_log = np.log1p(y_train.clip(lower=0))
        rf = RandomForestRegressor(
            n_estimators=trees,
            max_depth=depth,
            min_samples_leaf=min_leaf,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train_log)
        rf_pred = np.expm1(rf.predict(X_test)).clip(min=0)

        baseline = DummyRegressor(strategy="mean")
        baseline.fit(X_train, y_train)
        baseline_pred = baseline.predict(X_test).clip(min=0)

        def metrics_row(name, actual, pred):
            return {
                "模型": name,
                "MAE_USD": mean_absolute_error(actual, pred),
                "RMSE_USD": np.sqrt(mean_squared_error(actual, pred)),
                "R2": r2_score(actual, pred)
            }

        metric_df = pd.DataFrame([
            metrics_row("随机森林", y_test, rf_pred),
            metrics_row("训练集均值基准", y_test, baseline_pred)
        ])
        st.write(
            f"训练集：{len(train):,}条；测试集：{len(test):,}条；"
            f"测试年份：{test_years.min()}—{test_years.max()}。"
        )
        st.dataframe(metric_df, use_container_width=True)
        st.caption(
            "MAE和RMSE越低越好，R²越接近1越好。若随机森林不优于基准模型，"
            "应如实报告，不应仅通过反复调参追求正R²。"
        )

        result = test[["country_code", "country_name", "year", target]].copy()
        result = result.rename(columns={target: "实际值_USD"})
        result["随机森林预测值_USD"] = rf_pred
        result["均值基准预测值_USD"] = baseline_pred
        st.dataframe(result.head(200), use_container_width=True)
        st.download_button(
            "下载测试集预测结果",
            data=result.to_csv(index=False).encode("utf-8-sig"),
            file_name="全球数字贸易随机森林预测结果.csv",
            mime="text/csv"
        )

        # 以测试集整体结果呈现，避免不同国家的量级差异被误读为单一国家趋势。
        plot_df = result.groupby("year").agg(
            实际值=("实际值_USD", "sum"),
            随机森林预测值=("随机森林预测值_USD", "sum"),
            均值基准预测值=("均值基准预测值_USD", "sum")
        ).reset_index()
        long_df = plot_df.melt(
            id_vars="year", var_name="序列", value_name="金额_USD"
        )
        fig = px.line(
            long_df, x="year", y="金额_USD", color="序列", markers=True,
            title=f"测试年份全球{target_map[target]}：实际值与预测值",
            labels={"year": "年份", "金额_USD": "金额（美元）", "序列": "数据类型"}
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        importance = pd.DataFrame({
            "特征": features,
            "重要性": rf.feature_importances_
        }).sort_values("重要性", ascending=True)
        imp_fig = px.bar(
            importance, x="重要性", y="特征", orientation="h",
            title="随机森林特征重要性",
            labels={"重要性": "特征重要性", "特征": "输入变量"}
        )
        imp_fig.update_layout(template="plotly_white")
        st.plotly_chart(imp_fig, use_container_width=True)
        st.caption(
            "特征重要性仅反映当前模型中的相对使用程度，不代表变量对贸易额的因果影响。"
        )

st.divider()
st.caption(
    "数据来源：WTO Digitally Delivered Services Trade Dataset；"
    "World Bank World Development Indicators（商品贸易指标来源标注为WTO）。"
)
