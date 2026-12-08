import io
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="全球数字贸易智能预测平台",
    page_icon="🌐",
    layout="wide"
)

st.title("全球数字贸易智能预测平台")
st.caption("全球多经济体年度面板数据｜随机森林回归｜官方统计数据")

st.warning(
    "研究说明：本平台使用全球经济体年度面板数据。不同指标的统计口径和覆盖年份可能不同。"
    "程序以经济体代码和年份合并数据，并显示实际匹配情况。模型采用较晚年份作为测试集，"
    "结果仅用于探索性分析，不代表因果关系或可靠的长期预测。"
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

WDI_KEYS = ["country_code", "year"]


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_wdi(indicator, start_year, end_year):
    """读取单项世界银行WDI指标；无数据时也返回固定字段结构。"""
    url = f"{WB_API}/country/all/indicator/{indicator}"
    params = {
        "format": "json",
        "date": f"{start_year}:{end_year}",
        "per_page": 20000,
    }
    response = requests.get(
        url,
        params=params,
        timeout=90,
        headers={"User-Agent": "Global-Digital-Trade-Student-Project/1.0"},
    )
    response.raise_for_status()

    payload = response.json()
    columns = ["country_code", "country_name", "year", "value"]

    if not isinstance(payload, list):
        raise RuntimeError(
            f"WDI API返回了非预期响应：{str(payload)[:400]}"
        )
    if len(payload) < 2 or payload[1] is None or not isinstance(payload[1], list):
        # World Bank may return a message object when a query is invalid or unavailable.
        if payload and isinstance(payload[0], dict) and payload[0].get("message"):
            raise RuntimeError(
                f"WDI API提示：{payload[0].get('message')}"
            )
        return pd.DataFrame(columns=columns)

    records = []
    for item in payload[1]:
        country = item.get("country") or {}
        # World Bank indicator responses normally store the ISO-2 code in country["id"].
        # Some endpoints/representations may also expose iso2Code, so keep it as fallback.
        iso2 = str(country.get("id") or country.get("iso2Code") or "").strip().upper()
        value = item.get("value")
        date_value = item.get("date")

        # 世界银行接口也会返回地区汇总项；没有ISO两位代码的记录不参与国家面板匹配。
        if not iso2 or value is None or date_value is None:
            continue

        try:
            year = int(date_value)
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue

        records.append({
            "country_code": iso2,
            "country_name": str(country.get("value") or "").strip(),
            "year": year,
            "value": numeric_value,
        })

    result = pd.DataFrame(records, columns=columns)
    if not result.empty:
        result = result.drop_duplicates(["country_code", "year"], keep="last")
    return result


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_all_wdi(start_year, end_year):
    """
    获取多项WDI指标。
    关键修复：所有返回表始终保留country_code/year；合并不依赖国家名称。
    """
    merged = None
    failures = []
    name_map = {}

    for indicator_code, label in INDICATORS.items():
        try:
            part = fetch_wdi(indicator_code, start_year, end_year)

            if part.empty:
                failures.append(f"{label}：接口未返回可用记录")
                continue

            for code, name in zip(part["country_code"], part["country_name"]):
                if name and code not in name_map:
                    name_map[code] = name

            part = part[["country_code", "year", "value"]].rename(
                columns={"value": label}
            )

            if merged is None:
                merged = part
            else:
                merged = merged.merge(
                    part,
                    on=WDI_KEYS,
                    how="outer",
                    validate="one_to_one",
                )

        except Exception as exc:
            failures.append(f"{label}：{type(exc).__name__}: {exc}")

    if merged is None or merged.empty:
        details = "；".join(failures) if failures else "没有收到有效数据"
        raise RuntimeError(f"世界银行WDI数据获取失败。{details}")

    merged["country_name"] = merged["country_code"].map(name_map).fillna("")
    ordered = ["country_code", "country_name", "year"] + [
        label for label in INDICATORS.values() if label in merged.columns
    ]
    merged = merged[ordered]
    merged["year"] = pd.to_numeric(merged["year"], errors="coerce").astype("Int64")
    return merged, failures


def read_wto(uploaded_file):
    """读取WTO原始批量CSV，提取出口、World伙伴、DDS总项。"""
    uploaded_file.seek(0)
    try:
        raw = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        raw = pd.read_csv(uploaded_file, encoding="latin1")

    raw.columns = [str(c).replace("\ufeff", "").strip().upper() for c in raw.columns]

    required = {
        "FLOW", "REPORTER_CODE", "REPORTER_NAME",
        "PARTNER", "YEAR", "INDICATOR", "VALUE"
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(
            "WTO原始CSV缺少必要字段：" + "、".join(missing)
            + "。请上传WTO下载的原始批量CSV，而不是自行整理的表格。"
        )

    # 统一文本字段，避免大小写或首尾空格造成筛选失败。
    for col in ["FLOW", "REPORTER_CODE", "REPORTER_NAME", "PARTNER", "INDICATOR"]:
        raw[col] = raw[col].astype("string").str.strip()

    flow = raw["FLOW"].str.upper()
    partner = raw["PARTNER"].str.casefold()
    indicator = raw["INDICATOR"].str.upper()

    selected = raw[
        flow.eq("X")
        & partner.eq("world")
        & indicator.eq("DDS")
    ].copy()

    if selected.empty:
        raise ValueError(
            "原始WTO文件中没有筛选到 FLOW=X、PARTNER=World、INDICATOR=DDS 的记录。"
        )

    selected["country_code"] = (
        selected["REPORTER_CODE"].astype("string").str.strip().str.upper()
    )
    selected["country_name_wto"] = (
        selected["REPORTER_NAME"].astype("string").str.strip()
    )
    selected["year"] = pd.to_numeric(selected["YEAR"], errors="coerce")
    selected["digital_service_export_USD"] = (
        pd.to_numeric(selected["VALUE"], errors="coerce") * 1_000_000
    )

    selected = selected.dropna(
        subset=["country_code", "year", "digital_service_export_USD"]
    )
    selected["year"] = selected["year"].astype(int)
    selected = selected[selected["country_code"].ne("")]

    # WTO原始DDS总项应当每个经济体、每年一条；若有重复，先按代码和年份求和并提示。
    duplicate_count = int(selected.duplicated(["country_code", "year"]).sum())
    if duplicate_count:
        selected = (
            selected.groupby(["country_code", "year"], as_index=False)
            .agg(
                country_name_wto=("country_name_wto", "first"),
                digital_service_export_USD=("digital_service_export_USD", "sum"),
            )
        )
    else:
        selected = selected.drop_duplicates(["country_code", "year"])

    return selected, {
        "raw_rows": len(raw),
        "dds_rows": len(selected),
        "reporters": int(selected["country_code"].nunique()),
        "duplicate_rows_aggregated": duplicate_count,
    }


def build_panel(wto_file, start_year, end_year):
    digital, wto_stats = read_wto(wto_file)
    digital = digital[digital["year"].between(start_year, end_year)].copy()

    if digital.empty:
        raise ValueError(
            f"WTO文件在{start_year}—{end_year}年没有数字服务出口记录。"
        )

    wdi, failures = fetch_all_wdi(start_year, end_year)
    digital["country_code"] = digital["country_code"].astype(str).str.strip().str.upper()
    wdi["country_code"] = wdi["country_code"].astype(str).str.strip().str.upper()

    # 关键修复：国家名称在不同数据库中可能有差异，只按ISO两位代码和年份合并。
    data = wdi.merge(
        digital[
            ["country_code", "year", "country_name_wto", "digital_service_export_USD"]
        ],
        on=["country_code", "year"],
        how="inner",
        validate="one_to_one",
    )

    if "country_name" not in data.columns:
        data["country_name"] = ""
    data["country_name"] = data["country_name"].replace("", np.nan)
    data["country_name"] = data["country_name"].fillna(data["country_name_wto"])
    data = data.drop(columns=["country_name_wto"], errors="ignore")

    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data = data.dropna(subset=["year"])
    data["year"] = data["year"].astype(int)
    data = data.sort_values(["country_code", "year"]).reset_index(drop=True)

    if data.empty:
        wdi_codes = set(wdi["country_code"].dropna().astype(str))
        wto_codes = set(digital["country_code"].dropna().astype(str))
        overlap = len(wdi_codes & wto_codes)
        raise ValueError(
            "WTO与世界银行数据没有形成共同的经济体—年份记录。"
            f"WDI代码数：{len(wdi_codes)}；WTO代码数：{len(wto_codes)}；"
            f"共同代码数：{overlap}。请检查WDI接口和年份覆盖。"
        )

    stats = {
        **wto_stats,
        "wto_filtered_rows": len(digital),
        "wto_economies": int(digital["country_code"].nunique()),
        "wdi_economies": int(wdi["country_code"].nunique()),
        "matched_economies": int(data["country_code"].nunique()),
        "matched_rows": len(data),
        "unmatched_wto_economies": int(
            len(set(digital["country_code"]) - set(wdi["country_code"]))
        ),
    }
    return data, failures, stats


st.subheader("1. 数据来源与参数")
st.markdown(
    "- 商品出口额、商品进口额：世界银行WDI商品贸易指标。\n"
    "- 数字服务出口额：WTO Digitally Delivered Services Trade Dataset，"
    "筛选出口（X）、全球伙伴（World）、数字交付服务总额（DDS），"
    "原始单位为百万美元，程序转换为美元。\n"
    "- 宏观解释变量：世界银行WDI，包括GDP、人口、互联网使用率、固定宽带和官方汇率。"
)
st.caption(
    "官方数据入口："
    "[WTO数字服务数据库](https://data.wto.org/dataset/dideliveredservices)｜"
    "[世界银行WDI API说明](https://datahelpdesk.worldbank.org/knowledgebase/articles/889392)"
)

left, right = st.columns(2)
with left:
    start_year = st.number_input("起始年份", min_value=2005, max_value=2025, value=2005, step=1)
with right:
    end_year = st.number_input("结束年份", min_value=2005, max_value=2025, value=2024, step=1)

wto_file = st.file_uploader(
    "上传WTO数字交付服务贸易原始批量CSV（DDS bulk download）",
    type=["csv"],
)
st.info(
    "请上传WTO下载的原始批量CSV。不要上传只包含单个国家的整理文件。"
    "程序会自动筛选全球经济体的出口流向（X）、World伙伴和DDS总项。"
)

if start_year > end_year:
    st.error("起始年份不能晚于结束年份。")
    st.stop()

if st.button(
    "获取全球真实数据并构建面板",
    type="primary",
    disabled=wto_file is None,
):
    try:
        progress = st.progress(0, text="正在读取WTO数字服务数据")
        data, failures, stats = build_panel(
            wto_file, int(start_year), int(end_year)
        )
        progress.progress(1.0, text="数据合并完成")
        progress.empty()

        st.session_state["global_panel"] = data
        st.session_state["global_panel_stats"] = stats
        st.session_state["global_panel_failures"] = failures

        st.success(
            f"全球面板构建完成：{len(data):,}条经济体—年度记录，"
            f"{data['country_code'].nunique()}个经济体，"
            f"{data['year'].min()}—{data['year'].max()}年。"
        )
    except Exception as exc:
        st.error(f"数据处理失败：{type(exc).__name__}: {exc}")
        st.info(
            "如果错误来自世界银行API，请稍后重试；如果仍失败，请把完整错误信息发给我。"
        )

if "global_panel" in st.session_state:
    data = st.session_state["global_panel"].copy()
    stats = st.session_state.get("global_panel_stats", {})
    failures = st.session_state.get("global_panel_failures", [])

    st.subheader("2. 数据匹配检查")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("匹配经济体", f"{data['country_code'].nunique():,}")
    c2.metric("经济体—年度记录", f"{len(data):,}")
    c3.metric("起始年份", str(data["year"].min()))
    c4.metric("结束年份", str(data["year"].max()))

    with st.expander("查看WTO与WDI匹配详情", expanded=True):
        st.write({
            "WTO原始CSV记录数": stats.get("raw_rows"),
            "WTO筛选后DDS出口记录数": stats.get("wto_filtered_rows"),
            "WTO经济体数": stats.get("wto_economies"),
            "WDI经济体数": stats.get("wdi_economies"),
            "成功匹配经济体数": stats.get("matched_economies"),
            "成功匹配经济体—年度记录数": stats.get("matched_rows"),
            "未匹配WTO经济体数": stats.get("unmatched_wto_economies"),
        })

    if failures:
        st.warning("部分WDI指标未成功获取：" + "；".join(failures))

    st.subheader("3. 全球面板数据预览")
    st.dataframe(data.head(100), use_container_width=True)
    st.download_button(
        "下载全球合并面板CSV",
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name="全球数字贸易面板数据.csv",
        mime="text/csv",
    )

    st.subheader("4. 数据覆盖情况")
    coverage = (
        data.groupby("year")
        .agg(
            经济体数量=("country_code", "nunique"),
            记录数=("country_code", "size"),
        )
        .reset_index()
    )
    coverage_fig = px.line(
        coverage,
        x="year",
        y="经济体数量",
        markers=True,
        title="各年份成功匹配的经济体数量",
        labels={"year": "年份", "经济体数量": "经济体数量"},
    )
    coverage_fig.update_layout(template="plotly_white")
    st.plotly_chart(coverage_fig, use_container_width=True)

    st.subheader("5. 随机森林建模与评估")
    target_map = {
        "商品出口额_USD": "商品出口额",
        "商品进口额_USD": "商品进口额",
        "digital_service_export_USD": "数字服务出口额",
    }
    available_targets = [k for k in target_map if k in data.columns]
    if not available_targets:
        st.error("当前合并数据中没有可用的三个预测目标，请检查世界银行商品贸易指标是否获取成功。")
        st.stop()
    target = st.selectbox(
        "选择预测目标",
        available_targets,
        format_func=lambda x: target_map[x],
    )

    test_share = st.slider("测试集年份比例", 0.1, 0.4, 0.2, 0.05)
    trees = st.slider("随机森林树的数量", 100, 600, 300, 50)
    depth = st.slider("树的最大深度", 3, 20, 8)
    min_leaf = st.slider("叶节点最小样本数", 1, 10, 3)

    if st.button("训练随机森林并与基准模型比较"):
        model_data = data.copy()
        model_data = model_data.sort_values(["country_code", "year"])

        lag_col = f"{target}_lag1"
        model_data[lag_col] = model_data.groupby("country_code")[target].shift(1)

        numeric_candidates = [
            "year",
            "GDP_USD",
            "人口",
            "互联网使用率_pct",
            "固定宽带订阅_每百人",
            "官方汇率_本币兑美元",
            lag_col,
        ]
        numeric_features = [
            col for col in numeric_candidates
            if col in model_data.columns and model_data[col].notna().any()
        ]

        model_data[target] = pd.to_numeric(model_data[target], errors="coerce")
        model_data = model_data.replace([np.inf, -np.inf], np.nan)
        model_data = model_data.dropna(subset=[target])
        model_data = model_data[model_data[target] >= 0]

        years = np.sort(model_data["year"].dropna().unique())
        if len(years) < 8:
            st.error("可用于建模的年份不足8年，无法进行合理的时间留出测试。")
            st.stop()

        n_test_years = max(2, int(np.ceil(len(years) * test_share)))
        n_test_years = min(n_test_years, len(years) - 2)
        test_years = years[-n_test_years:]
        train = model_data[~model_data["year"].isin(test_years)]
        test = model_data[model_data["year"].isin(test_years)]

        if len(train) < 50 or len(test) < 10:
            st.error(
                f"训练记录{len(train):,}条、测试记录{len(test):,}条，数量不足。"
                "请扩大年份范围或检查WTO与WDI匹配情况。"
            )
            st.stop()

        if not numeric_features:
            st.error("没有可用于训练的数值型解释变量，请检查WDI指标获取情况。")
            st.stop()

        categorical_features = ["country_code"]
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    SimpleImputer(strategy="median"),
                    numeric_features,
                ),
                (
                    "country",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical_features,
                ),
            ],
            remainder="drop",
        )

        rf_pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=trees,
                        max_depth=depth,
                        min_samples_leaf=min_leaf,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        X_train = train[numeric_features + categorical_features]
        X_test = test[numeric_features + categorical_features]
        y_train = train[target].astype(float)
        y_test = test[target].astype(float)

        # 贸易金额通常右偏且跨越多个数量级，使用log1p训练。
        y_train_log = np.log1p(y_train.clip(lower=0))
        rf_pipeline.fit(X_train, y_train_log)
        rf_pred = np.maximum(0, np.expm1(rf_pipeline.predict(X_test)))

        baseline = DummyRegressor(strategy="mean")
        baseline.fit(np.zeros((len(y_train), 1)), y_train)
        baseline_pred = np.maximum(
            0, baseline.predict(np.zeros((len(y_test), 1)))
        )

        def metrics_row(name, actual, pred):
            return {
                "模型": name,
                "MAE_USD": mean_absolute_error(actual, pred),
                "RMSE_USD": np.sqrt(mean_squared_error(actual, pred)),
                "R2": r2_score(actual, pred),
            }

        metric_df = pd.DataFrame([
            metrics_row("随机森林", y_test, rf_pred),
            metrics_row("训练集均值基准", y_test, baseline_pred),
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

        result = test[
            ["country_code", "country_name", "year", target]
        ].copy()
        result = result.rename(columns={target: "实际值_USD"})
        result["随机森林预测值_USD"] = rf_pred
        result["均值基准预测值_USD"] = baseline_pred
        st.dataframe(result.head(200), use_container_width=True)
        st.download_button(
            "下载测试集预测结果",
            data=result.to_csv(index=False).encode("utf-8-sig"),
            file_name="全球数字贸易随机森林预测结果.csv",
            mime="text/csv",
        )

        plot_df = (
            result.groupby("year")
            .agg(
                实际值=("实际值_USD", "sum"),
                随机森林预测值=("随机森林预测值_USD", "sum"),
                均值基准预测值=("均值基准预测值_USD", "sum"),
            )
            .reset_index()
        )
        long_df = plot_df.melt(
            id_vars="year",
            var_name="序列",
            value_name="金额_USD",
        )
        fig = px.line(
            long_df,
            x="year",
            y="金额_USD",
            color="序列",
            markers=True,
            title=f"测试年份全球{target_map[target]}：实际值与预测值",
            labels={
                "year": "年份",
                "金额_USD": "金额（美元）",
                "序列": "数据类型",
            },
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        fitted_preprocessor = rf_pipeline.named_steps["preprocess"]
        feature_names = fitted_preprocessor.get_feature_names_out()
        importances = rf_pipeline.named_steps["model"].feature_importances_
        importance = pd.DataFrame({
            "特征": feature_names,
            "重要性": importances,
        }).sort_values("重要性", ascending=False).head(20)

        # 清理ColumnTransformer自动添加的技术前缀，便于课堂阅读。
        importance["特征"] = (
            importance["特征"]
            .str.replace("numeric__", "", regex=False)
            .str.replace("country__country_code_", "国家：", regex=False)
        )
        imp_fig = px.bar(
            importance.sort_values("重要性", ascending=True),
            x="重要性",
            y="特征",
            orientation="h",
            title="随机森林特征重要性（前20项）",
            labels={"重要性": "特征重要性", "特征": "输入变量"},
        )
        imp_fig.update_layout(template="plotly_white")
        st.plotly_chart(imp_fig, use_container_width=True)
        st.caption(
            "特征重要性仅反映当前模型中的相对使用程度，不代表变量对贸易额的因果影响。"
        )

st.divider()
st.caption(
    "数据来源：WTO Digitally Delivered Services Trade Dataset；"
    "World Bank World Development Indicators。"
)
