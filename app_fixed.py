import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import date

from modules.data_functions import build_panel
from modules.forecasting import forecast_five_years, TARGET_LABELS
from modules import export_model, import_model, digital_model
from modules.visualization import (
    coverage_chart,
    target_trend_chart,
    prediction_chart,
    feature_importance_chart,
    actual_predicted_chart,
    residual_chart,
    metrics_comparison_chart,
)

APP_VERSION = "1.1.0"
APP_DATE = date.today().isoformat()
APP_AUTHOR = "24001078 姜炫辰"

st.set_page_config(
    page_title="全球数字贸易智能预测平台",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2.8rem;}
    [data-testid="stSidebar"] > div:first-child {padding-bottom: 7rem;}
    .sidebar-footer {
        position: fixed; bottom: 1rem; left: 1.2rem; width: 16rem;
        padding: .7rem .8rem; border-top: 1px solid rgba(128,128,128,.35);
        background: var(--background-color); color: var(--text-color);
        font-size: .72rem; line-height: 1.6; z-index: 999;
    }
    .hero {
        padding: 1.35rem 1.5rem; border-radius: 1rem;
        background: linear-gradient(115deg, #10243d 0%, #1d4e78 65%, #287e91 100%);
        color: white; margin-bottom: 1rem;
    }
    .hero small {color: #d5e6f3;}
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,.22);
        padding: .8rem 1rem; border-radius: .8rem;
        background: rgba(128,128,128,.035);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("## 🌐 全球数字贸易")
st.sidebar.caption("智能预测与可视化分析平台")
page = st.sidebar.radio(
    "功能导航",
    [
        "数据管理与概览",
        "商品出口额预测",
        "商品进口额预测",
        "数字服务出口额预测",
        "模型对比",
        "未来五年预测",
    ],
    label_visibility="collapsed",
)
st.sidebar.markdown(
    f"""
    <div class="sidebar-footer">
      <b>全球数字贸易智能预测平台</b><br>
      版本：v{APP_VERSION}<br>
      日期：{APP_DATE}<br>
      作者：{APP_AUTHOR}
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div style="font-size:1.65rem;font-weight:700;">全球数字贸易智能预测平台</div>
      <small>GLOBAL DIGITAL TRADE · MACHINE LEARNING · DATA VISUALIZATION</small>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "全球多经济体年度面板数据｜随机森林回归｜WTO与世界银行官方统计数据"
)
st.warning(
    "研究说明：不同指标的统计口径和覆盖年份可能不同。程序按经济体代码和年份合并数据，"
    "历史模型评价采用较晚年份作为测试集；未来预测依赖宏观变量情景外推。"
    "所有结果均用于探索性分析，不代表因果关系或确定的未来事实。"
)

TARGETS = {
    "商品出口额预测": {
        "column": "商品出口额_USD",
        "label": "商品出口额",
        "module": export_model,
        "key": "export",
    },
    "商品进口额预测": {
        "column": "商品进口额_USD",
        "label": "商品进口额",
        "module": import_model,
        "key": "import",
    },
    "数字服务出口额预测": {
        "column": "digital_service_export_USD",
        "label": "数字服务出口额",
        "module": digital_model,
        "key": "digital",
    },
}


def show_data_page():
    st.header("一、数据管理与概览")
    st.markdown(
        """
        **数据来源**
        - 商品出口额、商品进口额：世界银行 WDI 商品贸易指标。
        - 数字服务出口额：WTO Digitally Delivered Services Trade Dataset，
          筛选出口（X）、全球伙伴（World）、数字交付服务总额（DDS）。
        - 宏观解释变量：世界银行 WDI，包括GDP、人口、互联网使用率、固定宽带和官方汇率。
        """
    )
    st.caption(
        "官方入口：[WTO数字服务数据库](https://data.wto.org/dataset/dideliveredservices)｜"
        "[世界银行WDI API说明](https://datahelpdesk.worldbank.org/knowledgebase/articles/889392)"
    )

    with st.container(border=True):
        st.subheader("数据获取参数")
        c1, c2 = st.columns(2)
        with c1:
            start_year = st.number_input(
                "起始年份", min_value=2005, max_value=2025, value=2005, step=1
            )
        with c2:
            end_year = st.number_input(
                "结束年份", min_value=2005, max_value=2025, value=2024, step=1
            )
        wto_file = st.file_uploader(
            "上传WTO数字交付服务贸易原始批量CSV（DDS bulk download）",
            type=["csv"],
            help="请上传WTO下载的原始批量CSV，程序会自动筛选出口、World伙伴和DDS总项。",
        )
        if start_year > end_year:
            st.error("起始年份不能晚于结束年份。")
        if st.button(
            "获取全球真实数据并构建面板",
            type="primary",
            disabled=(wto_file is None or start_year > end_year),
            use_container_width=True,
        ):
            try:
                with st.spinner("正在读取WTO数据并获取世界银行WDI数据，请稍候……"):
                    data, failures, stats = build_panel(
                        wto_file, int(start_year), int(end_year)
                    )
                st.session_state["global_panel"] = data
                st.session_state["global_panel_stats"] = stats
                st.session_state["global_panel_failures"] = failures
                st.success(
                    f"数据构建完成：{len(data):,}条经济体—年度记录，"
                    f"{data['country_code'].nunique()}个经济体，"
                    f"{data['year'].min()}—{data['year'].max()}年。"
                )
            except Exception as exc:
                st.error(f"数据处理失败：{type(exc).__name__}: {exc}")
                st.info("若错误来自世界银行API，可稍后重新获取；也可将完整错误信息提供给开发者。")

    if "global_panel" not in st.session_state:
        st.info("请先上传WTO DDS原始CSV并构建全球面板数据。")
        return

    data = st.session_state["global_panel"].copy()
    stats = st.session_state.get("global_panel_stats", {})
    failures = st.session_state.get("global_panel_failures", [])

    st.subheader("数据匹配情况")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("匹配经济体", f"{data['country_code'].nunique():,}")
    c2.metric("经济体—年度记录", f"{len(data):,}")
    c3.metric("起始年份", str(data["year"].min()))
    c4.metric("结束年份", str(data["year"].max()))

    with st.expander("查看WTO与WDI匹配详情"):
        st.json({
            "WTO原始CSV记录数": stats.get("raw_rows"),
            "WTO筛选后DDS出口记录数": stats.get("wto_filtered_rows"),
            "WTO经济体数": stats.get("wto_economies"),
            "WDI经济体数": stats.get("wdi_economies"),
            "成功匹配经济体数": stats.get("matched_economies"),
            "成功匹配经济体—年度记录数": stats.get("matched_rows"),
            "未匹配WTO经济体数": stats.get("unmatched_wto_economies"),
            "重复记录合并数": stats.get("duplicate_rows_aggregated"),
        })
    if failures:
        st.warning("部分WDI指标未成功获取：" + "；".join(failures))

    st.subheader("数据覆盖情况")
    st.plotly_chart(coverage_chart(data), use_container_width=True)
    trend_cols = st.columns(2)
    with trend_cols[0]:
        fig = target_trend_chart(data, "商品出口额_USD", "商品出口额")
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
    with trend_cols[1]:
        fig = target_trend_chart(data, "商品进口额_USD", "商品进口额")
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
    digital_fig = target_trend_chart(
        data, "digital_service_export_USD", "数字服务出口额"
    )
    if digital_fig is not None:
        st.plotly_chart(digital_fig, use_container_width=True)

    st.subheader("全球面板数据预览")
    st.dataframe(data.head(100), use_container_width=True)
    st.download_button(
        "下载全球合并面板CSV",
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name="全球数字贸易面板数据.csv",
        mime="text/csv",
    )


def show_model_page(page_name):
    config = TARGETS[page_name]
    target = config["column"]
    label = config["label"]
    module = config["module"]
    key = config["key"]

    st.header(page_name)
    if "global_panel" not in st.session_state:
        st.info("请先进入「数据管理与概览」页面，上传WTO数据并构建全球面板。")
        return

    data = st.session_state["global_panel"].copy()
    if target not in data.columns or data[target].notna().sum() == 0:
        st.error(f"当前数据中没有可用于训练的{label}数据。")
        return

    st.markdown(
        f"本页面调用独立功能模块 `modules/{key}_model.py`，"
        "使用统一建模核心完成训练，图表由 `modules/visualization.py` 输出。"
    )

    with st.form(f"{key}_model_parameters"):
        st.subheader("模型参数设置")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            test_share = st.slider(
                "测试集年份比例", 0.10, 0.40, 0.20, 0.05,
                key=f"{key}_test_share",
            )
        with p2:
            trees = st.slider(
                "随机森林树的数量", 100, 600, 300, 50,
                key=f"{key}_trees",
            )
        with p3:
            depth = st.slider(
                "树的最大深度", 3, 20, 8, 1,
                key=f"{key}_depth",
            )
        with p4:
            min_leaf = st.slider(
                "叶节点最小样本数", 1, 10, 3, 1,
                key=f"{key}_leaf",
            )
        submitted = st.form_submit_button(
            "训练 / 修改参数后重新计算",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            with st.spinner(f"正在训练{label}随机森林模型……"):
                output = module.run(
                    data,
                    test_share=test_share,
                    n_estimators=trees,
                    max_depth=depth,
                    min_samples_leaf=min_leaf,
                )
            st.session_state[f"model_result_{key}"] = output
            st.session_state[f"model_params_{key}"] = output["parameters"]
            st.success("模型计算完成，以下为最新结果。")
        except Exception as exc:
            st.error(f"模型训练失败：{type(exc).__name__}: {exc}")

    result_bundle = st.session_state.get(f"model_result_{key}")
    if result_bundle is None:
        st.info("当前尚无训练结果。保留默认参数，点击上方按钮即可开始训练。")
        return

    params = st.session_state.get(f"model_params_{key}", result_bundle["parameters"])
    result = result_bundle["result"].copy()
    metrics = result_bundle["metrics"].copy()

    # 兼容旧版模型模块：直接用测试集实际值和预测值重新计算WAPE，
    # 不依赖模块返回的 metrics 是否包含 WAPE_pct 字段。
    def _wape_percent(actual_values, predicted_values):
        actual = pd.to_numeric(pd.Series(actual_values), errors="coerce")
        predicted = pd.to_numeric(pd.Series(predicted_values), errors="coerce")
        valid = actual.notna() & predicted.notna()
        denominator = actual.loc[valid].abs().sum()
        if not valid.any() or denominator <= 0:
            return float("nan")
        return float(
            (actual.loc[valid] - predicted.loc[valid]).abs().sum()
            / denominator * 100.0
        )

    if "WAPE_pct" not in metrics.columns:
        metrics["WAPE_pct"] = float("nan")

    rf_mask = metrics["模型"].eq("随机森林")
    baseline_mask = metrics["模型"].eq("训练集均值基准")

    if {"实际值_USD", "随机森林预测值_USD"}.issubset(result.columns):
        metrics.loc[rf_mask, "WAPE_pct"] = _wape_percent(
            result["实际值_USD"], result["随机森林预测值_USD"]
        )
    if {"实际值_USD", "均值基准预测值_USD"}.issubset(result.columns):
        metrics.loc[baseline_mask, "WAPE_pct"] = _wape_percent(
            result["实际值_USD"], result["均值基准预测值_USD"]
        )

    rf_rows = metrics.loc[rf_mask]
    if rf_rows.empty:
        st.error("模型评价结果中缺少“随机森林”记录，请重新训练模型。")
        return
    rf_metrics = rf_rows.iloc[0]
    wape_value = pd.to_numeric(
        pd.Series([rf_metrics.get("WAPE_pct")]), errors="coerce"
    ).iloc[0]

    st.subheader("模型表现")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("MAE", f"${rf_metrics['MAE_USD']:,.2f}")
    m2.metric("RMSE", f"${rf_metrics['RMSE_USD']:,.2f}")
    m3.metric("R²", f"{rf_metrics['R2']:.4f}")
    m4.metric("WAPE", f"{wape_value:.2f}%" if pd.notna(wape_value) else "N/A")
    m5.metric("测试样本数", f"{result_bundle['test_size']:,}")

    st.caption(
        f"训练集：{result_bundle['train_size']:,}条；"
        f"测试集：{result_bundle['test_size']:,}条；"
        f"测试年份：{result_bundle['test_year_start']}—{result_bundle['test_year_end']}。"
        f"当前参数：测试集比例{params['test_share']:.0%}、"
        f"树数量{params['n_estimators']}、最大深度{params['max_depth']}、"
        f"叶节点最小样本数{params['min_samples_leaf']}。"
    )

    with st.expander("查看模型评价指标"):
        st.dataframe(metrics, use_container_width=True)
        st.caption(
            "MAE和RMSE越低越好，R²越接近1越好。应如实报告模型与基准模型的比较结果。"
        )

    st.subheader("预测结果可视化")
    st.plotly_chart(prediction_chart(result, label), use_container_width=True)
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(
            actual_predicted_chart(result), use_container_width=True
        )
    with chart_right:
        st.plotly_chart(residual_chart(result), use_container_width=True)

    st.subheader("模型解释")
    st.plotly_chart(
        feature_importance_chart(result_bundle["importance"]),
        use_container_width=True,
    )
    st.caption(
        "特征重要性反映变量在当前随机森林中的相对使用程度，不代表变量对贸易额的因果影响。"
    )

    st.subheader("测试集预测明细")
    st.dataframe(result.head(200), use_container_width=True)
    st.download_button(
        "下载当前模型预测结果CSV",
        data=result.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{key}_trade_prediction_results.csv",
        mime="text/csv",
        key=f"download_{key}",
    )



def _format_money(value):
    value = float(value)
    absolute = abs(value)
    if absolute >= 1_000_000_000_000:
        return f"${value / 1_000_000_000_000:,.2f}万亿美元"
    if absolute >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}十亿美元"
    if absolute >= 1_000_000:
        return f"${value / 1_000_000:,.2f}百万美元"
    return f"${value:,.0f}"


def show_future_forecast_page():
    st.header("未来五年贸易趋势预测")
    st.markdown(
        "本页面使用全球经济体年度面板训练随机森林，并通过递归方式逐年预测。"
        "同一预测目标下，各经济体从共同基准年份出发，生成未来连续五年的预测值。"
    )
    if "global_panel" not in st.session_state:
        st.info("请先进入「数据管理与概览」页面，上传WTO数据并构建全球面板。")
        return

    data = st.session_state["global_panel"].copy()
    available_targets = {
        label: column for column, label in TARGET_LABELS.items()
        if column in data.columns and pd.to_numeric(data[column], errors="coerce").notna().any()
    }
    if not available_targets:
        st.error("当前数据中没有可用于未来预测的贸易指标。")
        return

    with st.form("future_forecast_parameters"):
        st.subheader("预测参数设置")
        c1, c2 = st.columns(2)
        with c1:
            target_label = st.selectbox(
                "预测指标", list(available_targets.keys()), key="future_target_label"
            )
            scenario = st.selectbox(
                "宏观经济情景",
                ["基准情景", "低增长情景", "高增长情景"],
                index=0,
                key="future_scenario",
            )
        with c2:
            trees = st.slider(
                "随机森林树的数量", 100, 600, 400, 50, key="future_trees"
            )
            depth = st.slider(
                "树的最大深度", 3, 20, 8, 1, key="future_depth"
            )
            min_leaf = st.slider(
                "叶节点最小样本数", 1, 10, 3, 1, key="future_leaf"
            )
        submitted = st.form_submit_button(
            "生成未来五年预测", type="primary", use_container_width=True
        )

    target_column = available_targets[target_label]
    current_year_value = date.today().year
    signature = (target_column, scenario, int(trees), int(depth), int(min_leaf), current_year_value)
    if submitted:
        try:
            with st.spinner("正在训练随机森林并递归计算未来五年，请稍候……"):
                bundle = forecast_five_years(
                    data,
                    target=target_column,
                    scenario=scenario,
                    n_estimators=trees,
                    max_depth=depth,
                    min_samples_leaf=min_leaf,
                    current_year=current_year_value,
                )
            bundle["signature"] = signature
            st.session_state["future_forecast_bundle"] = bundle
            st.success("未来五年预测已完成。")
        except Exception as exc:
            st.error(f"未来预测失败：{type(exc).__name__}: {exc}")

    bundle = st.session_state.get("future_forecast_bundle")
    if bundle is None:
        st.info("选择预测指标和情景后，点击「生成未来五年预测」。")
        return
    if bundle.get("signature") != signature:
        st.info("预测参数已改变。请重新点击「生成未来五年预测」以更新结果。")
        return

    forecast = bundle["forecast"].copy()
    global_forecast = bundle["global_forecast"].copy()
    historical_global = bundle["historical_global"].copy()
    global_bridge = bundle["global_bridge"].copy()
    base_year = bundle["base_year"]
    origin_year = bundle["forecast_origin_year"]
    first_total = float(global_forecast.iloc[0]["全球汇总预测值_USD"])
    fifth_total = float(global_forecast.iloc[-1]["全球汇总预测值_USD"])
    base_rows = historical_global[historical_global["year"].eq(base_year)]
    base_total = float(base_rows.iloc[-1]["历史实际值_USD"]) if not base_rows.empty else 0.0
    origin_total = (
        float(global_bridge.iloc[-1]["过渡年份估算值_USD"])
        if not global_bridge.empty else base_total
    )
    change = (fifth_total / origin_total - 1.0) * 100.0 if origin_total > 0 else float("nan")

    st.subheader("预测结果概览")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("预测起点年份", str(origin_year))
    k2.metric(f"{bundle['forecast_start_year']}年全球汇总预测", _format_money(first_total))
    k3.metric(f"{bundle['forecast_end_year']}年全球汇总预测", _format_money(fifth_total))
    k4.metric("五年变化幅度", f"{change:+.2f}%" if pd.notna(change) else "无法计算")
    st.caption(
        f"实际数据截至{base_year}年；预测覆盖{bundle['country_count']:,}个经济体；"
        f"模型训练记录{bundle['training_samples']:,}条；"
        f"未来预测区间：{bundle['forecast_start_year']}—{bundle['forecast_end_year']}年。"
        + (f" {base_year + 1}—{origin_year}年为内部递归过渡估算，不作为未来五年结果。" if not global_bridge.empty else "")
    )

    st.subheader("全球历史实际值与未来预测值")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=historical_global["year"],
        y=historical_global["历史实际值_USD"],
        mode="lines+markers",
        name="历史实际值",
    ))
    base_value = float(base_rows.iloc[-1]["历史实际值_USD"]) if not base_rows.empty else None
    if not global_bridge.empty and base_value is not None:
        bridge_x = [base_year] + global_bridge["year"].astype(int).tolist()
        bridge_y = [base_value] + global_bridge["过渡年份估算值_USD"].astype(float).tolist()
        fig.add_trace(go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name="数据缺口过渡估算",
            line={"dash": "dot"},
        ))
        origin_value = float(global_bridge.iloc[-1]["过渡年份估算值_USD"])
    else:
        origin_value = base_value
    future_x = [origin_year] + global_forecast["year"].astype(int).tolist()
    future_y = ([origin_value] if origin_value is not None else []) + global_forecast[
        "全球汇总预测值_USD"
    ].astype(float).tolist()
    fig.add_trace(go.Scatter(
        x=future_x,
        y=future_y,
        mode="lines+markers",
        name="未来五年预测值",
        line={"dash": "dash"},
    ))
    fig.add_vline(x=base_year, line_dash="dot", annotation_text="最后实际数据年份")
    if origin_year != base_year:
        fig.add_vline(x=origin_year, line_dash="dash", annotation_text="未来预测起点")
    fig.update_layout(
        title=f"全球{bundle['target_label']}：历史与未来五年预测（美元）",
        xaxis_title="年份",
        yaxis_title="金额（美元）",
        template="plotly_white",
        hovermode="x unified",
        legend_title="数据类型",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("全球年度预测汇总")
    st.dataframe(
        global_forecast.rename(columns={
            "year": "年份",
            "全球汇总预测值_USD": "全球汇总预测值（美元）",
            "参与汇总经济体数": "参与汇总经济体数",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "下载全球五年汇总CSV",
        data=global_forecast.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"全球{bundle['target_label']}未来五年汇总预测.csv",
        mime="text/csv",
        key="download_future_global",
    )

    st.subheader("各经济体预测明细")
    name_map = (
        forecast[["country_code", "country_name"]]
        .drop_duplicates("country_code")
        .set_index("country_code")["country_name"]
        .to_dict()
    )
    country_options = ["__ALL__"] + sorted(name_map.keys())
    selected_country = st.selectbox(
        "查看经济体",
        country_options,
        format_func=lambda code: "全部经济体" if code == "__ALL__" else f"{name_map.get(code, code)}（{code}）",
        key="future_country_filter",
    )

    if selected_country == "__ALL__":
        displayed = forecast.sort_values(["country_name", "year"])
        st.caption("当前显示全部参与预测经济体的五年预测明细。")
    else:
        displayed = forecast[forecast["country_code"].eq(selected_country)].sort_values("year")
        country_history = data[data["country_code"].astype(str).str.upper().eq(selected_country)].copy()
        country_history = country_history.dropna(subset=[target_column]).sort_values("year")
        country_future = displayed.sort_values("year")
        country_bridge = bundle["bridge_forecast"]
        country_bridge = country_bridge[country_bridge["country_code"].eq(selected_country)].sort_values("year")
        country_fig = go.Figure()
        country_fig.add_trace(go.Scatter(
            x=country_history["year"],
            y=country_history[target_column],
            mode="lines+markers",
            name="历史实际值",
        ))
        if not country_history.empty:
            last_actual_year = int(country_history["year"].max())
            last_actual_value = float(country_history.iloc[-1][target_column])
            if not country_bridge.empty:
                bridge_x = [last_actual_year] + country_bridge["year"].astype(int).tolist()
                bridge_y = [last_actual_value] + country_bridge["预测值_USD"].astype(float).tolist()
                country_fig.add_trace(go.Scatter(
                    x=bridge_x,
                    y=bridge_y,
                    mode="lines+markers",
                    name="数据缺口过渡估算",
                    line={"dash": "dot"},
                ))
                origin_value = float(country_bridge.iloc[-1]["预测值_USD"])
            else:
                origin_value = last_actual_value
            future_x = [origin_year] + country_future["year"].astype(int).tolist()
            future_y = [origin_value] + country_future["预测值_USD"].astype(float).tolist()
            country_fig.add_trace(go.Scatter(
                x=future_x,
                y=future_y,
                mode="lines+markers",
                name="未来五年预测值",
                line={"dash": "dash"},
            ))
            country_fig.add_vline(
                x=last_actual_year,
                line_dash="dot",
                annotation_text="最后实际数据年份",
            )
            if origin_year != last_actual_year:
                country_fig.add_vline(
                    x=origin_year,
                    line_dash="dash",
                    annotation_text="未来预测起点",
                )
        country_fig.update_layout(
            title=f"{name_map.get(selected_country, selected_country)}：历史与未来预测",
            xaxis_title="年份",
            yaxis_title="金额（美元）",
            template="plotly_white",
            hovermode="x unified",
        )
        st.plotly_chart(country_fig, use_container_width=True)

    st.dataframe(
        displayed[[
            "country_name", "country_code", "year", "预测值_USD", "预测目标", "预测情景"
        ]].rename(columns={
            "country_name": "经济体",
            "country_code": "经济体代码",
            "year": "预测年份",
            "预测值_USD": "预测金额（美元）",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "下载各经济体未来五年预测CSV",
        data=forecast.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"各经济体{bundle['target_label']}未来五年预测.csv",
        mime="text/csv",
        key="download_future_countries",
    )

    with st.expander("查看预测方法与情景假设"):
        st.write(bundle["scenario_note"])
        st.write(
            "低增长情景相对历史趋势下调GDP年增长率2个百分点、人口年增长率0.5个百分点，"
            "互联网使用率趋势每年下调1个百分点、固定宽带订阅趋势每百人每年下调2个单位，"
            "本币兑美元汇率年增长率上调2个百分点；高增长情景按相反方向调整。基准情景沿用历史趋势。"
        )
        st.write(
            "预测采用递归方式：每一年的预测贸易额会作为下一年的滞后输入。"
            "全球汇总只合计基准年份拥有该指标实际数据、且成功参与预测的经济体，"
            "不等于对所有国家和地区的完整世界统计总额。"
        )
        st.warning(
            "未来宏观变量是基于历史趋势的情景外推，并非官方未来统计值。"
            "如果最新贸易实际数据年份早于当前年份，程序会先在内部递归估算数据缺口年份，"
            "再从当前年份之后开始展示未来五年；缺口估算值不会混入历史实际数据。"
            "随机森林对训练样本范围外的长期趋势外推能力有限，五年预测应作为课堂研究和情景分析结果，"
            "不能视为确定的未来事实。"
        )

def show_comparison_page():
    st.header("模型对比")
    available = []
    for page_name, config in TARGETS.items():
        key = config["key"]
        bundle = st.session_state.get(f"model_result_{key}")
        if bundle is not None:
            row = bundle["metrics"].loc[
                bundle["metrics"]["模型"].eq("随机森林")
            ].iloc[0].to_dict()
            row["预测目标"] = config["label"]
            row["参数"] = str(bundle["parameters"])
            available.append(row)

    if not available:
        st.info("请先分别训练至少一个预测模型，再查看模型对比。")
        return

    comparison = pd.DataFrame(available)
    st.dataframe(comparison, use_container_width=True)
    st.plotly_chart(
        metrics_comparison_chart(
            pd.concat(
                [
                    pd.DataFrame({
                        "模型": [row["预测目标"]],
                        "MAE_USD": [row["MAE_USD"]],
                        "RMSE_USD": [row["RMSE_USD"]],
                    })
                    for row in available
                ],
                ignore_index=True,
            )
        ),
        use_container_width=True,
    )
    st.caption(
        "不同预测目标的金额规模可能差异很大，因此跨目标比较MAE/RMSE时应谨慎；"
        "R²可辅助观察相对拟合表现，但也不应脱离样本和数据口径解释。"
    )


if page == "数据管理与概览":
    show_data_page()
elif page in TARGETS:
    show_model_page(page)
elif page == "未来五年预测":
    show_future_forecast_page()
else:
    show_comparison_page()

st.divider()
st.caption(
    "数据来源：WTO Digitally Delivered Services Trade Dataset；"
    "World Bank World Development Indicators。"
)
