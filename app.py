import streamlit as st
import pandas as pd
from datetime import date

from modules.data_functions import build_panel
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

APP_VERSION = "1.0.0"
APP_DATE = "2026-12-09"
APP_AUTHOR = "24001078姜炫辰"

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
    "并采用较晚年份作为测试集。结果用于探索性分析，不代表因果关系或可靠的长期预测。"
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
    result = result_bundle["result"]
    metrics = result_bundle["metrics"]
    rf_metrics = metrics.loc[metrics["模型"].eq("随机森林")].iloc[0]

    st.subheader("模型表现")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", f"${rf_metrics['MAE_USD']:,.2f}")
    m2.metric("RMSE", f"${rf_metrics['RMSE_USD']:,.2f}")
    m3.metric("R²", f"{rf_metrics['R2']:.4f}")
    m4.metric("测试样本数", f"{result_bundle['test_size']:,}")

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
else:
    show_comparison_page()

st.divider()
st.caption(
    "数据来源：WTO Digitally Delivered Services Trade Dataset；"
    "World Bank World Development Indicators。"
)
