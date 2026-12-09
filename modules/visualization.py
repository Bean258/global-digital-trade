"""统一管理平台图表输出。"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PLOT_TEMPLATE = "plotly_white"


def coverage_chart(data):
    coverage = (
        data.groupby("year")
        .agg(
            经济体数量=("country_code", "nunique"),
            记录数=("country_code", "size"),
        )
        .reset_index()
    )
    fig = px.line(
        coverage,
        x="year",
        y="经济体数量",
        markers=True,
        title="各年份成功匹配的经济体数量",
        labels={"year": "年份", "经济体数量": "经济体数量"},
    )
    fig.update_layout(template=PLOT_TEMPLATE, hovermode="x unified")
    return fig


def target_trend_chart(data, target, title):
    if target not in data.columns:
        return None
    trend = (
        data.groupby("year", as_index=False)[target]
        .sum()
        .rename(columns={target: "贸易金额_USD"})
    )
    fig = px.area(
        trend,
        x="year",
        y="贸易金额_USD",
        markers=True,
        title=f"全球{title}年度变化",
        labels={"year": "年份", "贸易金额_USD": "金额（美元）"},
    )
    fig.update_layout(template=PLOT_TEMPLATE, hovermode="x unified")
    return fig


def prediction_chart(result, title):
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
        id_vars="year", var_name="序列", value_name="金额_USD"
    )
    fig = px.line(
        long_df,
        x="year",
        y="金额_USD",
        color="序列",
        markers=True,
        title=f"测试集全球{title}：实际值与预测值",
        labels={"year": "年份", "金额_USD": "金额（美元）", "序列": "数据类型"},
    )
    fig.update_layout(template=PLOT_TEMPLATE, hovermode="x unified")
    return fig


def feature_importance_chart(importance):
    plot_data = importance.sort_values("重要性", ascending=True)
    fig = px.bar(
        plot_data,
        x="重要性",
        y="特征",
        orientation="h",
        title="随机森林特征重要性（前20项）",
        labels={"重要性": "特征重要性", "特征": "输入变量"},
        text_auto=".3f",
    )
    fig.update_layout(template=PLOT_TEMPLATE, yaxis_title="", xaxis_title="特征重要性")
    return fig


def actual_predicted_chart(result):
    fig = px.scatter(
        result,
        x="实际值_USD",
        y="随机森林预测值_USD",
        color="year",
        hover_data=["country_code", "country_name"],
        title="测试集：实际值与随机森林预测值",
        labels={
            "实际值_USD": "实际值（美元）",
            "随机森林预测值_USD": "预测值（美元）",
            "year": "年份",
        },
        opacity=0.65,
    )
    max_value = max(
        float(result["实际值_USD"].max()),
        float(result["随机森林预测值_USD"].max()),
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_value],
            y=[0, max_value],
            mode="lines",
            name="理想预测线",
            line={"dash": "dash"},
        )
    )
    fig.update_layout(template=PLOT_TEMPLATE)
    return fig


def residual_chart(result):
    residual = result.copy()
    residual["预测误差_USD"] = (
        residual["实际值_USD"] - residual["随机森林预测值_USD"]
    )
    fig = px.histogram(
        residual,
        x="预测误差_USD",
        nbins=35,
        marginal="box",
        title="测试集预测误差分布",
        labels={"预测误差_USD": "实际值 - 预测值（美元）"},
    )
    fig.update_layout(template=PLOT_TEMPLATE)
    return fig


def metrics_comparison_chart(metrics):
    long_metrics = metrics.melt(
        id_vars="模型",
        value_vars=["MAE_USD", "RMSE_USD"],
        var_name="评价指标",
        value_name="误差（美元）",
    )
    fig = px.bar(
        long_metrics,
        x="评价指标",
        y="误差（美元）",
        color="模型",
        barmode="group",
        title="模型误差指标比较（越低越好）",
        text_auto=".3s",
    )
    fig.update_layout(template=PLOT_TEMPLATE)
    return fig
