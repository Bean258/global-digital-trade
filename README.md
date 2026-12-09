# 全球数字贸易智能预测平台

## 1. 项目结构

```text
global_digital_trade_streamlit/
├── app.py
├── requirements.txt
├── README.md
└── modules/
    ├── __init__.py
    ├── data_functions.py
    ├── model_core.py
    ├── export_model.py
    ├── import_model.py
    ├── digital_model.py
    └── visualization.py
```

## 2. 模块职责

- `app.py`：Streamlit主界面、导航、参数控件、结果展示。
- `data_functions.py`：WTO原始CSV读取、WDI数据获取、全球面板构建。
- `export_model.py`：商品出口额预测入口。
- `import_model.py`：商品进口额预测入口。
- `digital_model.py`：数字服务出口额预测入口。
- `model_core.py`：三个预测模块共用的随机森林训练、测试和评价函数。
- `visualization.py`：覆盖情况、预测曲线、实际值对预测值、残差分布、特征重要性等图表。

## 3. 默认模型参数

- 测试集年份比例：20%
- 随机森林树数量：300
- 最大树深度：8
- 叶节点最小样本数：3

在各预测页面修改参数后，点击“训练 / 修改参数后重新计算”即可重新训练对应模型。

## 4. 本地运行

在项目根目录执行：

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 5. 数据说明

页面保留原程序的数据处理口径：
- 商品出口额、商品进口额来自世界银行WDI。
- 数字服务出口额来自WTO Digitally Delivered Services Trade Dataset。
- WTO文件应为原始DDS bulk download CSV；程序筛选FLOW=X、PARTNER=World、INDICATOR=DDS。
- WTO原始VALUE按百万美元处理，程序乘以1,000,000转换为美元。

## 6. 部署

将整个项目文件夹中的所有文件上传到同一个GitHub仓库（不要只上传app.py）。
Streamlit Community Cloud部署时：
- Main file path：`app.py`
- Requirements：使用项目根目录中的`requirements.txt`

## 7. 版本信息

- 版本：1.0.0
- 日期：2026-12-09
- 作者字段：项目开发者（可在app.py顶部修改）
