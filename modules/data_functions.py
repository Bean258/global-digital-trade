"""全球数字贸易数据获取、清洗与面板构建函数。"""

import requests
import numpy as np
import pandas as pd
import streamlit as st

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
    """读取单项世界银行WDI指标。"""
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
        raise RuntimeError(f"WDI API返回了非预期响应：{str(payload)[:400]}")
    if len(payload) < 2 or payload[1] is None or not isinstance(payload[1], list):
        if payload and isinstance(payload[0], dict) and payload[0].get("message"):
            raise RuntimeError(f"WDI API提示：{payload[0].get('message')}")
        return pd.DataFrame(columns=columns)

    records = []
    for item in payload[1]:
        country = item.get("country") or {}
        iso2 = str(country.get("id") or country.get("iso2Code") or "").strip().upper()
        value = item.get("value")
        date_value = item.get("date")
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
    """获取并按经济体代码、年份合并WDI指标。"""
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
                    part, on=WDI_KEYS, how="outer", validate="one_to_one"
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
    """从WTO DDS原始CSV中提取出口、World伙伴、DDS总项。"""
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
            + "。请上传WTO下载的原始批量CSV。"
        )

    for col in ["FLOW", "REPORTER_CODE", "REPORTER_NAME", "PARTNER", "INDICATOR"]:
        raw[col] = raw[col].astype("string").str.strip()

    selected = raw[
        raw["FLOW"].str.upper().eq("X")
        & raw["PARTNER"].str.casefold().eq("world")
        & raw["INDICATOR"].str.upper().eq("DDS")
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
    """合并WTO数字服务出口数据和世界银行WDI数据。"""
    digital, wto_stats = read_wto(wto_file)
    digital = digital[digital["year"].between(start_year, end_year)].copy()
    if digital.empty:
        raise ValueError(
            f"WTO文件在{start_year}—{end_year}年没有数字服务出口记录。"
        )

    wdi, failures = fetch_all_wdi(start_year, end_year)
    digital["country_code"] = digital["country_code"].astype(str).str.strip().str.upper()
    wdi["country_code"] = wdi["country_code"].astype(str).str.strip().str.upper()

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
            f"共同代码数：{overlap}。请检查数据年份覆盖。"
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
