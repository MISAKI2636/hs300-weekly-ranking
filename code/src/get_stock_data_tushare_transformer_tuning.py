#!/usr/bin/env python3
"""
获取沪深300指数成分股历史数据
- 获取指定日期附近沪深300的成分股
- 抓取每只股票指定时间范围的历史量价数据
- 使用 Tushare Pro 平台
- 保存格式保持与原 baostock 版本一致:
  股票代码,日期,开盘,收盘,最高,最低,成交量,成交额,振幅,涨跌额,换手率,涨跌幅

使用前准备：
1. pip install -U tushare
2. 推荐设置环境变量 TUSHARE_TOKEN；也可以直接修改下方 TUSHARE_TOKEN。
"""

import os
import time
import calendar
from datetime import datetime

import pandas as pd
import tushare as ts


# ========== 可按需修改的配置 ==========
# 推荐把 token 放到环境变量 TUSHARE_TOKEN 中，避免把个人 token 写进提交包。
TUSHARE_TOKEN = os.environ.get("TUSHARE_TOKEN", "")

# 沪深300在不同接口/数据源中可能存在两个常见代码，脚本会依次尝试。
HS300_INDEX_CODES = ["000300.SH", "399300.SZ"]

# 原说明里写的是“获取2026年2月20日沪深300成分股”。
# Tushare index_weight 是月度数据，因此脚本会取该日期所在月份中 <= 该日期的最新一批成分数据；
# 如果没有 <= 该日期的数据，则取当月最新一批。
HS300_TARGET_DATE = "2026-02-20"

# baostock 原脚本 adjustflag="1" 表示后复权；Tushare 对应使用 hfq。
ADJ_TYPE = "hfq"

# Tushare daily 接口中：vol 单位通常为“手”，amount 单位通常为“千元”。
# baostock 原字段通常按“股”和“元”保存。为了尽量兼容旧数据，这里默认转换单位。
CONVERT_TUSHARE_UNITS_TO_BAOSTOCK_STYLE = True

# 防止请求过快。若你的积分/权限较高，可适当调小；如触发限频，可调大。
REQUEST_SLEEP_SECONDS = 0.15


PRO = None


# ========== Tushare 初始化 / 代码格式转换 ==========
def login(token=None):
    """初始化 Tushare Pro。保留 login() 名称，减少对原脚本主体结构的改动。"""
    global PRO

    token = token or TUSHARE_TOKEN
    if not token or token.strip() in {"your token here", "YOUR_TOKEN", ""}:
        raise ValueError(
            "未检测到 Tushare token。请先设置环境变量 TUSHARE_TOKEN，"
            "或在脚本顶部 TUSHARE_TOKEN 中填入你的 token。"
        )

    # set_token 不是每次都必须，但保留它方便本地持久化配置。
    ts.set_token(token)
    PRO = ts.pro_api(token)
    print("Tushare Pro 初始化成功")
    return PRO


def logout():
    """Tushare Pro 无需像 baostock 一样登出。保留函数以兼容原流程。"""
    print("Tushare Pro 无需登出，程序结束")


def require_pro():
    """确保 PRO 已初始化。"""
    if PRO is None:
        raise RuntimeError("Tushare Pro 尚未初始化，请先调用 login()")
    return PRO


def to_tushare_date(date_str):
    """将 YYYY-MM-DD / YYYY/M/D 等日期转为 Tushare 所需 YYYYMMDD。"""
    return pd.to_datetime(date_str).strftime("%Y%m%d")


def to_api_date(date_str):
    """将日期统一转为 YYYY-MM-DD，兼容原脚本内部日期比较。"""
    return pd.to_datetime(date_str).strftime("%Y-%m-%d")


def month_range_for_date(date_str):
    """返回指定日期所在月的第一天和最后一天，格式 YYYYMMDD。"""
    dt = pd.to_datetime(date_str)
    last_day = calendar.monthrange(dt.year, dt.month)[1]
    start = datetime(dt.year, dt.month, 1).strftime("%Y%m%d")
    end = datetime(dt.year, dt.month, last_day).strftime("%Y%m%d")
    return start, end


def format_date_without_zero_padding(date_series):
    """输出为原脚本风格 YYYY/M/D，避免 Windows 不支持 %-m / %-d 的问题。"""
    dt = pd.to_datetime(date_series)
    return dt.dt.year.astype(str) + "/" + dt.dt.month.astype(str) + "/" + dt.dt.day.astype(str)


def tushare_to_baostock_code(ts_code):
    """将 600000.SH / 000001.SZ 转为 sh.600000 / sz.000001。"""
    ts_code = str(ts_code).strip()
    if ts_code.endswith(".SH"):
        return "sh." + ts_code[:6]
    if ts_code.endswith(".SZ"):
        return "sz." + ts_code[:6]
    if ts_code.endswith(".BJ"):
        return "bj." + ts_code[:6]
    return ts_code


def any_code_to_tushare_code(code):
    """兼容 baostock 风格、Tushare 风格、纯6位代码，统一转为 Tushare ts_code。"""
    code = str(code).strip()

    if code.endswith((".SH", ".SZ", ".BJ")):
        return code

    if code.startswith("sh."):
        return code.replace("sh.", "") + ".SH"
    if code.startswith("sz."):
        return code.replace("sz.", "") + ".SZ"
    if code.startswith("bj."):
        return code.replace("bj.", "") + ".BJ"

    pure_code = code.zfill(6)
    # A股常用规则：6/9 开头多为上交所，0/2/3 开头多为深交所，8/4 开头多为北交所。
    if pure_code.startswith(("6", "9")):
        return pure_code + ".SH"
    if pure_code.startswith(("0", "2", "3")):
        return pure_code + ".SZ"
    if pure_code.startswith(("8", "4")):
        return pure_code + ".BJ"
    raise ValueError(f"无法判断股票代码所属交易所: {code}")


def pure_code_from_any(code):
    """提取纯6位股票代码。"""
    code = str(code).strip()
    if code.startswith(("sh.", "sz.", "bj.")):
        return code[3:].zfill(6)
    if code.endswith((".SH", ".SZ", ".BJ")):
        return code[:6].zfill(6)
    return code.zfill(6)


# ========== 数据获取 ==========
def get_hs300_stocks(index_date=HS300_TARGET_DATE):
    """获取沪深300成分股列表，并模拟原 baostock 返回字段 code / code_name。"""
    pro = require_pro()
    print("正在获取沪深300成分股列表...")

    month_start, month_end = month_range_for_date(index_date)
    target_yyyymmdd = to_tushare_date(index_date)
    last_error = None
    weight_df = pd.DataFrame()
    used_index_code = None

    for index_code in HS300_INDEX_CODES:
        try:
            tmp = pro.index_weight(
                index_code=index_code,
                start_date=month_start,
                end_date=month_end,
                fields="index_code,con_code,trade_date,weight",
            )
            time.sleep(REQUEST_SLEEP_SECONDS)
        except Exception as e:
            last_error = e
            continue

        if tmp is not None and not tmp.empty:
            tmp = tmp.copy()
            tmp["trade_date"] = tmp["trade_date"].astype(str)

            # Tushare index_weight 是月度数据：优先取 <= 目标日期的最新 trade_date。
            candidate = tmp[tmp["trade_date"] <= target_yyyymmdd]
            if candidate.empty:
                candidate = tmp
            latest_trade_date = candidate["trade_date"].max()
            weight_df = candidate[candidate["trade_date"] == latest_trade_date].copy()
            used_index_code = index_code
            break

    if weight_df.empty:
        msg = "获取沪深300成分股失败：index_weight 未返回数据。"
        if last_error is not None:
            msg += f" 最后一次错误: {last_error}"
        msg += " 请确认 Tushare token、积分权限，以及 HS300_INDEX_CODES 配置。"
        raise RuntimeError(msg)

    # 去重，防止同一成分股重复。
    weight_df = weight_df.drop_duplicates(subset=["con_code"], keep="last").copy()

    # 补股票名称。若权限或网络问题导致 stock_basic 失败，不影响后续下载。
    try:
        basic_df = pro.stock_basic(
            exchange="",
            list_status="L",
            fields="ts_code,symbol,name",
        )
        time.sleep(REQUEST_SLEEP_SECONDS)
        if basic_df is not None and not basic_df.empty:
            weight_df = weight_df.merge(
                basic_df,
                left_on="con_code",
                right_on="ts_code",
                how="left",
            )
    except Exception as e:
        print(f"  警告: 获取股票名称失败，仅保存代码。原因: {e}")
        weight_df["ts_code"] = weight_df["con_code"]
        weight_df["symbol"] = weight_df["con_code"].str[:6]
        weight_df["name"] = ""

    if "ts_code" not in weight_df.columns:
        weight_df["ts_code"] = weight_df["con_code"]
    if "symbol" not in weight_df.columns:
        weight_df["symbol"] = weight_df["con_code"].str[:6]
    if "name" not in weight_df.columns:
        weight_df["name"] = ""

    weight_df["code"] = weight_df["con_code"].apply(tushare_to_baostock_code)
    weight_df["code_name"] = weight_df["name"].fillna("")
    weight_df["date"] = pd.to_datetime(weight_df["trade_date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    weight_df["纯代码"] = weight_df["con_code"].str[:6].str.zfill(6)

    # 保留原脚本关心的字段，同时多保留 Tushare 字段，便于排查。
    output_cols = [
        "date", "code", "code_name", "纯代码",
        "index_code", "con_code", "ts_code", "symbol", "name", "trade_date", "weight",
    ]
    output_cols = [col for col in output_cols if col in weight_df.columns]
    result = weight_df[output_cols].sort_values("纯代码").reset_index(drop=True)

    print(
        f"获取到 {len(result)} 只沪深300成分股 "
        f"(index_code={used_index_code}, trade_date={result['trade_date'].iloc[0]})"
    )
    return result


def get_stock_history(stock_code, start_date, end_date):
    """获取单只股票历史数据，返回列名和格式保持与原 baostock 版本一致。"""
    pro = require_pro()
    ts_code = any_code_to_tushare_code(stock_code)
    pure_code = pure_code_from_any(ts_code)
    start_yyyymmdd = to_tushare_date(start_date)
    end_yyyymmdd = to_tushare_date(end_date)

    # 价格数据：优先使用 pro_bar，以获得后复权价格，对应原 baostock adjustflag="1"。
    try:
        price_df = ts.pro_bar(
            api=pro,
            ts_code=ts_code,
            adj=ADJ_TYPE,
            start_date=start_yyyymmdd,
            end_date=end_yyyymmdd,
            asset="E",
        )
        time.sleep(REQUEST_SLEEP_SECONDS)
    except Exception as e:
        raise RuntimeError(f"查询 {ts_code} 日线数据失败: {e}")

    if price_df is None or price_df.empty:
        return None

    price_df = price_df.copy()
    price_df["trade_date"] = price_df["trade_date"].astype(str)

    # 换手率：Tushare 的 daily / pro_bar 不一定直接带 turnover_rate，所以用 daily_basic 补。
    try:
        turn_df = pro.daily_basic(
            ts_code=ts_code,
            start_date=start_yyyymmdd,
            end_date=end_yyyymmdd,
            fields="ts_code,trade_date,turnover_rate",
        )
        time.sleep(REQUEST_SLEEP_SECONDS)
    except Exception as e:
        print(f"  警告: {ts_code} 换手率获取失败，将填充为空。原因: {e}")
        turn_df = pd.DataFrame(columns=["ts_code", "trade_date", "turnover_rate"])

    if turn_df is not None and not turn_df.empty:
        turn_df = turn_df.copy()
        turn_df["trade_date"] = turn_df["trade_date"].astype(str)
        df = price_df.merge(turn_df, on=["ts_code", "trade_date"], how="left")
    else:
        df = price_df.copy()
        df["turnover_rate"] = pd.NA

    # 统一字段名，兼容不同 Tushare 版本可能返回的字段。
    if "preclose" in df.columns and "pre_close" not in df.columns:
        df = df.rename(columns={"preclose": "pre_close"})
    if "pctChg" in df.columns and "pct_chg" not in df.columns:
        df = df.rename(columns={"pctChg": "pct_chg"})

    required_cols = ["open", "high", "low", "close", "pre_close", "vol", "amount", "pct_chg"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise RuntimeError(f"{ts_code} 返回数据缺少必要字段: {missing_cols}")

    numeric_cols = ["open", "high", "low", "close", "pre_close", "vol", "amount", "turnover_rate", "pct_chg"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 计算原脚本需要的派生字段。
    df["振幅"] = ((df["high"] - df["low"]) / df["pre_close"] * 100).round(2)
    df["涨跌额"] = (df["close"] - df["pre_close"]).round(2)

    if CONVERT_TUSHARE_UNITS_TO_BAOSTOCK_STYLE:
        df["成交量_兼容"] = df["vol"] * 100       # 手 -> 股
        df["成交额_兼容"] = df["amount"] * 1000   # 千元 -> 元
    else:
        df["成交量_兼容"] = df["vol"]
        df["成交额_兼容"] = df["amount"]

    df = df.sort_values("trade_date").reset_index(drop=True)

    # 组装为与原 baostock 版本完全一致的列名和顺序。
    out = pd.DataFrame({
        "股票代码": pure_code,
        "日期": format_date_without_zero_padding(pd.to_datetime(df["trade_date"], format="%Y%m%d")),
        "开盘": df["open"],
        "收盘": df["close"],
        "最高": df["high"],
        "最低": df["low"],
        "成交量": df["成交量_兼容"],
        "成交额": df["成交额_兼容"],
        "振幅": df["振幅"],
        "涨跌额": df["涨跌额"],
        "换手率": df["turnover_rate"],
        "涨跌幅": df["pct_chg"],
    })

    columns = [
        "股票代码", "日期", "开盘", "收盘", "最高", "最低",
        "成交量", "成交额", "振幅", "涨跌额", "换手率", "涨跌幅",
    ]
    return out[columns]


# ========== 本地 CSV 增量更新逻辑：基本沿用原脚本 ==========
def get_existing_stocks(output_path):
    """获取已经保存的股票代码列表。"""
    if not os.path.exists(output_path):
        return set()
    try:
        df = pd.read_csv(output_path)
        if "股票代码" in df.columns and len(df) > 0:
            return set(df["股票代码"].astype(str).str.zfill(6).unique())
    except Exception:
        pass
    return set()


def get_stock_date_range(output_path, stock_code, start_date=None, end_date=None):
    """获取某只股票在现有数据中的日期范围（可限定目标时间窗）。"""
    stock_code = str(stock_code).zfill(6)
    if not os.path.exists(output_path):
        return None, None
    try:
        df = pd.read_csv(output_path)
        if "股票代码" not in df.columns or "日期" not in df.columns:
            return None, None
        stock_df = df[df["股票代码"].astype(str).str.zfill(6) == stock_code].copy()
        if len(stock_df) == 0:
            return None, None

        stock_df.loc[:, "日期_dt"] = pd.to_datetime(stock_df["日期"], format="%Y/%m/%d", errors="coerce")
        stock_df = stock_df.dropna(subset=["日期_dt"])
        if len(stock_df) == 0:
            return None, None

        if start_date is not None:
            start_dt = pd.to_datetime(start_date)
            stock_df = stock_df[stock_df["日期_dt"] >= start_dt]
        if end_date is not None:
            end_dt = pd.to_datetime(end_date)
            stock_df = stock_df[stock_df["日期_dt"] <= end_dt]
        if len(stock_df) == 0:
            return None, None

        return stock_df["日期_dt"].min().strftime("%Y-%m-%d"), stock_df["日期_dt"].max().strftime("%Y-%m-%d")
    except Exception as e:
        print(f"  警告: 读取股票 {stock_code} 现有日期范围失败: {e}")
        return None, None


def parse_api_date(date_str):
    """将 API 日期 YYYY-MM-DD 转为 datetime。"""
    return datetime.strptime(date_str, "%Y-%m-%d")


def format_api_date(dt):
    """将 datetime 转为 API 日期格式 YYYY-MM-DD。"""
    return dt.strftime("%Y-%m-%d")


def filter_data_by_date_range(df, start_date, end_date):
    """过滤 DataFrame，仅保留目标时间窗内的数据。"""
    if df is None or df.empty:
        return df

    if "日期" not in df.columns:
        return df

    filtered = df.copy()
    filtered.loc[:, "日期_dt"] = pd.to_datetime(filtered["日期"], format="%Y/%m/%d", errors="coerce")
    filtered = filtered.dropna(subset=["日期_dt"])

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    filtered = filtered[(filtered["日期_dt"] >= start_dt) & (filtered["日期_dt"] <= end_dt)].copy()
    filtered = filtered.drop(columns=["日期_dt"])
    return filtered


def merge_stock_data(existing_df, new_df, stock_code):
    """合并现有数据和新数据，保持同一股票数据相邻。"""
    if new_df is None or new_df.empty:
        return existing_df

    stock_code = str(stock_code).zfill(6)
    existing_df = existing_df.copy()
    existing_df["股票代码_str"] = existing_df["股票代码"].astype(str).str.zfill(6)

    other_df = existing_df[existing_df["股票代码_str"] != stock_code].drop(columns=["股票代码_str"])
    stock_existing = existing_df[existing_df["股票代码_str"] == stock_code].drop(columns=["股票代码_str"])

    if not stock_existing.empty:
        stock_existing_copy = stock_existing.copy()
        new_df_copy = new_df.copy()
        stock_existing_copy["日期_dt"] = pd.to_datetime(stock_existing_copy["日期"], format="%Y/%m/%d")
        new_df_copy["日期_dt"] = pd.to_datetime(new_df_copy["日期"], format="%Y/%m/%d")

        combined = pd.concat([stock_existing_copy, new_df_copy], ignore_index=True)
        combined = combined.drop_duplicates(subset=["日期_dt"], keep="last")
        combined = combined.sort_values("日期_dt")
        combined = combined.drop(columns=["日期_dt"])
    else:
        combined = new_df

    result = pd.concat([other_df, combined], ignore_index=True)
    return result


def main():
    save_dir = "./data"
    os.makedirs(save_dir, exist_ok=True)

    start_date = "2020-01-01"
    end_date = "2026-08-07"

    output_path = os.path.join(save_dir, "stock_data.csv")

    print(f"目标数据时间范围: {start_date} 至 {end_date}")
    print(f"输出文件: {output_path}")
    print("=" * 60)

    existing_stocks = get_existing_stocks(output_path)
    if existing_stocks:
        print(f"发现已有数据，包含 {len(existing_stocks)} 只股票，将检查每只股票是否需要增量更新")

    login()

    try:
        hs300_df = get_hs300_stocks()

        hs300_list_path = os.path.join(save_dir, "hs300_stock_list.csv")
        hs300_df.to_csv(hs300_list_path, index=False, encoding="utf-8-sig")

        existing_df = None
        if os.path.exists(output_path) and len(existing_stocks) > 0:
            try:
                existing_df = pd.read_csv(output_path)
                raw_len = len(existing_df)
                existing_df = filter_data_by_date_range(existing_df, start_date, end_date)
                filtered_len = len(existing_df)
                print(f"  已加载现有数据: {len(existing_df)} 条记录")
                if filtered_len != raw_len:
                    print(f"  已按目标区间过滤旧数据: {raw_len} -> {filtered_len}")
            except Exception as e:
                print(f"  警告: 读取现有数据失败: {e}")

        # 兼容旧逻辑：code 是 sh.600000 / sz.000001；纯代码是 6 位数字。
        if "纯代码" not in hs300_df.columns:
            hs300_df["纯代码"] = hs300_df["code"].apply(pure_code_from_any)

        failed_stocks = []
        total = len(hs300_df)
        success_count = 0
        new_stock_count = 0
        incremental_count = 0
        total_new_records = 0

        for idx, row in hs300_df.iterrows():
            stock_api_code = row.get("con_code", row.get("ts_code", row.get("code", "")))
            display_code = row.get("code", tushare_to_baostock_code(stock_api_code))
            stock_name = row.get("code_name", row.get("name", ""))
            pure_code = str(row.get("纯代码", pure_code_from_any(stock_api_code))).zfill(6)

            existing_min_date, existing_max_date = get_stock_date_range(output_path, pure_code, start_date, end_date)

            if existing_min_date and existing_max_date:
                need_early = existing_min_date > start_date
                need_late = existing_max_date < end_date

                if not need_early and not need_late:
                    print(
                        f"\n[{idx + 1}/{total}] {display_code} {stock_name} - "
                        f"数据已完整 ({existing_min_date} 至 {existing_max_date})，跳过"
                    )
                    continue

                print(f"\n[{idx + 1}/{total}] {display_code} {stock_name} - 增量更新")
                print(f"  现有数据范围: {existing_min_date} 至 {existing_max_date}")

                fetch_ranges = []
                if need_early:
                    fetch_start = start_date
                    fetch_end = (datetime.strptime(existing_min_date, "%Y-%m-%d") - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                    fetch_ranges.append((fetch_start, fetch_end, "早期"))
                if need_late:
                    late_start = datetime.strptime(existing_max_date, "%Y-%m-%d") + pd.Timedelta(days=1)
                    fetch_start = max(pd.to_datetime(start_date), pd.to_datetime(late_start)).strftime("%Y-%m-%d")
                    fetch_end = end_date
                    fetch_ranges.append((fetch_start, fetch_end, "近期"))
            else:
                print(f"\n[{idx + 1}/{total}] {display_code} {stock_name} - 全新获取")
                fetch_ranges = [(start_date, end_date, "全量")]

            try:
                all_new_data = []
                for fetch_start, fetch_end, period_name in fetch_ranges:
                    if pd.to_datetime(fetch_start) > pd.to_datetime(fetch_end):
                        continue
                    print(f"  获取{period_name}数据: {fetch_start} 至 {fetch_end}")
                    stock_data = get_stock_history(stock_api_code, fetch_start, fetch_end)
                    if stock_data is not None and not stock_data.empty:
                        all_new_data.append(stock_data)

                if all_new_data:
                    new_data = pd.concat(all_new_data, ignore_index=True)

                    if existing_df is not None and len(existing_df) > 0:
                        existing_df = merge_stock_data(existing_df, new_data, pure_code)
                        existing_df.to_csv(output_path, index=False, encoding="utf-8-sig")
                        incremental_count += 1
                    else:
                        new_data.to_csv(output_path, index=False, encoding="utf-8-sig")
                        existing_df = new_data
                        new_stock_count += 1

                    total_new_records += len(new_data)
                    success_count += 1
                    print(f"  ✓ 获取成功，新增 {len(new_data)} 条记录")
                else:
                    print("  ✗ 无新数据")

            except Exception as e:
                print(f"  ✗ 失败: {e}")
                failed_stocks.append((display_code, stock_name))

            if success_count > 0 and success_count % 10 == 0:
                print(f"\n  --- 已成功获取/更新 {success_count} 只，暂停2秒 ---")
                time.sleep(2)

        print("\n" + "=" * 60)
        print("本次运行完成!")
        print(f"  - 全新获取: {new_stock_count} 只股票")
        print(f"  - 增量更新: {incremental_count} 只股票")
        print(f"  - 失败: {len(failed_stocks)} 只股票")
        print(f"  - 新增记录: {total_new_records}")

        if os.path.exists(output_path):
            df = pd.read_csv(output_path)
            print("\n文件总览:")
            print(f"  - 文件大小: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
            print(f"  - 总行数: {len(df)}")
            print(f"  - 股票数量: {df['股票代码'].astype(str).str.zfill(6).nunique()}")
            if len(df) > 0:
                date_dt = pd.to_datetime(df["日期"], format="%Y/%m/%d", errors="coerce")
                print(f"  - 时间范围: {date_dt.min().strftime('%Y-%m-%d')} 至 {date_dt.max().strftime('%Y-%m-%d')}")

                stock_blocks = df.groupby(df["股票代码"].astype(str).str.zfill(6)).apply(
                    lambda x: x.index.max() - x.index.min() + 1
                ).sum()
                if stock_blocks == len(df):
                    print("  - 数据组织: ✓ 同一股票数据相邻")
                else:
                    print(f"  - 数据组织: 警告，股票数据块总长度({stock_blocks})与总行数({len(df)})不一致")

                print("\n前3行数据预览:")
                print(df.head(3).to_string(index=False))
                print("\n最后3行数据预览:")
                print(df.tail(3).to_string(index=False))

        if failed_stocks:
            failed_df = pd.DataFrame(failed_stocks, columns=["股票代码", "股票名称"])
            failed_path = os.path.join(save_dir, "failed_stocks.csv")
            failed_df.to_csv(failed_path, index=False, encoding="utf-8-sig")
            print(f"\n失败股票列表已保存至: {failed_path}")

    finally:
        logout()


if __name__ == "__main__":
    main()
