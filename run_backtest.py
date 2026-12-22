"""
第二阶段调参回测脚本 - 自动运行36个参数组合
测试时间段: 训练集 ~2026-06-12, 测试集 2026-06-15~2026-06-19
"""
import itertools
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# 参数组合
CANDIDATE_SIZES = [150, 200, 250]
FEATURE_MODES = ["lean_stage1_raw", "stage1_only", "raw_only", "engineered_plus_stage1"]
TEMPERATURES = [0.03, 0.05, 0.08]

CONFIG_PATH = Path("code/src/config.py")
OUTPUT_PATH = Path("output/result.csv")
TEMP_SCORE_PATH = Path("temp/tmp.csv")
RECORD_PATH = Path("回测记录.txt")

# 确保目录存在
Path("temp").mkdir(parents=True, exist_ok=True)


def read_config() -> str:
    return CONFIG_PATH.read_text(encoding="utf-8")


def write_config(content: str) -> None:
    CONFIG_PATH.write_text(content, encoding="utf-8")


def set_config_param(content: str, key: str, value) -> str:
    """修改config.py中的参数值"""
    if key == "candidate_size":
        content = re.sub(r"('candidate_size':\s*)\d+", rf"\g<1>{value}", content)
    elif key == "second_stage_feature_mode":
        content = re.sub(
            r"('second_stage_feature_mode':\s*)'[^']*'",
            rf"\g<1>'{value}'",
            content,
        )
    elif key == "portfolio_softmax_temperature":
        if isinstance(value, str):
            content = re.sub(
                r"('portfolio_softmax_temperature':\s*)'[^']*'",
                rf"\g<1>'{value}'",
                content,
            )
        else:
            content = re.sub(
                r"('portfolio_softmax_temperature':\s*)'[^']*'",
                rf"\g<1>{value}",
                content,
            )
    return content


def run_command(cmd: str, timeout: int = 600) -> tuple[int, str]:
    """运行命令并返回 (返回码, 输出)"""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stdout + result.stderr
        return result.returncode, output
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT"
    except Exception as e:
        return -1, str(e)


def read_result_csv() -> str:
    """读取output/result.csv内容"""
    if not OUTPUT_PATH.exists():
        return ""
    return OUTPUT_PATH.read_text(encoding="utf-8").strip()


def read_score() -> float:
    """读取temp/tmp.csv中的得分"""
    if not TEMP_SCORE_PATH.exists():
        return -999.0
    try:
        import pandas as pd
        df = pd.read_csv(TEMP_SCORE_PATH)
        return float(df["Final Score"].iloc[-1])
    except Exception:
        return -999.0


def normalize_weights(result_csv_content: str) -> str:
    """归一化权重，使权重之和为1"""
    lines = result_csv_content.strip().split("\n")
    if len(lines) < 2:
        return result_csv_content

    header = lines[0]
    data_lines = lines[1:]

    weights = []
    for line in data_lines:
        parts = line.split(",")
        if len(parts) >= 2:
            weights.append(float(parts[1]))

    if not weights:
        return result_csv_content

    total = sum(weights)
    if total <= 0:
        return result_csv_content

    # 归一化
    normalized = [w / total for w in weights]

    # 重新格式化
    new_lines = [header]
    for i, line in enumerate(data_lines):
        parts = line.split(",")
        stock_id = parts[0]
        new_lines.append(f"{stock_id},{normalized[i]:.10f}")

    return "\n".join(new_lines)


def save_result_csv(content: str) -> None:
    """保存归一化后的result.csv"""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(content, encoding="utf-8")


def append_record(text: str) -> None:
    """追加记录到回测记录.txt"""
    with open(RECORD_PATH, "a", encoding="utf-8") as f:
        f.write(text)


def main():
    start_time = datetime.now()

    record_header = f"""
============================================================
第二阶段调参回测 - 新一周数据
训练集: 2023-01-01 ~ 2026-06-12 | 测试集: 2026-06-15 ~ 2026-06-19
开始时间: {start_time.strftime("%Y-%m-%d %H:%M:%S")}
============================================================

"""
    append_record(record_header)
    print(record_header)

    total = len(CANDIDATE_SIZES) * len(FEATURE_MODES) * len(TEMPERATURES)
    current = 0

    for candidate_size in CANDIDATE_SIZES:
        for feature_mode in FEATURE_MODES:
            for temperature in TEMPERATURES:
                current += 1
                print(f"\n{'='*60}")
                print(
                    f"参数组合 {current}/{total}: candidate_size={candidate_size}, "
                    f"second_stage_feature_mode={feature_mode}, "
                    f"portfolio_softmax_temperature={temperature}"
                )
                print(f"{'='*60}")

                # 1. 修改config.py
                config_content = read_config()
                config_content = set_config_param(
                    config_content, "candidate_size", candidate_size
                )
                config_content = set_config_param(
                    config_content, "second_stage_feature_mode", feature_mode
                )
                config_content = set_config_param(
                    config_content,
                    "portfolio_softmax_temperature",
                    temperature,
                )
                write_config(config_content)

                # 2. 运行improved_pipeline.py
                combo_start = time.time()
                retcode, output = run_command(
                    "python code/src/improved_pipeline.py",
                    timeout=600,
                )
                elapsed = time.time() - combo_start

                if retcode != 0:
                    error_msg = f"运行失败 (返回码={retcode}): {output[:500]}"
                    print(error_msg)
                    record = f"""
## 参数组合 {current}/{total}: candidate_size={candidate_size}, second_stage_feature_mode={feature_mode}, portfolio_softmax_temperature={temperature}
- 运行时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- 耗时: {elapsed:.1f}秒
- 状态: 失败 - {error_msg}

"""
                    append_record(record)
                    continue

                result_content = read_result_csv()
                print(f"output/result.csv:\n{result_content}")

                # 3. 运行score_self.py
                retcode2, output2 = run_command(
                    "python test/score_self.py",
                    timeout=60,
                )
                score = read_score()
                print(f"模型得分: {score}")

                # 4. 如果得分是-999，检查权重并归一化
                if score == -999.0 or score < -900:
                    print(f"得分无效 ({score})，检查权重...")
                    if result_content:
                        # 检查权重之和
                        lines = result_content.strip().split("\n")
                        if len(lines) >= 2:
                            weights = []
                            for line in lines[1:]:
                                parts = line.split(",")
                                if len(parts) >= 2:
                                    weights.append(float(parts[1]))
                            weight_sum = sum(weights)
                            print(f"权重之和: {weight_sum}")

                            if weight_sum > 1.0 or weight_sum < 0:
                                # 归一化权重
                                normalized = normalize_weights(result_content)
                                save_result_csv(normalized)
                                print(f"归一化后:\n{normalized}")

                                # 重新评分
                                retcode3, output3 = run_command(
                                    "python test/score_self.py",
                                    timeout=60,
                                )
                                score = read_score()
                                print(f"归一化后模型得分: {score}")

                # 5. 记录结果
                record = f"""
## 参数组合 {current}/{total}: candidate_size={candidate_size}, second_stage_feature_mode={feature_mode}, portfolio_softmax_temperature={temperature}
- 运行时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- 耗时: {elapsed:.1f}秒
- output/result.csv:
{result_content}
- 模型得分: {score}

"""
                append_record(record)
                print(f"已记录结果")

    end_time = datetime.now()
    total_elapsed = (end_time - start_time).total_seconds()

    summary = f"""
============================================================
回测完成时间: {end_time.strftime("%Y-%m-%d %H:%M:%S")}
总耗时: {total_elapsed:.1f}秒 ({total_elapsed/60:.1f}分钟)
============================================================

"""
    append_record(summary)
    print(summary)


if __name__ == "__main__":
    # 切换到项目目录
    os.chdir(r".")
    main()
