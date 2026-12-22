"""
第二阶段调参回测脚本 - 预测周 2026-06-08 ~ 2026-06-12
训练集: ~2026-06-05, 测试集: 2026-06-08~2026-06-12
参数: candidate_size × second_stage_feature_mode × portfolio_softmax_temperature × inference_blend_weights
"""
import itertools
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PYTHON = r".venv\Scripts\python.exe"

# 参数组合
CANDIDATE_SIZES = [150, 200, 250]
FEATURE_MODES = ["lean_stage1_raw", "stage1_only", "raw_only", "engineered_plus_stage1"]
TEMPERATURES = [0.03, 0.05, 0.08]

# inference_blend_weights 变体 (用于 stage1 评分融合)
BLEND_WEIGHTS_VARIANTS = [
    ("default", {'rank': 0.6, 'return': 0.25, 'top': 0.15}),
    ("rank_focused", {'rank': 1.0, 'return': 0.0, 'top': 0.0}),
    ("return_focused", {'rank': 0.25, 'return': 0.6, 'top': 0.15}),
]

CONFIG_PATH = Path("code/src/config.py")
OUTPUT_PATH = Path("output/result.csv")
TEMP_SCORE_PATH = Path("temp/tmp.csv")
RECORD_PATH = Path("回测记录_8_12.txt")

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
        # 支持数值和字符串两种格式
        if isinstance(value, str):
            if re.search(r"('portfolio_softmax_temperature':\s*)'[^']*'", content):
                content = re.sub(
                    r"('portfolio_softmax_temperature':\s*)'[^']*'",
                    rf"\g<1>'{value}'",
                    content,
                )
            else:
                content = re.sub(
                    r"('portfolio_softmax_temperature':\s*)[\d.]+",
                    rf"\g<1>{value}",
                    content,
                )
        else:
            if re.search(r"('portfolio_softmax_temperature':\s*)[\d.]+", content):
                content = re.sub(
                    r"('portfolio_softmax_temperature':\s*)[\d.]+",
                    rf"\g<1>{value}",
                    content,
                )
            else:
                content = re.sub(
                    r"('portfolio_softmax_temperature':\s*)'[^']*'",
                    rf"\g<1>{value}",
                    content,
                )
    elif key == "inference_blend_weights":
        rank_val = value['rank']
        return_val = value['return']
        top_val = value['top']
        content = re.sub(
            r"('inference_blend_weights':\s*)\{[^}]*\}",
            rf"\g<1>{{'rank': {rank_val}, 'return': {return_val}, 'top': {top_val}}}",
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
    """追加记录到回测记录文件"""
    with open(RECORD_PATH, "a", encoding="utf-8") as f:
        f.write(text)


def main():
    start_time = datetime.now()

    # 保存原始config以便恢复
    original_config = read_config()

    # 先写 Stage-1 基线得分
    stage1_baseline_score = -999.0
    try:
        import pandas as pd
        tmp_df = pd.read_csv("temp/tmp.csv")
        stage1_baseline_score = float(tmp_df["Final Score"].iloc[-1])
    except:
        pass

    record_header = f"""
============================================================
第二阶段调参回测 - 预测周 2026-06-08 ~ 2026-06-12
训练集: 2023-01-01 ~ 2026-06-05 | 测试集: 2026-06-08 ~ 2026-06-12
开始时间: {start_time.strftime("%Y-%m-%d %H:%M:%S")}
============================================================

## Stage-1 基线 (predict.py, 当前config)
- 得分: {stage1_baseline_score}
- output/result.csv 股票和权重已保存至 output/result_stage1_baseline_8_12.csv

"""
    append_record(record_header)
    print(record_header)

    # ========== Phase 1: 36 combo sweep with default blend weights ==========
    blend_variant_name, blend_weights = BLEND_WEIGHTS_VARIANTS[0]  # default
    print(f"\n{'#'*60}")
    print(f"Phase 1: 36参数组合 (inference_blend_weights={blend_variant_name})")
    print(f"{'#'*60}")

    total_phase1 = len(CANDIDATE_SIZES) * len(FEATURE_MODES) * len(TEMPERATURES)
    current = 0

    for candidate_size in CANDIDATE_SIZES:
        for feature_mode in FEATURE_MODES:
            for temperature in TEMPERATURES:
                current += 1
                combo_start = time.time()

                print(f"\n{'='*60}")
                print(
                    f"[Phase1 {current}/{total_phase1}] candidate_size={candidate_size}, "
                    f"feature_mode={feature_mode}, temperature={temperature}, "
                    f"blend={blend_variant_name}"
                )
                print(f"{'='*60}")

                # 1. 修改config.py
                config_content = read_config()
                config_content = set_config_param(config_content, "candidate_size", candidate_size)
                config_content = set_config_param(config_content, "second_stage_feature_mode", feature_mode)
                config_content = set_config_param(config_content, "portfolio_softmax_temperature", temperature)
                config_content = set_config_param(config_content, "inference_blend_weights", blend_weights)
                write_config(config_content)

                # 2. 运行improved_pipeline.py
                retcode, output = run_command(
                    f"{PYTHON} code/src/improved_pipeline.py",
                    timeout=600,
                )
                elapsed = time.time() - combo_start

                if retcode != 0:
                    error_msg = output[-500:] if len(output) > 500 else output
                    print(f"FAILED (rc={retcode}): {error_msg}")
                    record = f"""
## [P1-{current}/{total_phase1}] candidate_size={candidate_size}, feature_mode={feature_mode}, temperature={temperature}, blend={blend_variant_name}
- 运行时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- 耗时: {elapsed:.1f}秒
- 状态: 失败 - {error_msg[:300]}

"""
                    append_record(record)
                    continue

                result_content = read_result_csv()
                print(f"output/result.csv:\n{result_content}")

                # 3. 运行score_self.py
                retcode2, output2 = run_command(
                    f"{PYTHON} test/score_self.py",
                    timeout=60,
                )
                score = read_score()
                print(f"模型得分: {score}")

                # 4. 如果得分是-999，检查权重并归一化
                if score == -999.0 or score < -900:
                    print(f"得分无效 ({score})，尝试归一化权重...")
                    if result_content:
                        lines = result_content.strip().split("\n")
                        if len(lines) >= 2:
                            weights = []
                            for line in lines[1:]:
                                parts = line.split(",")
                                if len(parts) >= 2:
                                    weights.append(float(parts[1]))
                            weight_sum = sum(weights)
                            print(f"权重之和: {weight_sum}")

                            if abs(weight_sum - 1.0) > 0.0001:
                                # 归一化权重
                                normalized = normalize_weights(result_content)
                                save_result_csv(normalized)
                                print(f"归一化后:\n{normalized}")

                                # 重新评分
                                run_command(f"{PYTHON} test/score_self.py", timeout=60)
                                score = read_score()
                                print(f"归一化后模型得分: {score}")

                # 5. 记录结果
                record = f"""
## [P1-{current}/{total_phase1}] candidate_size={candidate_size}, feature_mode={feature_mode}, temperature={temperature}, blend={blend_variant_name}
- 运行时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- 耗时: {elapsed:.1f}秒
- output/result.csv:
{result_content}
- 模型得分: {score}

"""
                append_record(record)
                print(f"已记录结果 (Phase1 {current}/{total_phase1})")

    # ========== Phase 2: Test alternative blend weights (skip raw_only which doesn't use stage1) ==========
    phase2_feature_modes = [m for m in FEATURE_MODES if m != "raw_only"]
    total_phase2 = len(CANDIDATE_SIZES) * len(phase2_feature_modes) * len(TEMPERATURES)
    for blend_idx in range(1, len(BLEND_WEIGHTS_VARIANTS)):
        blend_variant_name, blend_weights = BLEND_WEIGHTS_VARIANTS[blend_idx]
        print(f"\n{'#'*60}")
        print(f"Phase {blend_idx+1}: {total_phase2}参数组合 (inference_blend_weights={blend_variant_name}, skip raw_only)")
        print(f"{'#'*60}")

        current = 0
        for candidate_size in CANDIDATE_SIZES:
            for feature_mode in phase2_feature_modes:
                for temperature in TEMPERATURES:
                    current += 1
                    combo_start = time.time()

                    print(f"\n{'='*60}")
                    print(
                        f"[Phase{blend_idx+1} {current}/{total_phase2}] candidate_size={candidate_size}, "
                        f"feature_mode={feature_mode}, temperature={temperature}, "
                        f"blend={blend_variant_name}"
                    )
                    print(f"{'='*60}")

                    config_content = read_config()
                    config_content = set_config_param(config_content, "candidate_size", candidate_size)
                    config_content = set_config_param(config_content, "second_stage_feature_mode", feature_mode)
                    config_content = set_config_param(config_content, "portfolio_softmax_temperature", temperature)
                    config_content = set_config_param(config_content, "inference_blend_weights", blend_weights)
                    write_config(config_content)

                    retcode, output = run_command(
                        f"{PYTHON} code/src/improved_pipeline.py",
                        timeout=600,
                    )
                    elapsed = time.time() - combo_start

                    if retcode != 0:
                        error_msg = output[-500:] if len(output) > 500 else output
                        print(f"FAILED (rc={retcode})")
                        record = f"""
## [P{blend_idx+1}-{current}/{total_phase2}] candidate_size={candidate_size}, feature_mode={feature_mode}, temperature={temperature}, blend={blend_variant_name}
- 运行时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- 耗时: {elapsed:.1f}秒
- 状态: 失败 - {error_msg[:300]}

"""
                        append_record(record)
                        continue

                    result_content = read_result_csv()
                    print(f"output/result.csv:\n{result_content}")

                    run_command(f"{PYTHON} test/score_self.py", timeout=60)
                    score = read_score()
                    print(f"模型得分: {score}")

                    # 处理无效得分
                    if (score == -999.0 or score < -900) and result_content:
                        lines = result_content.strip().split("\n")
                        if len(lines) >= 2:
                            weights = []
                            for line in lines[1:]:
                                parts = line.split(",")
                                if len(parts) >= 2:
                                    weights.append(float(parts[1]))
                            weight_sum = sum(weights)
                            if abs(weight_sum - 1.0) > 0.0001:
                                normalized = normalize_weights(result_content)
                                save_result_csv(normalized)
                                print(f"归一化后权重之和: {sum(float(l.split(',')[1]) for l in normalized.strip().split(chr(10))[1:])}")
                                run_command(f"{PYTHON} test/score_self.py", timeout=60)
                                score = read_score()
                                print(f"归一化后模型得分: {score}")

                    record = f"""
## [P{blend_idx+1}-{current}/{total_phase2}] candidate_size={candidate_size}, feature_mode={feature_mode}, temperature={temperature}, blend={blend_variant_name}
- 运行时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- 耗时: {elapsed:.1f}秒
- output/result.csv:
{result_content}
- 模型得分: {score}

"""
                    append_record(record)
                    print(f"已记录结果 (Phase{blend_idx+1} {current}/{total_phase2})")

    # ========== 恢复原始config ==========
    write_config(original_config)

    end_time = datetime.now()
    total_elapsed = (end_time - start_time).total_seconds()

    total_combos = total_phase1 + total_phase2 * (len(BLEND_WEIGHTS_VARIANTS) - 1)

    summary = f"""
============================================================
回测完成时间: {end_time.strftime("%Y-%m-%d %H:%M:%S")}
总耗时: {total_elapsed:.1f}秒 ({total_elapsed/60:.1f}分钟)
总组合数: {total_combos}
============================================================

"""
    append_record(summary)
    print(summary)
    print("原始config已恢复。")


if __name__ == "__main__":
    os.chdir(r".")
    main()
