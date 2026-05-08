from __future__ import annotations

import argparse
from pathlib import Path

from src.data_preprocess import run_preprocess
from src.problem1_model import run_problem1
from src.problem2_grouping import run_problem2
from src.problem3_multifactor import run_problem3
from src.problem4_female_classification import run_problem4
from src.utils import DEFAULT_DATA_PATH, FIGURE_DIR, TABLE_DIR, ensure_directories, setup_matplotlib_chinese


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2025高教社杯C题：NIPT数据分析")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Excel数据文件路径，默认读取 data/附件 - 副本.xlsx",
    )
    parser.add_argument("--problem2-min-group-size", type=int, default=10, help="问题2优化分组的每组最少孕妇数")
    parser.add_argument("--problem2-lambda-fail", type=float, default=10.0, help="问题2未达标概率的风险权重")
    parser.add_argument("--problem2-mc-iterations", type=int, default=500, help="问题2检测误差Monte Carlo次数")
    parser.add_argument("--problem3-min-group-size", type=int, default=10, help="问题3优化分组的每组最少孕妇数")
    parser.add_argument("--problem3-p-target", type=float, default=0.90, help="问题3组内目标平均达标概率")
    parser.add_argument("--problem3-lambda-fail", type=float, default=10.0, help="问题3未达标风险惩罚权重")
    parser.add_argument("--problem3-mc-iterations", type=int, default=300, help="问题3检测误差Monte Carlo次数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_directories()
    setup_matplotlib_chinese()

    data = run_preprocess(args.data_path)
    run_problem1(data["male"], data_path=args.data_path)
    run_problem2(
        data["male"],
        data_path=args.data_path,
        min_group_size=args.problem2_min_group_size,
        lambda_fail=args.problem2_lambda_fail,
        mc_iterations=args.problem2_mc_iterations,
    )
    run_problem3(
        data["male"],
        data_path=args.data_path,
        min_group_size=args.problem3_min_group_size,
        p_target=args.problem3_p_target,
        lambda_fail=args.problem3_lambda_fail,
        mc_iterations=args.problem3_mc_iterations,
    )
    run_problem4(data["female"], data_path=args.data_path)

    print("预处理、问题1、问题2、问题3和问题4分析完成。")
    print(f"男胎记录数: {len(data['male'])}")
    print(f"女胎记录数: {len(data['female'])}")
    print(f"结果表目录: {TABLE_DIR}")
    print(f"图表目录: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
