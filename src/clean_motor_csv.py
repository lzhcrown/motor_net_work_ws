import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
import numpy as np
import pandas as pd


DEFAULT_PLOT_COLS = ["T1", "S1", "Q1", "POSITION"]


def setup_chinese_font():
    font_files = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    ]
    for font_file in font_files:
        if os.path.exists(font_file):
            font_manager.fontManager.addfont(font_file)
            font_name = font_manager.FontProperties(fname=font_file).get_name()
            rcParams["font.family"] = font_name
            rcParams["font.sans-serif"] = [font_name]
            break
    rcParams["axes.unicode_minus"] = False


setup_chinese_font()


def resolve_project_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    project_dir = Path(__file__).resolve().parents[1]
    return project_dir / path


def downsample_for_plot(x, y, max_points):
    if len(x) <= max_points:
        return x, y
    step = int(np.ceil(len(x) / max_points))
    return x[::step], y[::step]


def plot_cleaned_csv(df, plot_path, title, plot_cols, max_plot_points):
    plot_cols = [col for col in plot_cols if col in df.columns]
    if not plot_cols:
        raise ValueError("没有可绘制的列，请检查 --plot-cols。")

    if "Time(ms)" in df.columns:
        x = pd.to_numeric(df["Time(ms)"], errors="coerce").to_numpy() / 1000.0
        x_label = "时间 (s)"
    else:
        x = np.arange(len(df))
        x_label = "样本点"

    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    fig, axes = plt.subplots(len(plot_cols), 1, figsize=(14, 3.2 * len(plot_cols)), sharex=True)
    if len(plot_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, plot_cols):
        y = pd.to_numeric(df[col], errors="coerce").to_numpy()
        finite_mask = np.isfinite(y)
        if finite_mask.any():
            x_plot, y_plot = downsample_for_plot(x[finite_mask], y[finite_mask], max_plot_points)
            ax.plot(x_plot, y_plot, linewidth=0.9)
        else:
            ax.text(0.5, 0.5, f"{col} 全部为 NaN", transform=ax.transAxes, ha="center", va="center")
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel(x_label)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def clean_one_csv(input_path, output_path, plot_path, start_time_s, reset_time, dropna_cols, plot_cols, max_plot_points):
    df = pd.read_csv(input_path)
    original_rows = len(df)

    if "Time(ms)" not in df.columns:
        raise ValueError(f"{input_path} 缺少 Time(ms) 列，无法按时间戳清洗。")

    start_time_ms = start_time_s * 1000.0
    time_values = pd.to_numeric(df["Time(ms)"], errors="coerce")
    cleaned = df[time_values >= start_time_ms].copy()
    trimmed_rows = original_rows - len(cleaned)

    if reset_time and not cleaned.empty:
        cleaned["Time(ms)"] = pd.to_numeric(cleaned["Time(ms)"], errors="coerce") - start_time_ms

    if dropna_cols:
        existing_dropna_cols = [col for col in dropna_cols if col in cleaned.columns]
        before_dropna = len(cleaned)
        cleaned = cleaned.dropna(subset=existing_dropna_cols).reset_index(drop=True)
        dropped_nan_rows = before_dropna - len(cleaned)
    else:
        cleaned = cleaned.reset_index(drop=True)
        dropped_nan_rows = 0

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cleaned.to_csv(output_path, index=False)

    title = f"清洗后数据: {os.path.basename(input_path)} (保留 t >= {start_time_s:g}s)"
    plot_cleaned_csv(cleaned, plot_path, title, plot_cols, max_plot_points)

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "plot_path": str(plot_path),
        "original_rows": original_rows,
        "trimmed_rows": trimmed_rows,
        "dropped_nan_rows": dropped_nan_rows,
        "remaining_rows": len(cleaned),
        "start_time_s": start_time_s,
        "reset_time": reset_time,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="按起始时间清除 CSV 前段无效数据，并生成清洗后曲线图。")
    parser.add_argument("--input", required=True, help="输入 CSV 文件。")
    parser.add_argument("--output", required=True, help="清洗后 CSV 输出路径。")
    parser.add_argument("--plot", required=True, help="清洗后曲线图输出路径。")
    parser.add_argument("--start-time-s", type=float, required=True, help="保留此时间戳之后的数据，单位秒。")
    parser.add_argument("--reset-time", action="store_true", help="将保留段 Time(ms) 从 0 重新开始。默认保留原始时间戳。")
    parser.add_argument("--dropna-cols", nargs="*", default=None, help="对指定列 dropna；默认不额外删除 NaN。")
    parser.add_argument("--plot-cols", nargs="+", default=DEFAULT_PLOT_COLS, help="需要绘制的列。")
    parser.add_argument("--max-plot-points", type=int, default=5000, help="每列最多绘制点数。")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    info = clean_one_csv(
        input_path=resolve_project_path(args.input),
        output_path=resolve_project_path(args.output),
        plot_path=resolve_project_path(args.plot),
        start_time_s=args.start_time_s,
        reset_time=args.reset_time,
        dropna_cols=args.dropna_cols,
        plot_cols=args.plot_cols,
        max_plot_points=args.max_plot_points,
    )
    for key, value in info.items():
        print(f"{key}: {value}")
