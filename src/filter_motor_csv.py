import argparse
import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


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


DATA_COLS = ["T1", "S1", "Q1", "POSITION"]
DEFAULT_FILTER_COLS = ["T1", "S1", "Q1"]


def resolve_project_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    project_dir = Path(__file__).resolve().parents[1]
    return project_dir / path


def estimate_fs_from_time_ms(df):
    if "Time(ms)" not in df.columns:
        return None
    time_ms = pd.to_numeric(df["Time(ms)"], errors="coerce").dropna().to_numpy()
    if len(time_ms) < 3:
        return None
    dt_ms = np.diff(time_ms)
    dt_ms = dt_ms[np.isfinite(dt_ms) & (dt_ms > 0)]
    if len(dt_ms) == 0:
        return None
    return 1000.0 / float(np.median(dt_ms))


def fill_nan_for_filter(x):
    x = np.asarray(x, dtype=float)
    finite_mask = np.isfinite(x)
    if finite_mask.all():
        return x
    if not finite_mask.any():
        return x
    idx = np.arange(len(x))
    filled = x.copy()
    filled[~finite_mask] = np.interp(idx[~finite_mask], idx[finite_mask], x[finite_mask])
    return filled


def butter_lowpass_zero_phase(x, fs, cutoff, order=4):
    x = fill_nan_for_filter(x)
    if len(x) < max(16, order * 6):
        return x.copy()
    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def downsample_for_plot(x, y_arrays, max_points):
    if len(x) <= max_points:
        return x, y_arrays
    step = int(np.ceil(len(x) / max_points))
    return x[::step], [y[::step] for y in y_arrays]


def plot_before_after(df_before, df_after, plot_path, filter_cols, max_plot_points=5000):
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)

    if "Time(ms)" in df_before.columns:
        x = pd.to_numeric(df_before["Time(ms)"], errors="coerce").to_numpy() / 1000.0
        x_label = "时间 (s)"
    else:
        x = np.arange(len(df_before))
        x_label = "样本点"

    plot_cols = list(filter_cols)
    if "POSITION" in df_before.columns and "POSITION" not in plot_cols:
        plot_cols.append("POSITION")

    fig, axes = plt.subplots(len(plot_cols), 1, figsize=(14, 3.2 * len(plot_cols)), sharex=True)
    if len(plot_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, plot_cols):
        before = pd.to_numeric(df_before[col], errors="coerce").to_numpy()
        after = pd.to_numeric(df_after[col], errors="coerce").to_numpy()
        x_plot, (before_plot, after_plot) = downsample_for_plot(x, [before, after], max_plot_points)

        ax.plot(x_plot, before_plot, label="滤波前", alpha=0.65, linewidth=0.8)
        if col in filter_cols:
            ax.plot(x_plot, after_plot, label="滤波后", alpha=0.9, linewidth=1.0)
        else:
            ax.plot(x_plot, after_plot, label="未滤波保留", alpha=0.9, linewidth=1.0, linestyle="--")
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel(x_label)
    fig.suptitle(os.path.basename(plot_path).replace(".png", ""))
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def filter_one_csv(input_path, output_path, plot_path, fs, cutoff, order, filter_cols, auto_fs, max_plot_points):
    df = pd.read_csv(input_path)
    missing = [col for col in DATA_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"{input_path} 缺少列: {missing}")

    current_fs = estimate_fs_from_time_ms(df) if auto_fs else None
    if current_fs is None:
        current_fs = fs

    if cutoff >= current_fs / 2:
        raise ValueError(f"cutoff={cutoff} 必须小于 Nyquist 频率 fs/2={current_fs / 2}")

    out = df.copy()
    for col in filter_cols:
        out[col] = butter_lowpass_zero_phase(df[col].to_numpy(), current_fs, cutoff, order=order)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out.to_csv(output_path, index=False)
    plot_before_after(df, out, plot_path, filter_cols, max_plot_points=max_plot_points)
    return current_fs


def batch_filter(input_dirs, output_dir, plot_dir, fs, cutoff, order, filter_cols, auto_fs, max_plot_points):
    output_dir = resolve_project_path(output_dir)
    plot_dir = resolve_project_path(plot_dir)

    csv_files = []
    roots = []
    for input_dir in input_dirs:
        root = resolve_project_path(input_dir)
        files = sorted(glob.glob(str(root / "**" / "*.csv"), recursive=True))
        csv_files.extend(files)
        roots.extend([root] * len(files))

    if not csv_files:
        raise FileNotFoundError(f"没有找到 CSV: {input_dirs}")

    for idx, (path, root) in enumerate(zip(csv_files, roots), start=1):
        path = Path(path)
        rel = path.relative_to(root)
        root_name = root.name
        save_path = output_dir / root_name / rel
        plot_path = (plot_dir / root_name / rel).with_suffix(".png")
        used_fs = filter_one_csv(
            path, save_path, plot_path, fs, cutoff, order, filter_cols, auto_fs, max_plot_points
        )
        print(f"[{idx}/{len(csv_files)}] saved_csv={save_path} saved_plot={plot_path} fs={used_fs:.3f}")


def parse_args():
    parser = argparse.ArgumentParser(description="离线 CSV 零相位低通滤波，并生成滤波前后对比图。")
    parser.add_argument(
        "--input-dirs",
        nargs="+",
        default=["src/data/csv数据", "src/data/csv负载"],
        help="输入 CSV 目录，可传多个。默认处理 csv数据 和 csv负载。",
    )
    parser.add_argument("--output-dir", default="src/data/csv滤波后", help="滤波后 CSV 输出目录。")
    parser.add_argument("--plot-dir", default="src/data/csv滤波对比图", help="滤波前后对比图输出目录。")
    parser.add_argument("--fs", type=float, default=1000.0, help="采样频率 Hz。")
    parser.add_argument("--cutoff", type=float, default=30.0, help="低通截止频率 Hz。")
    parser.add_argument("--order", type=int, default=4, help="Butterworth 滤波器阶数。")
    parser.add_argument("--filter-cols", nargs="+", default=DEFAULT_FILTER_COLS, help="需要滤波的列。默认 T1 S1 Q1。")
    parser.add_argument("--no-auto-fs", action="store_true", help="不根据 Time(ms) 自动估计采样频率。")
    parser.add_argument("--max-plot-points", type=int, default=5000, help="每张图最多绘制点数，避免大 CSV 出图太慢。")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    batch_filter(
        input_dirs=args.input_dirs,
        output_dir=args.output_dir,
        plot_dir=args.plot_dir,
        fs=args.fs,
        cutoff=args.cutoff,
        order=args.order,
        filter_cols=args.filter_cols,
        auto_fs=not args.no_auto_fs,
        max_plot_points=args.max_plot_points,
    )
