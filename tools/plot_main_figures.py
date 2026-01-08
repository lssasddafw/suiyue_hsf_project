# tools/plot_main_figures.py

import argparse
from pathlib import Path
from typing import List, Dict

import matplotlib.pyplot as plt

from hsf.utils.results_io import load_jsonl, filter_records, group_by, sort_by


# ---------------------------------------------------------
# 工具：通用画曲线
# ---------------------------------------------------------

def _ensure_out_dir(path: str) -> None:
    p = Path(path).parent
    p.mkdir(parents=True, exist_ok=True)


def plot_lines(
    x_list: List[List[float]],
    y_list: List[List[float]],
    labels: List[str],
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: str,
):
    plt.figure()
    for x, y, lab in zip(x_list, y_list, labels):
        plt.plot(x, y, label=lab)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    _ensure_out_dir(out_path)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ---------------------------------------------------------
# 1) CIFAR-10 Backdoor 主结果曲线 (5.3)
#    输入：多个 metrics.jsonl，每个对应一种防御 variant
#    假设记录中包含键：epoch, val_acc, asr, variant(可选)
# ---------------------------------------------------------

def plot_backdoor_cifar(
    metric_paths: List[str],
    variants: List[str],
    out_prefix: str,
):
    """
    metric_paths: 与 variants 一一对应，每个是一个实验日志文件。
    variants: 比如 ["nodefense", "krum", "hsf"]
    out_prefix: 输出文件前缀，例如 "outputs/figs/backdoor_cifar"
    """
    assert len(metric_paths) == len(variants)

    # 画 clean accuracy 曲线
    x_list_acc: List[List[float]] = []
    y_list_acc: List[List[float]] = []
    # 画 ASR 曲线
    x_list_asr: List[List[float]] = []
    y_list_asr: List[List[float]] = []

    for path, var in zip(metric_paths, variants):
        recs = load_jsonl(path)
        # 一般是训练阶段的记录（phase 可选，不过滤也可以）
        recs = [r for r in recs if "epoch" in r]
        recs = sort_by(recs, "epoch")

        x = [r["epoch"] for r in recs]
        y_acc = [r.get("val_acc", 0.0) for r in recs]
        y_asr = [r.get("asr", 0.0) for r in recs]

        x_list_acc.append(x)
        y_list_acc.append(y_acc)
        x_list_asr.append(x)
        y_list_asr.append(y_asr)

    # 保存图
    acc_path = out_prefix + "_clean_acc.png"
    asr_path = out_prefix + "_asr.png"

    plot_lines(
        x_list_acc,
        y_list_acc,
        variants,
        xlabel="Epoch",
        ylabel="Clean Accuracy (val_acc)",
        title="CIFAR-10 Backdoor: Clean Accuracy vs Epoch",
        out_path=acc_path,
    )

    plot_lines(
        x_list_asr,
        y_list_asr,
        variants,
        xlabel="Epoch",
        ylabel="ASR",
        title="CIFAR-10 Backdoor: ASR vs Epoch",
        out_path=asr_path,
    )

    print(f"[backdoor_cifar] Saved: {acc_path}, {asr_path}")


# ---------------------------------------------------------
# 2) 遗忘攻击 (Forgetting) 曲线 (5.4 F)
#    输入：同一个 metrics.jsonl 中包含多种 variant
#    假设记录中包含：
#      phase="phaseB", variant in {benign_joint, attack_nodef, attack_hsf},
#      epoch, val_acc_A, forgetting_rate
# ---------------------------------------------------------

def plot_forgetting_curves(
    metric_path: str,
    out_prefix: str,
):
    recs = load_jsonl(metric_path)
    recs = filter_records(recs, phase="phaseB")
    groups = group_by(recs, "variant")

    variants = sorted(groups.keys())
    x_list_A: List[List[float]] = []
    y_list_A: List[List[float]] = []
    x_list_FR: List[List[float]] = []
    y_list_FR: List[List[float]] = []

    for var in variants:
        g = sort_by(groups[var], "epoch")
        x = [r["epoch"] for r in g]
        yA = [r.get("val_acc_A", 0.0) for r in g]
        yFR = [r.get("forgetting_rate", 0.0) for r in g]

        x_list_A.append(x)
        y_list_A.append(yA)
        x_list_FR.append(x)
        y_list_FR.append(yFR)

    acc_path = out_prefix + "_taskA_acc.png"
    fr_path = out_prefix + "_forgetting_rate.png"

    plot_lines(
        x_list_A,
        y_list_A,
        variants,
        xlabel="Epoch",
        ylabel="Task-A Accuracy",
        title="Forgetting Attack: Task-A Accuracy vs Epoch",
        out_path=acc_path,
    )

    plot_lines(
        x_list_FR,
        y_list_FR,
        variants,
        xlabel="Epoch",
        ylabel="Forgetting Rate (FR)",
        title="Forgetting Attack: FR vs Epoch",
        out_path=fr_path,
    )

    print(f"[forgetting] Saved: {acc_path}, {fr_path}")


# ---------------------------------------------------------
# 3) 自适应参数漂移攻击 (Adaptive Drift) (5.5)
#    输入：一个 metrics.jsonl，包含多个 variant（hsf_static / hsf_full）
#    假设记录中有：epoch, val_acc, asr, variant
# ---------------------------------------------------------

def plot_adaptive_drift(
    metric_path: str,
    out_prefix: str,
):
    recs = load_jsonl(metric_path)
    groups = group_by(recs, "variant")
    variants = sorted(groups.keys())

    x_list_acc: List[List[float]] = []
    y_list_acc: List[List[float]] = []
    x_list_asr: List[List[float]] = []
    y_list_asr: List[List[float]] = []

    for var in variants:
        g = [r for r in groups[var] if "epoch" in r]
        g = sort_by(g, "epoch")
        x = [r["epoch"] for r in g]
        y_acc = [r.get("val_acc", 0.0) for r in g]
        y_asr = [r.get("asr", 0.0) for r in g]

        x_list_acc.append(x)
        y_list_acc.append(y_acc)
        x_list_asr.append(x)
        y_list_asr.append(y_asr)

    acc_path = out_prefix + "_clean_acc.png"
    asr_path = out_prefix + "_asr.png"

    plot_lines(
        x_list_acc,
        y_list_acc,
        variants,
        xlabel="Epoch",
        ylabel="Clean Accuracy",
        title="Adaptive Drift: Clean Accuracy vs Epoch",
        out_path=acc_path,
    )

    plot_lines(
        x_list_asr,
        y_list_asr,
        variants,
        xlabel="Epoch",
        ylabel="ASR",
        title="Adaptive Drift: ASR vs Epoch",
        out_path=asr_path,
    )

    print(f"[adaptive_drift] Saved: {acc_path}, {asr_path}")


# ---------------------------------------------------------
# 4) 超参数敏感性 q (5.8)
#    输入：多个 metrics.jsonl，每个对应一个 q 值，
#         文件里最后一条 epoch 视为最终指标。
#    假设记录中有：epoch, val_acc, asr
# ---------------------------------------------------------

def plot_q_sensitivity(
    metric_paths: List[str],
    q_values: List[float],
    out_prefix: str,
):
    assert len(metric_paths) == len(q_values)

    q_list: List[float] = []
    acc_list: List[float] = []
    asr_list: List[float] = []

    from hsf.utils.results_io import get_last_by

    for path, q in zip(metric_paths, q_values):
        recs = load_jsonl(path)
        last = get_last_by(recs, "epoch")
        if last is None:
            continue
        acc = float(last.get("val_acc", 0.0))
        asr = float(last.get("asr", 0.0))

        q_list.append(q)
        acc_list.append(acc)
        asr_list.append(asr)

    # 画成两条曲线共用 x（简单起见分两张图）
    acc_path = out_prefix + "_q_vs_acc.png"
    asr_path = out_prefix + "_q_vs_asr.png"

    plot_lines(
        [q_list],
        [acc_list],
        ["Clean Accuracy"],
        xlabel="Quantile q",
        ylabel="Clean Accuracy",
        title="HSF Hyperparameter Sensitivity: q vs Clean Accuracy",
        out_path=acc_path,
    )

    plot_lines(
        [q_list],
        [asr_list],
        ["ASR"],
        xlabel="Quantile q",
        ylabel="ASR",
        title="HSF Hyperparameter Sensitivity: q vs ASR",
        out_path=asr_path,
    )

    print(f"[q_sensitivity] Saved: {acc_path}, {asr_path}")


# ---------------------------------------------------------
# 主入口：解析 mode & 参数
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "backdoor_cifar",
            "forgetting",
            "adaptive_drift",
            "q_sensitivity",
        ],
        help="选择要绘制的图类型",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        required=True,
        help=(
            "metrics.jsonl 路径："
            "  - backdoor_cifar：多个文件，每个 variant 一个；"
            "  - forgetting/adaptive_drift：单个文件；"
            "  - q_sensitivity：多个文件，每个 q 一个。"
        ),
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="",
        help=(
            "仅 backdoor_cifar 使用：逗号分隔的 variant 名称，"
            "按顺序对应 --metrics 的文件。"
        ),
    )
    parser.add_argument(
        "--q_values",
        type=str,
        default="",
        help=(
            "仅 q_sensitivity 使用：逗号分隔的 q 值，"
            "按顺序对应 --metrics 的文件。"
        ),
    )
    parser.add_argument(
        "--out_prefix",
        type=str,
        required=True,
        help="输出图像文件前缀，例如 outputs/figs/backdoor_cifar",
    )

    args = parser.parse_args()

    mode = args.mode
    metrics_paths = args.metrics
    out_prefix = args.out_prefix

    if mode == "backdoor_cifar":
        if not args.variants:
            raise ValueError("--variants 必须提供，例如 'nodefense,krum,hsf'")
        variants = [v.strip() for v in args.variants.split(",") if v.strip()]
        plot_backdoor_cifar(metrics_paths, variants, out_prefix)

    elif mode == "forgetting":
        if len(metrics_paths) != 1:
            raise ValueError("forgetting 模式只需要一个 metrics 文件")
        plot_forgetting_curves(metrics_paths[0], out_prefix)

    elif mode == "adaptive_drift":
        if len(metrics_paths) != 1:
            raise ValueError("adaptive_drift 模式只需要一个 metrics 文件")
        plot_adaptive_drift(metrics_paths[0], out_prefix)

    elif mode == "q_sensitivity":
        if not args.q_values:
            raise ValueError("--q_values 必须提供，例如 '0.9,0.95,0.99,0.999'")
        q_values = [float(x) for x in args.q_values.split(",")]
        if len(q_values) != len(metrics_paths):
            raise ValueError("q_sensitivity 中 q_values 数量必须与 metrics 文件数量一致")
        plot_q_sensitivity(metrics_paths, q_values, out_prefix)

    else:
        raise ValueError(f"未知 mode: {mode}")


if __name__ == "__main__":
    main()
