"""Recreate research figures from saved predictions and epoch histories."""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from PIL import Image, ImageOps
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


blue = "#075985"
teal = "#007765"
red = "#b04417"
ink = "#192f41"
gray = "#5c6e7c"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.labelcolor": ink,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9eaeb9",
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.grid": True,
        "grid.color": "#dce4e9",
        "axes.axisbelow": True,
        "grid.linewidth": 0.65,
        "lines.linewidth": 2.1,
        "legend.frameon": False,
        "axes.formatter.useoffset": False,
    }
)


def save(fig, name):
    fig.savefig(
        figdir / (name + ".png"), dpi=245, bbox_inches="tight", pad_inches=0.05, facecolor="white"
    )
    plt.close(fig)


def decimal(ax, axes="y", n=2):
    for axis in axes:
        getattr(ax, axis + "axis").set_major_formatter(
            FuncFormatter(lambda x, pos: f"{x:.{n}f}".replace(".", ","))
        )


def pipeline():
    fig, ax = plt.subplots(figsize=(8, 4.25))
    ax.axis("off")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 4.25)

    def box(x, y, w, h, top, bot, col):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=col + "0C",
                edgecolor=col,
                linewidth=1.1,
            )
        )
        ax.text(
            x + w / 2,
            y + h * 0.68,
            top,
            ha="center",
            va="center",
            weight="bold",
            color=col,
            fontsize=10.4,
        )
        ax.text(x + w / 2, y + h * 0.28, bot, ha="center", va="center", color=ink, fontsize=9.7)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": gray, "lw": 1.5})

    box(2.56, 3.55, 2.88, 0.62, "Одна рентгенограмма", "общая группа и метка", ink)
    for x, c, l1, l2, l3, l4 in [
        (
            2,
            teal,
            "Яркость пикселей",
            "128 × 128 → 16 384",
            "PCA на обучающей части",
            "169 компонент при 95 %",
        ),
        (
            6,
            blue,
            "Предобученная EfficientNet-B2",
            "224 × 224 × 3 → 7 × 7 × 1 408",
            "Глобальное усреднение",
            "1 408 признаков",
        ),
    ]:
        arrow((4, 3.55), (x, 3.18))
        box(x - 1.83, 2.43, 3.66, 0.72, l1, l2, c)
        arrow((x, 2.43), (x, 2.11))
        box(x - 1.83, 1.35, 3.66, 0.72, l3, l4, c)
        arrow((x, 1.35), (x, 1.05))
    ax.plot([0.7, 7.3], [1.02, 1.02], color=gray, lw=1.2)
    for x, t, b in [
        (1.31, "Линейная модель", "один логит"),
        (4, "MLP", "128 → 128 → 1"),
        (6.69, "TabM", "8 ветвей → среднее"),
    ]:
        arrow((x, 1.02), (x, 0.77))
        box(x - 1.21, 0.03, 2.42, 0.71, t, b, ink)
    save(fig, "architecture")


def inputs():
    with (root / "data/splits.csv").open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["split"] == "train"]
    r = min(rows, key=lambda a: abs(float(a["width"]) / float(a["height"]) - 1.44))
    with zipfile.ZipFile(root / "sources/pediatric-pneumonia-chest-xray.zip") as z:
        im = Image.open(io.BytesIO(z.read(r["path"]))).convert("L")
    fig, axs = plt.subplots(1, 3, figsize=(8, 3), layout="constrained")
    for a, img, l in zip(
        axs,
        [
            im,
            im.resize((224, 224), Image.Resampling.BILINEAR),
            ImageOps.pad(im, (224, 224), Image.Resampling.BILINEAR),
        ],
        ["Исходный кадр", "Растяжение", "Сохранение пропорций"],
    ):
        a.imshow(img, cmap="gray", vmin=0, vmax=255)
        a.set_title(l, fontsize=10.8)
        a.axis("off")
    save(fig, "geometry")
    curve = np.load(dest / "variance.npy")
    fig, ax = plt.subplots(figsize=(7.85, 2.75), layout="constrained")
    ax.plot(np.arange(1, 1001), curve[:1000] * 100, color=blue)
    ax.set_xscale("log")
    ax.set_ylim(0, 103)
    ax.set_xticks([1, 5, 10, 30, 64, 169, 400, 794], labels=[1, 5, 10, 30, 64, 169, 400, 794])
    for n in [64, 169, 794]:
        s = curve[n - 1] * 100
        ax.vlines(n, 0, s, lw=0.9, ls="--", color=teal)
        ax.scatter([n], [s], s=30, c=teal)
        ax.annotate(
            f"{s:.1f} %".replace(".", ","),
            (n, s),
            xytext=(-9, -20),
            textcoords="offset points",
            ha="right",
            color=teal,
            weight="bold",
        )
    ax.set_ylabel("Доля дисперсии, %")
    ax.set_xlabel("Число компонент, логарифмическая шкала")
    save(fig, "variance")
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.25), layout="constrained")
    for key, c, l in [("NORMAL", blue, "NORMAL"), ("PNEUMONIA", red, "PNEUMONIA")]:
        subset = [r for r in rows if r["label"] == key]
        for ax, vals, lab in [
            (axs[0], [int(r["width"]) for r in subset], "Ширина, пиксели"),
            (
                axs[1],
                [int(r["width"]) / int(r["height"]) for r in subset],
                "Отношение ширины к высоте",
            ),
        ]:
            ax.step(sorted(vals), np.arange(1, len(vals) + 1) / len(vals), color=c, label=l)
            ax.set_xlabel(lab)
            decimal(ax)
    axs[0].set_ylabel("Накопленная доля")
    axs[0].legend(loc="lower right", fontsize=9)
    decimal(axs[1], "x", 1)
    save(fig, "shift")


def colab():
    fig, axs = plt.subplots(1, 2, figsize=(8.1, 3.05), layout="constrained")
    g = read(dest / "colab/googlenet.json")["epochs"]
    r = read(dest / "colab/history.json")
    axs[0].plot(range(1, 11), [a["loss"] for a in g], color=blue, marker="o", ms=4)
    axs[0].set_title("GoogLeNet · обучение", fontsize=11.2)
    axs[0].set_ylabel("Взвешенная кросс-энтропия")
    for j in range(1, 6):
        vals = [a["auc"] for a in r if a["fold"] == j]
        axs[1].plot(
            range(1, 31),
            vals,
            color=teal if j == 3 else "#8699ae",
            alpha=1 if j == 3 else 0.54,
            lw=1.65 if j == 3 else 1,
        )
    axs[1].set_ylim(min(a["auc"] for a in r) - 0.001, 1.001)
    axs[1].scatter([21], [max(a["auc"] for a in r)], c=red, zorder=5)
    axs[1].set_title("ResNet-50 · валидация", fontsize=11.2)
    axs[1].set_ylabel("ROC-AUC")
    for i, ax in enumerate(axs):
        decimal(ax, n=3 if i else 2)
        ax.set_xlabel("Эпоха")
    save(fig, "kaggle")


def training(feature, name):
    fig, axs = plt.subplots(1, 2, figsize=(8.15, 3.65), layout="constrained")
    for k, c in [("MLP", blue), ("TabM", red)]:
        for i, (m, l) in enumerate([("check_loss", "Кросс-энтропия"), ("check_auc", "ROC-AUC")]):
            a = axs[i]
            xx = np.arange(1, 16)
            data = np.array(
                [
                    [
                        h[m]
                        for h in read(dest / f"{feature}-{k}-Adam-0.001-0.2-{seed}-refit.json")[
                            "history"
                        ]
                    ]
                    for seed in [17, 42, 71]
                ]
            )
            a.fill_between(xx, data.min(0), data.max(0), color=c, alpha=0.15, lw=0)
            a.plot(xx, data.mean(0), color=c, label=k, ls="-" if k == "MLP" else "--")
            a.set_title(l, fontsize=11.5)
            a.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
            a.set_xlabel("Эпоха")
            decimal(a, n=3 if i else 2)
    axs[0].legend(fontsize=9.8)
    save(fig, name)


def results():
    s = read(dest / "study.json")
    z = np.load(dest / "test_scores.npz")
    y = z["y"]
    k = s["winner"]
    pairs = [
        ("H1", "V2-B2 − B2"),
        ("H2", "Поля − растяжение"),
        ("pca_H3", "TabM − MLP на PCA"),
        ("b2_H3", "TabM − MLP на B2"),
        ("interaction", "Разность эффектов¹"),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.45), layout="constrained")
    for i, (ax, m) in enumerate(zip(axs, ["auc", "f2"])):
        ax.axvline(0, color=gray, ls="--", lw=1)
        ax.set_title("Δ ROC-AUC" if not i else "Δ F₂", fontsize=11)
        for j, (key, label) in enumerate(pairs):
            val = s["intervals"][key]
            lo, hi = val["ci"][m]
            pt = val["delta"][m]
            c = teal if key == "pca_H3" else blue
            ax.plot([lo, hi], [j, j], marker="|", ms=8, c=c, lw=1.45)
            ax.scatter([pt], [j], color=c, s=29, zorder=3)
        ax.set_yticks(range(len(pairs)), [a[1] for a in pairs] if i == 0 else [""] * len(pairs))
        ax.set_ylim(4.5, -0.5)
        ax.locator_params(axis="x", nbins=4)
        decimal(ax, "x", 3)
        ax.tick_params(labelsize=9.2)
    save(fig, "effects")
    fig, axs = plt.subplots(1, 2, figsize=(8.1, 3.5), layout="constrained")
    for key, c, l in [
        (k, teal, "Выбор сервиса"),
        ("pca-MLP-Adam-0.001-0.2-42", blue, "MLP на PCA"),
        ("pca-TabM-Adam-0.001-0.2-42", red, "TabM на PCA"),
    ]:
        if key == k and l != "Выбор сервиса":
            continue
        fpr, tpr, _ = roc_curve(y, z[key])
        prec, rec, _ = precision_recall_curve(y, z[key])
        axs[0].plot(fpr, tpr, c=c, label=l, lw=1.55)
        axs[1].plot(rec, prec, c=c, lw=1.55)
    m = s["records"][k]["test"]
    axs[0].scatter([1 - m["specificity"]], [m["recall"]], c=ink, s=26, zorder=5)
    axs[1].scatter([m["recall"]], [m["precision"]], c=ink, s=26, zorder=5)
    axs[0].plot([0, 1], [0, 1], color=gray, lw=0.8, ls="--")
    axs[1].axhline(y.mean(), color=gray, lw=0.9, ls="--")
    axs[0].set(xlabel="Доля ложных тревог", ylabel="Чувствительность", title="ROC")
    axs[1].set(
        xlabel="Чувствительность", ylabel="Точность положительного ответа", title="Precision–Recall"
    )
    for a in axs:
        a.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.04))
        decimal(a, "xy", 1)
    axs[0].legend(loc="lower right", fontsize=8.5)
    save(fig, "roc")
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for lab, c, l in [(False, blue, "NORMAL"), (True, red, "PNEUMONIA")]:
        axs[0].hist(z[k][y == lab], bins=np.linspace(0, 1, 16), color=c, alpha=0.72, label=l)
    axs[0].axvline(s["records"][k]["threshold"], c=ink, ls="--", lw=1.5)
    axs[0].set(xlabel="Оценка модели", ylabel="Число снимков")
    axs[0].legend(fontsize=8, loc="upper center")
    decimal(axs[0], "x", 1)
    a = axs[1]
    t, p = calibration_curve(y, z[k], n_bins=8, strategy="quantile")
    a.plot([0, 1], [0, 1], color=gray, lw=0.95, ls="--")
    a.plot(p, t, marker="o", ms=4, color=teal, lw=1.5)
    a.set(
        xlabel="Средняя оценка в группе",
        ylabel="Доля PNEUMONIA",
        xlim=(-0.025, 1.025),
        ylim=(-0.025, 1.025),
    )
    decimal(a, "xy", 1)
    save(fig, "calibration")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ["root", "dest", "figdir"]:
        parser.add_argument(n, type=Path)
    p = parser.parse_args()
    root, dest, figdir = p.root, p.dest, p.figdir
    figdir.mkdir(parents=True, exist_ok=True)
    inputs()
    pipeline()
    colab()
    training("pca", "pca_curves")
    if (dest / "b2-runs.json").exists():
        training("b2", "b2_curves")
    if (dest / "study.json").exists():
        results()
