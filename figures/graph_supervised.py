import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main() -> None:
    '''
    Creates graph showing comparison between different supervised network architectures, includes CutMix tests. 
    Figure 2 in the paper.
    '''
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    green, blue, grey = "#009682", "#4664AA", "#404040"
    orange, brown, purple, cyan = "#DF9B1B", "#A7822E", "#A3107C", "#079EDE"


    col = {"ResNet": blue, "ConvNeXt-v1": purple, "ConvNeXt-v2": green,
        "Swin-v2 w7": orange, "Swin-v2 w14": brown, "ViT": cyan, "EmbryoNet,\nretrained": grey}

    points = {
        "ResNet":      [(11.7, 89.5), (25.6, 89.9), (44.6, 89.8), (60.2, 89.2)],
        "ConvNeXt-v1": [(28.6, 88.5), (50.2, 89.5), (88.6, 89.2)],
        "ConvNeXt-v2": [(9.1, 89.9), (15.6, 88.3), (28.6, 88.5), (88.7, 88.9)],
        "Swin-v2 w7": [(86.9, 87.5)],
        "Swin-v2 w14":  [(27.6, 86.2), (49.0, 86.8), (86.9, 88.0)],
        "ViT":         [(86.6, 84.8)],
        "EmbryoNet,\nretrained":   [(14.0, 87.3)],
    }
    cutmix = {
        "ResNet":      [(25.6, 90.3, 89.9), (44.6, 91.4, 89.8)],
        "ConvNeXt-v1": [(50.2, 92.6, 89.5)],
        "ConvNeXt-v2": [(9.1, 91.7, 89.9)],
    }

    fig, ax = plt.subplots(figsize=(8.6, 5.3))

    for fam, pts in points.items():
        xs, ys = zip(*pts)
        if fam not in ("ViT", "EmbryoNet,\nretrained"):
            ax.plot(xs, ys, color=col[fam], lw=1.6, alpha=.3, zorder=1,
                    solid_capstyle="round")
        if fam not in ("ViT", "Swin-v2 w7", "Swin-v2 w14"):
            ax.scatter(xs, ys, s=82, color=col[fam], ec="white", lw=.8, zorder=4)
        else:
            ax.scatter(xs, ys, s=82, marker="s", color=col[fam], ec="white", lw=.8, zorder=4)

    for fam, runs in cutmix.items():
        for x, top, base in runs:
            ax.plot([x, x], [base, top], color=col[fam], ls=":", lw=1.4,
                    alpha=.75, zorder=2)
            ax.scatter(x, top, marker="*", s=230, color=col[fam], ec="white",
                    lw=.7, zorder=5)

    ax.axhline(87.1, ls="--", lw=1.2, color=grey, alpha=.55, zorder=0)
    ax.text(94.5, 87.15, "Published EmbryoNet baseline (87.1%)", ha="right",
            va="bottom", fontsize=8.5, style="italic", color=grey, alpha=.8)

    lead = dict(arrowstyle="-", color=grey, lw=.8, alpha=.55, shrinkA=2, shrinkB=4)
    ax.annotate("ConvNeXt-v1 small + CutMix\n92.6% (best overall)", (50.2, 92.6), (66, 92.6), 
                ha="center", va="center", fontsize=8.5, color=purple,
                fontweight="bold", arrowprops=lead)
    ax.annotate("ConvNeXt-v2 pico\n89.9% (best w/o CutMix)", (9.1, 89.9), (23, 92.0),
                ha="center", va="center", fontsize=8.5, color=green,
                fontweight="bold", arrowprops=lead)
    ax.annotate("ResNet50\n89.9% (best w/o CutMix)", (25.6, 89.9), (32, 91.0),
                ha="center", va="center", fontsize=8.5, color=blue,
                fontweight="bold", arrowprops=lead)
    ax.annotate("ViT-B/16\n84.8% (weakest)", (86.6, 84.8), (70, 85.55),
                ha="center", va="center", fontsize=8.5, color=cyan,
                fontweight="bold", arrowprops=lead)

    ax.set_xlabel("Parameters (M)", fontsize=8.5)
    ax.set_ylabel("Accuracy [%]", fontsize=8.5)
    ax.tick_params(axis='both', which='major', labelsize=8.5)
    ax.set_xlim(0, 96)
    ax.set_ylim(84, 93)
    ax.set_yticks(range(84, 94))
    ax.grid(alpha=.12, lw=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    order = ["EmbryoNet,\nretrained", "ResNet", "ConvNeXt-v1", "ConvNeXt-v2", "ViT", "Swin-v2 w7", "Swin-v2 w14"]
    markers = ["o", "o", "o", "o", "s", "s", "s"]
    arch = [Line2D([], [], marker=marker, ls="", mfc=col[a], mec="white", mew=.6,
                ms=8, label=a) for marker, a in zip(markers, order)]
    leg = ax.legend(handles=arch, title="Architecture", ncol=1, loc="upper right",
                    frameon=False, fontsize=8.5, title_fontsize=8.5,
                    handletextpad=.4, columnspacing=1.0)
    ax.add_artist(leg)

    enc = [
        Line2D([], [], marker="o", ls="", color=grey, mec="white", mew=.6, ms=8,
            label="standard augmentations"),
        Line2D([], [], marker="*", ls="", color=grey, mec="white", mew=.5, ms=13,
            label="+ CutMix"),
        Line2D([], [], color=grey, lw=1.6, alpha=.45, label="family (size trend)"),
        Line2D([], [], color=grey, lw=1.4, ls=":", alpha=.75,
            label="base \u2192 + CutMix"),
    ]
    ax.legend(handles=enc, loc="lower left", frameon=False, fontsize=8.5,
            handletextpad=.6, labelspacing=.5, borderpad=.3)

    fig.tight_layout()
    fig.savefig("supervised.png", dpi=220, bbox_inches="tight")


if __name__ == '__main__':
    main()