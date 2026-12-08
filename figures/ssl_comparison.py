import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    '''
    Creates a bar chart comparing performance of self-supervised algorithms. Figure 3 in the paper.
    '''
    mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial"],
    "font.size": 7,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 300,
    })

    evaluations = ['k-NN 20', 'linear probing', 'non-linear probing\n(MLP head)']

    embryonet = np.array([82.1, 76.5, 88.3])
    simclr_rn50 = np.array([72.1, 80.8, 82.8])
    mocov2_rn50 = np.array([73.8, 81.9, 83.8])
    byol_rn50 = np.array([70.0, 77.7, 81.8])
    barlow_rn50 = np.array([64.0, 74.8, 76.4])
    swav_rn50 = np.array([71.3, 82.7, 85.1])
    dino_rn50 = np.array([44.7, 43.1, 51.6])

    accuracies_rn50 = [embryonet, simclr_rn50, mocov2_rn50, byol_rn50, barlow_rn50, swav_rn50, dino_rn50]

    simclr_cn = np.array([73.0, 79.6, 81.2])
    mocov2_cn = np.array([71.1, 75.0, 78.1])
    byol_cn = np.array([74.0, 80.0, 80.7])
    barlow_cn = np.array([61.6, 59.8, 69.4])
    swav_cn = np.array([57.4, 63.9, 69.5])
    dino_cn = np.array([39.8, 34.4, 41.1])

    accuracies_cn = [embryonet, simclr_cn, mocov2_cn, byol_cn, barlow_cn, swav_cn, dino_cn]

    labels = ['EmbryoNet\n(supervised)', 'SimCLR', 'MoCov2', 'BYOL', 'Barlow Twins', 'SwAV', 'DINO']

    x = np.arange(len(evaluations))
    width = 0.1

    multipliers = [-3, -2, -1, 0, 1, 2, 3]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.subplots_adjust(wspace=0.15)
    palette = ["#404040", "#23A1E0", "#A3107C", "#4664AA", "#A7822E", "#009682", "#A22223"]

    for accuracy, label, multiplier in zip(accuracies_rn50, labels, multipliers):
        offset = width * multiplier
        rects = ax1.bar(x + offset, accuracy, width, label=label, color=palette[multiplier+3])
        ax1.spines[['top', 'right']].set_visible(False)

    for accuracy, label, multiplier in zip(accuracies_cn, labels, multipliers):
        offset = width * multiplier
        rects = ax2.bar(x + offset, accuracy, width, color=palette[multiplier+3])
        ax2.spines[['top', 'right']].set_visible(False)


    ax1.set_ylabel('Accuracy [%]', fontsize=8.5)
    ax1.set_xlabel('ResNet50', fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels=evaluations, fontsize=8.5)
    ax1.tick_params(axis='y', which='major', labelsize=8.5)
    ax2.set_xlabel('ConvNeXt-v2 pico', fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels=evaluations, fontsize=8.5)
    ax2.tick_params(axis='y', which='major', labelsize=8.5)
    fig.legend(loc='outside upper right', bbox_to_anchor=(1, 1), frameon=False, fontsize=8.5, handletextpad=.6, labelspacing=.5, borderpad=.3)
    ax1.grid(axis='y', alpha=.12, lw=.7)
    ax2.grid(axis='y', alpha=.12, lw=.7)
    fig.subplots_adjust(right=0.87)
    plt.savefig('ssl_comparison_bar_chart.png', dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()