import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    '''
    Creates a line chart comparing performance for label-efficient classification of pre-trained self-supervised networks and supervised networks. 
    Figure 5 in the paper.
    '''
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    supervised = np.array([45.7, 61.5, 72.2, 84.6, 88.0])
    supervised_pretrained = np.array([27.1, 57.0, 75.4, 84.5, 88.6])
    ssl_in1k = np.array([58.8, 71.5, 77.7, 82.2, 85.2])
    ssl_embryonet = np.array([70.2, 77.4, 81.7, 88.0, 88.7])
    ssl_in1k_embryonet = np.array([66.8, 77.1, 80.4, 84.9, 88.9])

    supervised_std = np.array([6.6, 8.6, 4.9, 2.6, 0.9])
    supervised_pretrained_std = np.array([5.2, 15.9, 4.5, 3.1, 1.0])
    ssl_in1k_std = np.array([3.0, 3.6, 1.9, 1.9, 2.3])
    ssl_embryonet_std = np.array([1.2, 0.6, 0.4, 0.3, 0.4])
    ssl_in1k_embryonet_std = np.array([1.3, 1.8, 0.4, 0.5, 0.9])

    label_fractions = np.array(['5%\n~168   ', '10%\n\n~337   ', '20%\n~674 embryos', '50%\n~1684 embryos', '100%\n~3368 embryos'])

    accuracies = [supervised, supervised_pretrained, ssl_in1k, ssl_in1k_embryonet, ssl_embryonet]
    stds = [supervised_std, supervised_pretrained_std, ssl_in1k_std, ssl_in1k_embryonet_std, ssl_embryonet_std]

    labels = ['supervised, no pretraining', 'supervised, ImageNet-1k pretraining', 'SwAV, ImageNet-1k pretraining', 'SwAV, ImageNet-1k + EmbryoNet pretraining', 'SwAV, EmbryoNet pretraining']

    fig, ax = plt.subplots(figsize=(9, 4))

    colors = ["#404040", "#A7822E", "#4664AA", "#A3107C", "#009682"]
    offsets = [0.01, 0.005, 0.0, -0.005, -0.01]
    xticks = np.array([0.05, 0.1, 0.2, 0.5, 1.0])
    markers = ['.', '.', '.', '.', '.']

    for i, (offset, accuracy, std, label) in enumerate(zip(offsets, accuracies, stds, labels)):
        if i <=1:
            ax.plot(xticks + offset, accuracy, marker=markers[i], markersize=3, linewidth=1.5, linestyle = '--', label=label, color = colors[i])
        elif i == 4:
            ax.plot(xticks + offset, accuracy, marker=markers[i], markersize=3, linewidth=2, label=label, color = colors[i])
        else:
            ax.plot(xticks + offset, accuracy, marker=markers[i], markersize=3, linewidth=1.5, label=label, color = colors[i])
        ax.errorbar(xticks + offset, accuracy, yerr=std, fmt='none', ecolor=colors[i], elinewidth=0.9, capsize=1.5, capthick=0.9)
        ax.spines[['top', 'right']].set_visible(False)

    ax.set_xticks(xticks, labels=label_fractions)

    ax.set_xlabel('Fraction of labeled EmbryoNet data', fontsize=10)
    ax.set_ylabel('Accuracy [%]', fontsize=10)
    ax.tick_params(axis='both', which='major', labelsize=10)
    ax.set_xlim(0, 1.05)

    ax.set_ylim(0, 100)
    handles, legend_labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], legend_labels[::-1], loc='lower right', frameon=False, fontsize=10, handletextpad=.6, labelspacing=.5, borderpad=.3)
    ax.grid(axis='y', alpha=.12, lw=.7)
    fig.tight_layout()
    plt.savefig('label_fractions_figure.png', dpi=300)
    plt.show()


if __name__ == '__main__':
    main()