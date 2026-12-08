import os
import random
import matplotlib as mpl
import matplotlib.pyplot as plt
import cv2 as cv


def main() -> None:
    '''
    Creates figure with a 3x10 layout, showing 3 different embryos from the 10 different classes of the EmbryoNet dataset. 
    Figure 1b in the paper.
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

    random.seed(0)
    test_data_root = 'assets_embryonet'

    fig, axes = plt.subplots(3, 10, figsize=(20, 6))

    phenotypes_list = ['NORMAL', 'DEAD', 'UNKNOWN', 'BMP', 'FGF', 'NODAL', 'PCP', 'SHH', 'WNT', 'RA']

    for i, phenotype in enumerate(phenotypes_list):
        if phenotype.startswith('.'):
            continue
        
        phenotype_str = phenotype
        if phenotype in ['NODAL', 'SHH', 'WNT']:
            phenotype_str = phenotype_str.capitalize()
        if phenotype in ['BMP', 'FGF', 'NODAL', 'PCP', 'SHH', 'WNT']:
            phenotype_str = f'-{phenotype_str}'
        elif phenotype == 'RA':
            phenotype_str = f'+{phenotype_str}'

        axes[0, i].set_title(phenotype_str, fontsize=14)

        images = os.listdir(os.path.join(test_data_root, phenotype))
        selected_imgs = random.sample(images, 3)

        for j, img_path in enumerate(selected_imgs):
            axes[j, i].axis('off')
            img = cv.imread(os.path.join(test_data_root, phenotype, img_path))
            axes[j, i] = axes[j, i].imshow(img)

    plt.axis('off')

    fig.savefig(f'figure_dataset.svg', bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()