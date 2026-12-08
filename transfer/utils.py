import os
import tifffile
import cv2 as cv
import numpy as np
import umap
import matplotlib as mpl
import matplotlib.pyplot as plt
from torch.utils.data import Dataset


class TransferDataset(Dataset):
    '''
    Custom dataset class for the transfer dataset.
    '''
    def __init__(self, images: list[np.ndarray], labels: list[int], transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform 

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label
    

def _get_image(img_path: str) -> tuple[np.ndarray, int]:
    '''
    Reads tif image from the given img_path, finds the sharpest slice of the image, finds and crops the embryo, and returns the cropped image and its label.
    
    args:
        img_path: str, path to the tif image
        
    returns:
        crop: np.ndarray, the cropped image
        label: int, the label of the image
    '''
    img_name = img_path.split('/')[-1]
    if img_name.startswith('Coa'):
        img_stack = tifffile.imread(img_path)
        label = 1
    elif img_name.startswith('Ok'):
        img_stack = tifffile.imread(img_path)
        label = 0
    else:
        raise ValueError(f'Unknown image name: {img_name}')

    sharpness_list = []
    for i in range(img_stack.shape[0]):
        sharpness = cv.Laplacian(img_stack[i], cv.CV_64F).var()
        sharpness_list.append(sharpness)
    sharpest_idx = np.argmax(sharpness_list)
    sharpest_img = img_stack[sharpest_idx]

    img_uint8 = cv.normalize(sharpest_img, None, 0, 255, cv.NORM_MINMAX, dtype=cv.CV_8U)
    circles = cv.HoughCircles(img_uint8, cv.HOUGH_GRADIENT, 1, 5000,
    param1=100, param2=5, minRadius=100, maxRadius=150)
    assert circles is not None, f'No circle detected for image: {img_path}'       
    circles = np.around(circles).astype(int)
    for i in circles[0, :]:
        center = (i[0], i[1])
        radius = i[2]

    img_height, img_width = img_uint8.shape
    left_bound = max(center[0] - radius, 0)
    right_bound = min(center[0] + radius, img_width)
    top_bound = max(center[1] - radius, 0)
    bottom_bound = min(center[1] + radius, img_height)
    crop = img_uint8[top_bound:bottom_bound, left_bound:right_bound]
    crop = cv.resize(crop, (224, 224))
    crop = cv.cvtColor(crop, cv.COLOR_GRAY2RGB)

    with open('falsely_cropped_imgs.txt', 'r') as f:
        falsely_cropped_imgs = [line.strip() for line in f]
    if img_name[:-4] in falsely_cropped_imgs:
        label = 2

    return crop, label


def get_data(root: str) -> tuple[list[np.ndarray], list[int]]:
    '''
    Gets cropped images from the sharpest plane and labels from the given root directory. 
    Root directory should contain subdirectories for each batch, and each batch should contain tif or jpg images. 
    Note that labels are extracted from file names for tif images and from directory names for jpg images.

    args:
        root: str, path to the root directory

    returns:
        images: list of np.ndarray, list of images
        labels: list of int, list of labels
    '''
    batch_to_label = {'BMP': 0, 'DEAD': 1, 'FGF': 2, 'NODAL': 3, 'NORMAL': 4, 'PCP': 5, 'RA': 6, 'SHH': 7, 'UNKNOWN': 8, 'WNT': 9}

    images, labels = [], []
    for batch in sorted(os.listdir(root)):
        batch_path = os.path.join(root, batch)
        if batch.startswith('.'):
            continue
        for img_name in sorted(os.listdir(batch_path)):
            img_path = os.path.join(batch_path, img_name)
            if img_name.endswith('.tif'):
                outputs = _get_image(img_path)

                images.append(outputs[0])
                labels.append(outputs[1])
            if img_name.endswith('.jpg'):
                img = cv.imread(img_path)
                img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
                images.append(img)
                labels.append(batch_to_label[batch])

    return images, labels


def make_umap(name: str, predictions: np.ndarray, labels: list[int]) -> None:
    '''
    Creates umap and saves it as f'umap_transfer_{name}.svg'.
    
    args:
        name (str): Name of the plot. Will be used for filename of plot.
        predictions (np.ndarray): Datapoints that should be plotted. predictions.shape[0] should be the same as len(labels).
        labels (list[int]): Labels of datapoints. len(labels) should be the same length as predictions.shape[0]. 
    '''
    mpl.rcParams.update({
        "font.family": "Liberation Sans",
        "font.sans-serif": ["Helvetica", "Arial"],
        "font.size": 7,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "legend.fontsize": 11,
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

    assert predictions.shape[0] == len(labels), 'Number of predictions and number of labels are not the same'

    reducer = umap.UMAP(n_neighbors=30, metric='cosine', random_state=0, n_jobs=1)
    embeddings = reducer.fit_transform(predictions)
    embeddings_x = embeddings[:, 0]
    embeddings_x = embeddings_x - np.mean(embeddings_x)
    norm_embedd_x = embeddings_x / np.std(embeddings_x)

    embeddings_y = embeddings[:, 1]
    embeddings_y = embeddings_y - np.mean(embeddings_y)
    norm_embedd_y = embeddings_y / np.std(embeddings_y)

    fig, ax = plt.subplots(figsize=(3.0, 3.0))

    palette = ["#009682", "#A7833E", "#FCE500"]
    marker_palette = ['o', 'D', 'X']

    classes = ['Normal', 'Dead', 'falsely cropped']

    for i, classification in enumerate(classes):
        mask = np.array(labels) == i

        ax.scatter(norm_embedd_x[mask], norm_embedd_y[mask], label=classification, color=palette[i], marker=marker_palette[i], s=4.5, linewidths=0, alpha=0.8, rasterized=True)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[['top', 'right']].set_visible(False)
    legend = ax.legend(markerscale=3.5, frameon=False, bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0, handletextpad=0.3, labelspacing=0.3,)

    fig.savefig(f'../figures/umap_transfer_{name}.svg', bbox_inches='tight')
    plt.close()