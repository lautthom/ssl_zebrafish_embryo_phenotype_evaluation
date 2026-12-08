import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import umap
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models import resnet50
import matplotlib as mpl


class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        original_tuple = super().__getitem__(index)
        path = self.samples[index][0]
        return (*original_tuple, path)


def rename_classes(classes: list[str]) -> list[str]:
    '''
    Capitalizes classes and adds + or - to classes.
    '''
    for i, cls in enumerate(classes):
        if cls == 'RA':
            classes[i] = f'+{cls}'
        elif cls != 'DEAD' and cls != 'NORMAL' and cls != 'UNKNOWN':
            if cls == 'NODAL' or cls == 'SHH' or cls == 'WNT':
                cls = cls.capitalize()
            classes[i] = f'-{cls}'
        else:
            classes[i] = cls.capitalize() 
            
    return classes


def get_dataloader(path: str) -> tuple[torch.utils.data.DataLoader, list[str]]:
    '''
    Constructs DataLoader from given path.
    
    args:
        path (str): Path to the dataset. Dataset must contain classes in subdirectories.
        
    returns:
        tuple[torch.utils.data.DataLoader, list[str]]: Tuple containing Dataloader of dataset and 
            list with classes. Images in Dataloader are normalized using ImageNet normalization.
    '''
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[123.675/255, 116.28/255, 103.53/255], std=[58.395/255, 57.12/255, 57.375/255])
    ])

    dataset = ImageFolderWithPaths(root=path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=512, num_workers=6, shuffle=False)

    classes = dataset.classes
    classes = rename_classes(classes)

    return dataloader, classes


def forward_pass(model: torch.nn.Module, dataloader: torch.utils.data.DataLoader) -> tuple[np.ndarray, list[int], list[str]]:
    '''
    Does a forward pass for data, returns predictions and labels
    
    args:
        model (torch.nn.Module): Model to perform forward pass
        dataloader (torch.utils.data.DataLoader): Dataloader containing data for forward pass
        
    returns:
        tuple[np.ndarray, list[int], list[str]]: Tuple containing array of predictions and lists of labels and paths.
            Array has shape (N, 2048) containing the predicted positions in latent space. N is the number of datapoints.
            Lists contain N entries with labels and paths respectively.
    '''
    device = 'cuda:0'

    model.to(device)
    model.eval()

    predictions = []
    labels_list = []
    paths_list = []
    for images, labels, paths in dataloader:
        images = images.to(device)

        with torch.no_grad():
            outputs = model(images)

        outputs = torch.squeeze(outputs)

        labels_list += [label.cpu().item() for label in labels]
        paths_list += [path for path in paths]
        predictions += [output.cpu().numpy() for output in outputs]

    predictions_array = np.array(predictions)
    return predictions_array, labels_list, paths_list


def make_umap(predictions: np.ndarray, labels: list[int], paths: list[str], classes: list[str]) -> None:
    '''
    Creates and saves umap.
    
    args:
        predictions (np.ndarray): Datapoints that should be plotted. predictions.shape[0] should be the same as len(labels).
        labels (list[int]): Labels of datapoints. len(labels) should be the same length as predictions.shape[0]. 
        paths (list[str]): Paths of datapoints.
        classes (list[str]): Names of classes.
    '''
    assert predictions.shape[0] == len(labels), 'Number of predictions and number of labels are not the same'

    microscope_indexes = []
    for index, path in enumerate(paths):
        filename = path.split('/')[-1]
       
        if 'Test' in filename: # 'Test' in filename for Acquifer, 'Test' not in filename for Keyence
            microscope_indexes.append(index)

    reducer = umap.UMAP(n_neighbors=30, metric='cosine', random_state=1, n_jobs=1) # random_state=1 for Acquifer, random_state=3 for Keyence
    
    predictions_microscope = predictions[microscope_indexes]
    embeddings = reducer.fit_transform(predictions_microscope)

    embeddings_x = embeddings[:, 0]
    norm_embeddings_x = embeddings_x - np.mean(embeddings_x)
    norm_embedd_x = norm_embeddings_x / np.std(norm_embeddings_x)

    embeddings_y = embeddings[:, 1]
    norm_embeddings_y = embeddings_y - np.mean(embeddings_y)
    norm_embedd_y = norm_embeddings_y / np.std(norm_embeddings_y)

    labels_microscope = [label for index, label in enumerate(labels) if index in microscope_indexes]

    fig, ax = plt.subplots(figsize=(3.0, 3.0))

    palette = ["#8CB63C", "#A7822E", "#4664AA", "#23A1E0", "#009682", "#A22223", "#A3107C", "#404040", "#FCE500", "#DF9B1B"]
    marker_palette = ['s', 'D', 'P', '*', 'o', 'd', '^', 'v', 'X', 'H']

    for i, classification in enumerate(classes):
        mask = np.array(labels_microscope) == i

        ax.scatter(norm_embedd_x[mask], norm_embedd_y[mask], label=classification, color=palette[i], marker=marker_palette[i], s=4.5, linewidths=0, alpha=0.8, rasterized=True)
        
    legend = ax.legend(markerscale=3.5, frameon=False, bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0, handletextpad=0.3, labelspacing=0.3,)
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[['top', 'right']].set_visible(False)

    fig.savefig(f'umap_swav_800e_acquifer.svg', bbox_inches='tight') # rename for Keyence microscope
    plt.close()


def main() -> None:
    '''
    Creates umap of one microscope from test data. Figure 4c and d in paper.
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

    model = resnet50()
    model.fc = nn.Identity()

    state_dict = torch.load('../umap_swav_resnet50_800e_torch.pth', weights_only=True)
    state_dict.pop('fc.weight')
    state_dict.pop('fc.bias')
    model.load_state_dict(state_dict)

    test_data_path = '../benchmark/data/26_test'

    test_dataloader, classes = get_dataloader(test_data_path)

    test_predictions, test_labels, test_paths = forward_pass(model, test_dataloader)

    make_umap(test_predictions, test_labels, test_paths, classes)


if __name__ == '__main__':
    main()
