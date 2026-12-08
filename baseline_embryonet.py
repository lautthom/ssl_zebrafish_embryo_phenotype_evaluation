import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import onnxruntime as ort
import onnx
from sklearn.metrics import accuracy_score
import cv2 as cv
import umap
import matplotlib as mpl
import matplotlib.pyplot as plt

from transfer import utils


def apply_tta_augmentations(images: list[np.ndarray], labels: list[int]) -> tuple[list[np.ndarray], list[int]]:
    '''
    Applies test time augmentations to the given images and labels.
    
    args:
        images (list): List of images.
        labels (list): List of labels.
  
    returns:
        tuple: Tuple containing lists of 8 TTA views of the images and associated labels.
    '''
    augmented_images = []
    augmented_labels = []

    for img, label in zip(images, labels):
        flip_vertical = cv.flip(img, 0)
        flip_horizontal = cv.flip(img, 1)
        flip_both = cv.flip(img, -1)
        rotated_right = cv.rotate(img, cv.ROTATE_90_CLOCKWISE)
        rotated_left = cv.rotate(img, cv.ROTATE_90_COUNTERCLOCKWISE)
        # rotated_left_flip_horizontal and flip_horizontal_rotated_left are the same, but is the same as in the original EmbryoNet repository, so we keep it for consistency
        rotated_left_flip_horizontal = cv.flip(rotated_left, 1)
        flip_horizontal_rotated_left = cv.rotate(flip_horizontal, cv.ROTATE_90_CLOCKWISE)
        
        augmented_images.extend([img, flip_vertical, flip_horizontal, flip_both, rotated_right, rotated_left, rotated_left_flip_horizontal, flip_horizontal_rotated_left])
        augmented_labels.extend([label] * 8)

    return augmented_images, augmented_labels


def forward_pass_tta(session: ort.InferenceSession, dataloader: torch.utils.data.DataLoader) -> tuple[np.ndarray, list[int], list[int]]:
    '''
    Does a forward pass with data, returns predictions, classifications, and labels
    
    args:
        session (ort.InferenceSession): ONNX session to perform forward pass
        dataloader (torch.utils.data.DataLoader): Dataloader containing data for forward pass
        
    returns:
        tuple[np.ndarray, list[int], list[int]]: Tuple containing array of predictions, list of classifications, and list of labels.
            Array has shape (N, 2048) containing the mean predicted positions in latent space of the 8 TTA views. N is the number of datapoints.
            Classification list contains N entries with the class prediction based on the highest softmax value over all 8 TTA views. List is in alphabetical order.
            List contains N entries with labels. List is in alphabetical order.
    '''
    features_list = []
    classifications_list = []
    labels_list = []
    for images, labels in dataloader:

        images = images.numpy().astype(np.float32) * 255.0

        outputs = session.run(None, {'data': images, 't_for_conv': np.ones((images.shape[0], 1, 224, 224), dtype=np.float32), 't_for_fc': np.ones((images.shape[0], 1), dtype=np.float32)})

        features = np.squeeze(outputs[1])  # output of the global average pooling layer
        softmax_values = outputs[0].reshape(8, 14)  # reshape outputs to batch_size = 8 with 14 classes each to get softmax value for each image
        overall_softmax_value = np.sum(softmax_values, axis=0)  # sum softmax values across 8 TTA views
        overall_classification = np.argmax(overall_softmax_value)  # get classification based on overall softmax value

        labels_list.append(labels[0].item())
        classifications_list.append(overall_classification)
        features_list.append(np.mean(features, axis=0))
    features_array = np.array(features_list)

    relabeled_classifications_list = []
    for classification in classifications_list:
        # remapping EmbryoNet output classes to match the alphabetical order of the classes in the dataset
        # NORMAL; NODAL (3 severities); BMP (3 severities); WNT; FGF; SHH; PCP; RA; DEAD; UNKNOWN -> alphabetical order: BMP; DEAD; FGF; NODAL; NORMAL; PCP; RA; SHH; UNKNOWN; WNT
        if classification == 0:
            relabeled_classifications_list.append(4)
        elif classification >= 1 and classification <= 3:
            relabeled_classifications_list.append(3)
        elif classification >= 4 and classification <= 6:
            relabeled_classifications_list.append(0)
        elif classification == 7:
            relabeled_classifications_list.append(9)
        elif classification == 8:
            relabeled_classifications_list.append(2)
        elif classification == 9:
            relabeled_classifications_list.append(7)
        elif classification == 10:
            relabeled_classifications_list.append(5)
        elif classification == 11:
            relabeled_classifications_list.append(6)
        elif classification == 12:
            relabeled_classifications_list.append(1)
        elif classification == 13:
            relabeled_classifications_list.append(8)

    return features_array, relabeled_classifications_list, labels_list


def make_umap(predictions: np.ndarray, labels: list[int], classes: list[str]) -> None:
    '''
    Creates umap and saves it.
    
    args:
        predictions (np.ndarray): Datapoints that should be plotted. predictions.shape[0] should be the same as len(labels).
        labels (list[int]): Labels of datapoints. len(labels) should be the same length as predictions.shape[0]. 
        classes (list[str]): Names of classes.
    '''
    assert predictions.shape[0] == len(labels), 'Number of predictions and number of labels are not the same'

    reducer = umap.UMAP(n_neighbors=30, metric='cosine', random_state=3, n_jobs=1)

    embeddings = reducer.fit_transform(predictions)

    embeddings_x = embeddings[:, 0]
    embeddings_x = embeddings_x - np.mean(embeddings_x)
    norm_embedd_x = embeddings_x / np.std(embeddings_x)
    
    embeddings_y = embeddings[:, 1]
    embeddings_y = embeddings_y - np.mean(embeddings_y)
    norm_embedd_y = embeddings_y / np.std(embeddings_y)

    fig, ax = plt.subplots(figsize=(3.0, 3.0))

    palette = ["#8CB63C", "#A7822E", "#4664AA", "#23A1E0", "#009682", "#A22223", "#A3107C", "#404040", "#FCE500", "#DF9B1B"]
    marker_palette = ['s', 'D', 'P', '*', 'o', 'd', '^', 'v', 'X', 'H']

    for i, classification in enumerate(classes):
        mask = np.array(labels) == i

        ax.scatter(norm_embedd_x[mask], norm_embedd_y[mask], label=classification, color=palette[i], marker=marker_palette[i], s=4.5, linewidths=0, alpha=0.8, rasterized=True)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[['top', 'right']].set_visible(False)
    legend = ax.legend(markerscale=3.5, frameon=False, bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0, handletextpad=0.3, labelspacing=0.3,)

    fig.savefig('figures/umap_embryonet_baseline.svg', bbox_inches='tight')
    plt.close()


def main() -> None:
    '''
    Loads data and ONNX model from specified paths, does a forward pass with TTA of the loaded data, prints the classification accuracy, 
    and creates a UMAP of the averaged features in the latent space. UMAP is Figure 4a in paper.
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

    root = 'benchmark/data/26_test'

    model = onnx.load('zfish_129__GPU_batch_8_000back.onnx')
    intermediate_tensor_name = '276' # tensor name of global average pooling layer in embryonet model
    value_info = onnx.helper.make_tensor_value_info(intermediate_tensor_name, onnx.TensorProto.FLOAT, None)
    model.graph.output.append(value_info)
    onnx.save(model, 'modified_embryonet_model.onnx')
    session = ort.InferenceSession('modified_embryonet_model.onnx')

    images, labels = utils.get_data(root)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
    ])

    tta_images, tta_labels = apply_tta_augmentations(images, labels)

    dataset = utils.TransferDataset(tta_images, tta_labels, transform=transform)
    data_loader = DataLoader(dataset, batch_size=8, shuffle=False, drop_last=False)

    test_predictions, test_classifications, test_labels = forward_pass_tta(session, data_loader)

    print(f'EmbryoNet baseline accuracy: {accuracy_score(test_labels, test_classifications)}')

    make_umap(test_predictions, test_labels, classes=['-BMP', 'Dead', '-FGF', '-Nodal', 'Normal', '-PCP','+RA', '-Shh', 'Unknown', '-Wnt'])


if __name__ == '__main__':
    main()
