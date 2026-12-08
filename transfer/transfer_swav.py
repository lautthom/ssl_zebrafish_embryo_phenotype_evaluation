import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score
import xgboost as xgb
import cv2 as cv

import utils


def apply_tta_augmentations(images: list[np.ndarray], labels: list[int]) -> tuple[list[np.ndarray], list[int]]:
    '''
    Applies test time augmentations to the given images and labels.
    Every image is replaced by 8 TTA views, the first view is always the original image.

    args:
        images (list): List of images.
        labels (list): List of labels.

    returns:
        tuple: Tuple containing augmented images and labels.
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


def forward_pass(model: nn.Module, fc: nn.Module, dataloader: DataLoader, device: torch.device) -> tuple[np.ndarray, list[int], list[int]]:
    '''
    Does a forward pass over TTA views. Each group of 8 consecutive samples belongs to one image.

    args:
        model (nn.Module): SwAV backbone with model.fc replaced by nn.Identity, returns (B, 2048) features.
        fc (nn.Module): The original linear classification head of the model.
        dataloader (DataLoader): Dataloader with TTA views, batch_size must be a multiple of 8.
        device (torch.device): Device to run the model on.

    returns:
        tuple: (features of shape (N, 2048), zero-shot TTA classifications (N), labels (N)), N is the number of original images.
    '''
    features_list, classifications_list, labels_list = [], [], []

    for images, labels in dataloader:
        images = images.to(device)

        with torch.no_grad():
            features = model(images)     
            logits = fc(features) 

        features = features.reshape(-1, 8, 2048)  # (B / 8, 8, 2048)
        logits = logits.reshape(-1, 8, 10)        # (B / 8, 8, n_classes)
        labels = labels.reshape(-1, 8)

        softmax_values = torch.softmax(logits, dim=-1)  
        overall_softmax_value = softmax_values.sum(dim=1)  # sum softmax values across all 8 TTA views 
        classifications_list += overall_softmax_value.argmax(dim=1).cpu().tolist()  # get classification based on overall softmax value

        image_features = features.mean(dim=1)
        features_list += [f for f in image_features.cpu().numpy()]
        labels_list += labels[:, 0].tolist()

    return np.array(features_list), classifications_list, labels_list


def main() -> None:
    '''
    Loads data and model from specified paths, does a forward pass with TTA of the loaded data, prints zero-shot classification accuracy, 
    trains XGBoost models using averaged features to predict classifications using 5-fold cross-validation,
    prints overall XGBoost classification accuracy, and creates a UMAP of the averaged features in the latent space.
    UMAP is Figure 6c in paper.
    '''
    root = 'transfer_dataset'

    images, labels = utils.get_data(root)
    images, labels = apply_tta_augmentations(images, labels)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[123.675/255, 116.28/255, 103.53/255], std=[58.395/255, 57.12/255, 57.375/255])
    ])

    dataset = utils.TransferDataset(images, labels, transform=transform)
    data_loader = DataLoader(dataset, batch_size=32, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = torch.load('../lincls_swav_800e_torch.pth', map_location=device, weights_only=False)
    model.to(device)
    model.eval()

    fc = model.fc
    model.fc = nn.Identity()

    predictions_array, classifications_list, labels_list = forward_pass(model, fc, data_loader, device)

    zero_shot_labels = [4 if label == 0 else 1 if label == 1 else 8 for label in labels_list]
    print(f'SwAV TTA Zero-shot accuracy: {accuracy_score(zero_shot_labels, classifications_list)}')

    kfold = KFold(n_splits=5, shuffle=True, random_state=0)
    predictions, labels = [], []
    for i, (train_index, test_index) in enumerate(kfold.split(predictions_array)):
        X_train, X_test = predictions_array[train_index], predictions_array[test_index]
        y_train, y_test = np.array(labels_list)[train_index], np.array(labels_list)[test_index]

        xgb_classifier = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=0)
        xgb_classifier.fit(X_train, y_train)
        xgb_predictions = xgb_classifier.predict(X_test)

        predictions.extend(xgb_predictions)
        labels.extend(y_test)
        print(f'SwAV XGB Result Fold {i}: {accuracy_score(y_test, xgb_predictions)}')

    print(f'SwAV XGB Overall Accuracy: {accuracy_score(labels, predictions)}')

    utils.make_umap('swav_tta', predictions_array, labels_list)


if __name__ == '__main__':
    main()
