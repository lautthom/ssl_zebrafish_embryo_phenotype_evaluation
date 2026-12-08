import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import onnxruntime as ort
import onnx
from sklearn.model_selection import KFold
import xgboost as xgb
from sklearn.metrics import accuracy_score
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


def forward_pass(session: ort.InferenceSession, dataloader: torch.utils.data.DataLoader) -> tuple[np.ndarray, list[int], list[int]]:
    '''
    Do a forward pass over TTA-augmented data. Each batch of 8 consecutive samples belongs to one image.

    args:
        session (ort.InferenceSession): ONNX session to perform forward pass
        dataloader (torch.utils.data.DataLoader): Dataloader over TTA-augmented data, batch_size must be 8 and shuffle=False.

    returns:
        tuple[np.ndarray, list[int], list[int]]: Tuple containing features, zero-shot TTA classifications and labels.
            Features have shape (N, 2048): output of the global average pooling layer, averaged over the 8 views. N is the number of original images.
            Classifications contain N EmbryoNet class indices (argmax of the softmax values summed over the 8 views).
            Labels contain N entries.
    '''

    predictions = []
    classifications_list = []
    labels_list = []
    for images, labels in dataloader:

        images = images.numpy().astype(np.float32) * 255.0

        # time=0.917 since images from 24 hpf are used; (24 - 2) / 24 = 0.917
        outputs = session.run(None, {'data': images, 't_for_conv': np.full((images.shape[0], 1, 224, 224), 0.917, dtype=np.float32), 't_for_fc': np.full((images.shape[0], 1), 0.917, dtype=np.float32)}) 
        
        intermediate_outputs = np.squeeze(outputs[1])  # output of the global average pooling layer
        softmax_values = outputs[0].reshape(8, 14)  # reshape outputs to batch_size = 8 with 14 classes each to get classifications for each image
        overall_softmax_value = np.sum(softmax_values, axis=0)  # sum softmax values across the 8 augmentations for each class
        overall_classification = np.argmax(overall_softmax_value)  # get the class with the highest overall softmax value

        labels_list.append(labels[0].item())
        classifications_list.append(overall_classification)
        predictions.append(np.mean(intermediate_outputs, axis=0))
    predictions_array = np.array(predictions)

    return predictions_array, classifications_list, labels_list


def main() -> None:
    '''
    Loads data and ONNX model from specified paths, does a forward pass with TTA of the loaded data, prints zero-shot classification accuracy, 
    trains XGBoost models using averaged features to predict classifications using 5-fold cross-validation,
    prints overall XGBoost classification accuracy, and creates a UMAP of the averaged features in the latent space.
    UMAP is Figure 6a in paper.
    '''
    root = 'transfer_dataset'

    model = onnx.load('../zfish_129__GPU_batch_8_000back.onnx')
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

    test_predictions, test_classifications, test_labels = forward_pass(session, data_loader)

    zero_shot_labels = [0 if label == 0 else 12 if label == 1 else 13 for label in test_labels]
    print(f'EmbryoNet Zero-shot accuracy: {accuracy_score(zero_shot_labels, test_classifications)}')

    kfold = KFold(n_splits=5, shuffle=True, random_state=0)

    xgb_classifications, labels = [], []
    for i, (train_index, test_index) in enumerate(kfold.split(test_predictions, test_labels)):
        X_train, X_test = test_predictions[train_index], test_predictions[test_index]
        y_train, y_test = np.array(test_labels)[train_index], np.array(test_labels)[test_index]

        xgb_classifier = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=0)
        xgb_classifier.fit(X_train, y_train)
        xgb_predictions = xgb_classifier.predict(X_test)

        xgb_classifications.extend(xgb_predictions)
        labels.extend(y_test)
        print(f'EmbryoNet XGB Result Fold {i}: {accuracy_score(y_test, xgb_predictions)}')

    print(f'EmbryoNet XGB Overall Accuracy: {accuracy_score(labels, xgb_classifications)}')

    utils.make_umap('embryonet_tta', test_predictions, test_labels)


if __name__ == '__main__':
    main()
