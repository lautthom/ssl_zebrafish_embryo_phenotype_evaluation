import os
import json
import shutil
import argparse
from collections.abc import Iterator
import cv2 as cv


def get_args() -> str:
    '''
    Gets arguments from CLI

    returns:
        str: Path to the dataset as specified in the CLI
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dataset_path', '-i', type=str, required=True, help='path to phenotype folder for which images should be converted to crops')
    
    args = parser.parse_args()

    if not os.path.exists(args.input_dataset_path): 
        raise ValueError(f'input_dataset_path does not exist: {args.input_dataset_path}')

    return args.input_dataset_path


def listdir_nohidden(path: str) -> Iterator[str]:
    '''
    Lists all files in directory excluding hidden files

    args:
        path (str): Path from which files and directories should be listed 

    returns:
       Iterator[str]: File and directory names in path
    '''
    for f in os.listdir(path):
        if not f.startswith('.'):
            yield f


def main() -> None:
    '''
    Cuts out crops from images of one phenotype folder;
    removes 'images' folder and creates 'crops' folder, all images will be deleted and only the embryo crops will be kept
    '''
    phenotype_root = get_args()

    dataset = os.path.join(phenotype_root, 'data', 'dataset')

    if phenotype_root[-2:] == '32':
        print('Stickleback train dataset detected')
        dataset = os.path.join(dataset, 'stickleback_train_data')
 
    if phenotype_root[-2:] == '34':
        print('Medaka test dataset detected')
        dataset = os.path.join(dataset, 'medaka_test_data')

    if phenotype_root[-2:] == '35':
       print('Medaka train dataset detected')
       dataset = os.path.join(dataset, 'medaka_train_data')

    for f in listdir_nohidden(dataset):
        severities_path = os.path.join(dataset, f)
        if 'BMP' in list(listdir_nohidden(severities_path)):
            dataset = os.path.join(dataset, 'Acquifer')

    for microscope in listdir_nohidden(dataset):
        microscope_path = os.path.join(dataset, microscope)
        for f in listdir_nohidden(microscope_path):
            date = os.path.join(microscope_path, f)
            if f.endswith('.xlsx'):
                continue
            for f in listdir_nohidden(date):
                well = os.path.join(date, f)
                well_imgs = os.path.join(well, 'images')
                if not os.path.exists(well_imgs):
                    continue
                well_crops = os.path.join(os.path.join(well, 'crops'))
                if not os.path.exists(well_crops):
                    os.mkdir(os.path.join(well, 'crops'))

                exists_errors = False
                
                for image_name in listdir_nohidden(well_imgs):
                    well_img = os.path.join(well_imgs, image_name)
                    if image_name.endswith('.rtf'):
                        continue
                                
                    img = cv.imread(well_img)
                    if img is None:
                        print(f'Warning: img file could not be read correctly: {well_img}')
                        exists_errors = True
                        continue

                    if os.path.exists(os.path.join(well, 'GT_json')):
                        json_data = os.path.join(well, 'GT_json')
                    elif os.path.exists(os.path.join(well, 'GT_000back_json')):
                        json_data = os.path.join(well, 'GT_000back_json')
                    elif os.path.exists(os.path.join(well, 'AutoInitial000back_json')):
                        json_data = os.path.join(well, 'AutoInitial000back_json')
                    elif os.path.exists(os.path.join(well, 'zfish_129__batch_8_000back_Classified_result_1_json_corrected')):
                        json_data = os.path.join(well, 'zfish_129__batch_8_000back_Classified_result_1_json_corrected')
                    elif os.path.exists(os.path.join(well, 'Classified_result_1_json_corrected')):
                        json_data = os.path.join(well, 'Classified_result_1_json_corrected')
                    else:
                        print(f'Warning: no suitable .json-folder found for: {well}')
                        exists_errors = True
                        break 

                    name_prefix = image_name.split('.')[0]
                    json_name = f'{name_prefix}.json'
                    json_path = os.path.join(json_data, json_name)

                    try:
                        with open(json_path) as f:
                            json_file = json.load(f)
                    except FileNotFoundError:
                        print(f'Warning: No suitable .json-file found for: {json_path}')
                        exists_errors = True
                        continue
                        
                    embryos = json_file['detection_list']

                    for embryo in embryos:
                        x_left = embryo['tlx']
                        x_right = embryo['brx']
                        y_top = embryo['tly']
                        y_bottom = embryo['bry']

                        embryo_image = img[y_top:y_bottom, x_left:x_right]
                        embryo_image_resized = cv.resize(embryo_image, (224, 224))

                        embryo_id = embryo['id']                        
                        cv.imwrite((f'{well}/crops/{name_prefix}_embryo_{embryo_id}.jpg'), embryo_image_resized)

                if os.path.exists(well_imgs) and not exists_errors:
                    shutil.rmtree(well_imgs)
                else:
                    print(f'Since .json-file(s) or img(s) could not be found or loaded, original images for {well} were not deleted.')


if __name__ == '__main__':
    main()