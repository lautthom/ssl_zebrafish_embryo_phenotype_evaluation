import cv2 as cv
import os
import json
import argparse
from collections.abc import Iterator


def get_args() -> tuple[str, str, float]:
    '''
    Gets arguments from CLI

    returns:
        tuple[str, str, float]: Tuple that contains input dataset, output dataset, and test time as specified in the CLI
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dataset_path', '-i', type=str, required=True, help='path to dataset containing test data with cropped embryos')
    parser.add_argument('--output_dataset_path', '-o', type=str, required=True, help='path to directory where output dataset should be saved')
    parser.add_argument('--test_time', '-t', type=float, default=26, help='timepoint for which test dataset should be created; should be between 2 and 26; defaults to 26')
    
    args = parser.parse_args()

    if not os.path.exists(args.input_dataset_path): 
        raise ValueError(f'input_dataset_path does not exist: {args.input_dataset_path}')
    if not os.path.exists(args.output_dataset_path):
        raise ValueError(f'output_dataset_path does not exist: {args.output_dataset_path}')
    if args.test_time < 2 or args.test_time > 26:
        raise ValueError(f'test_time should be between 2 and 26; Given value is: {args.test_time}')

    return args.input_dataset_path, args.output_dataset_path, args.test_time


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


def get_time(name: str) -> int:
    '''
    Extracts timestamp from name of an image

    args:
        name (str): filename from which to extract timestamp

    returns:
        int: timestamp
    '''
    # check if image is from Acquifer microscope
    if name.startswith('-'):
        if name[18] == '-':
            timestamp = name[13:18]
        else:
            timestamp = name[13:19]
        assert timestamp.startswith('LO'), f'Unexpected timestamp format of Acquifer microscope: Timestamp: {timestamp}'
        time = int(timestamp[2:])
    # check if image is from Keyence microscope
    elif name.startswith('Image'):
        timestamp = name[6:11]
        assert timestamp.startswith('T') and name[11] == '_', f'Unexpected timestamp format of Keyence microscope: {timestamp}, char after timestamp: {name[11]}'
        time = int(timestamp[1:])
    elif name[7:11] == 'Eval':
        timestamp = name[27:32]
        assert timestamp.startswith('T') and name[32] == '_', f'Unexpected timestamp format of Keyence microscope: {timestamp}, char after timestamp: {name[11]}'
        time = int(timestamp[1:])
    else:
        raise ValueError(f'Unexpected name format found: {name}')
    return time


def main() -> None:
    '''
    Creates test dataset using one image of each embryo based on a given timepoint
    '''
    dataset, test_dataset_path, test_time = get_args()

    test_time_rescaled = (test_time - 2) / 24

    test_dataset = os.path.join(test_dataset_path, f'{test_time}_test')

    if not os.path.exists(test_dataset):
        os.mkdir(test_dataset)

    well_count, embryo_count = 0, 0

    for f in listdir_nohidden(dataset):
        test_part_path = os.path.join(dataset, f)
        # exclude training data
        if not test_part_path.endswith('29') and not test_part_path.endswith('30'):
            continue 
        test_part = os.path.join(test_part_path, 'data', 'dataset')
        for f in listdir_nohidden(test_part):
            microscope_path = os.path.join(test_part, f)
            if microscope_path.endswith('.txt'):
                continue
            for f in listdir_nohidden(microscope_path):
                date_path = os.path.join(microscope_path, f)
                for f in listdir_nohidden(date_path):       
                    well = os.path.join(date_path, f)
                    well_crops = os.path.join(well, 'crops')

                    well_count += 1

                    # get highest timestamp
                    max_time = 0
                    possible_times = set()

                    # determine timesteps of current well
                    for crop_name in listdir_nohidden(well_crops):
  
                        time = get_time(crop_name)
                        if time > max_time:
                            max_time = time

                        possible_times.add(time)

                    if not possible_times:
                        continue

                    time_difference = 1
                    best_timestamp = None
                    for time in possible_times:
                        time_rescaled = time / max_time
                        if abs(time_rescaled - test_time_rescaled) < time_difference:
                            time_difference = abs(time_rescaled - test_time_rescaled)
                            best_timestamp = time
                    assert best_timestamp is not None, f'{possible_times}, {well_crops}'
                    
                    for crop_name in listdir_nohidden(well_crops):
                        embryo_img = os.path.join(well_crops, crop_name)

                        # exclude image if not best fitting timestamp
                        time = get_time(crop_name)                
                        if best_timestamp != time:
                            continue

                        img = cv.imread(embryo_img)

                        # get .json file with GT annotations of current image
                        for f in listdir_nohidden(well):
                            if f.endswith('GT_000back_json') or f.endswith('GT_json'):
                                json_prefix = '_'.join([part for part in crop_name.split('_')][:-2])
                                json_data = os.path.join(well, f, f'{json_prefix}.json')
                                with open(json_data) as f:
                                    json_file = json.load(f)

                        try:
                            classes = json_file['classes']
                            embryos = json_file['detection_list']
                        except NameError:
                            continue

                        # delete json_file, to avoid using info from previous image for current image, if no appropriate .json file is found
                        del json_file

                        last_name_part = embryo_img.split('_')[-1]
                        embryo_no = int(last_name_part.split('.')[0])

                        # get embryo number 
                        for embryo in embryos:
                            if embryo['id'] == embryo_no:
                                embryo_info = embryo

                        class_id = embryo_info['classId']
                        class_name = classes[class_id]['name']

                        if class_name == 'BOOM':
                            class_name = 'DEAD'

                        if class_name == 'CUT':
                            continue

                        class_path = os.path.join(test_dataset, class_name)
                        if not os.path.exists(class_path):
                            os.mkdir(class_path)

                        path_parts = well.split('/')
                        identifier = f'{path_parts[-2]}-{path_parts[-1]}'
                        image_name_wo_ending = crop_name.split('.')[0]
                        
                        cv.imwrite((f'{test_dataset}/{class_name}/{identifier}_{image_name_wo_ending}_crop_{embryo_count}.jpg'), img)

                        embryo_count += 1

    print(f'Cut out embryos: {embryo_count}')
    print(f'Wells: {well_count}')


if __name__ == '__main__':
    main()