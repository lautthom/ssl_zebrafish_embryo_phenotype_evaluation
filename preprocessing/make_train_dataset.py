import os
import json
from collections import defaultdict, Counter
import random
import math
import argparse
from collections.abc import Iterator
import cv2 as cv


def get_args() -> tuple[str, str, float, float, float]:
    '''
    Gets arguments from CLI

    returns:
        tuple[str, str, float, float, float]: Tuple that contains input dataset, output dataset, fraction of data for label-efficient classifications, 
                                              lower range of timeframe and higher range of timeframe
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dataset_path', '-i', type=str, required=True, help='path to dataset containing phenotypes with cropped embryos')
    parser.add_argument('--output_dataset_path', '-o', type=str, required=True, help='path to directory where output dataset should be saved')
    parser.add_argument('--finetuning_data_split', '-f', type=float, default=1, help='fraction of train data that should be used for the dataset; defaults to 1')
    parser.add_argument('--min_hour', '-min', type=float, default=25, help='begin of timeframe from which data should be selected; should be between 2 and 26; defaults to 25')
    parser.add_argument('--max_hour', '-max', type=float, default=26, help='end of timeframe from which data should be selected; should be between 2 and 26 and larger than --min_hour; defaults to 26')

    args = parser.parse_args()

    if not os.path.exists(args.input_dataset_path): 
        raise ValueError(f'input_dataset_path does not exist: {args.input_dataset_path}')
    if not os.path.exists(args.output_dataset_path):
        raise ValueError(f'output_dataset_path does not exist: {args.output_dataset_path}')
    if args.finetuning_data_split < 0 or args.finetuning_data_split > 1:
        raise ValueError(f'finetuning_data_split should be between 0 and 1; Given value is: {args.finetuning_data_split}')
    if args.min_hour < 2 or args.min_hour > 26:
        raise ValueError(f'min_hour should be between 2 and 26; Given value is: {args.min_hour}')
    if args.max_hour < 2 or args.max_hour > 26:
        raise ValueError(f'max_hour should be between 2 and 26; Given value is: {args.max_hour}')
    if args.min_hour > args.max_hour:
        raise ValueError(f'max_hour has to be larger or equal to min_hour; min_hour is {args.min_hour}, max_hour is {args.max_hour}')

    return args.input_dataset_path, args.output_dataset_path, args.finetuning_data_split, args.min_hour, args.max_hour
    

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
    else:
        raise ValueError(f'Unexpected name format found: {name}')
    return time


def save_crops(mode: str, wells: list[str], number_crops: int, min_time: float, max_time: float, save_path: str) -> None:
    '''
    Saves selected number_crops from the given wells in a folder if they are within the timeframe of min_time and max_time

    args:
        mode (str): either 'train' or 'val' specifies directory where crops should be saved
        wells (list[str]): contains well names from which crops should be extracted
        number_crops (int): number of crops that should be extracted
        min_time (float): lower bound of timeframe from which crops should be extracted
        max_time (float): upper bound of timeframe from which crops should be extracted
        save_path (str): path in which extracted crops should be saved
    '''
    # create subdirectory for respective dataset
    mode_save_path = os.path.join(save_path, mode)
    if not os.path.exists(mode_save_path):
        os.mkdir(mode_save_path)

    # iterate over all wells of current microscope
    for well in wells:
        well_crops = os.path.join(well[0], 'crops')

        path_parts = well[0].split('/')
        identifier = f'{path_parts[-2]}-{path_parts[-1]}'
            
        # iterate over all crops in well
        for f in listdir_nohidden(well_crops):

            time = get_time(f)
            time_rescaled = time / well[2]

            # exclude crop if timestamp is not within valid range                
            if min_time > time_rescaled or max_time < time_rescaled:
                continue
                     
            # exclude crop if embryo number is higher than number of crops to be saved from current well
            if number_crops < well[1]:
                file_name_endings = [f'embryo_{i}.jpg' for i in range(1, number_crops+1)]
                if not f.endswith(tuple(file_name_endings)):
                    continue
                
            # load image
            img_path = os.path.join(well_crops, f)
            img = cv.imread(img_path)

            # get suitable json-file
            if os.path.exists(os.path.join(well[0], 'GT_json')):
                json_data = os.path.join(well[0], 'GT_json')
            elif os.path.exists(os.path.join(well[0], 'AutoInitial000back_json')):
                json_data = os.path.join(well[0], 'AutoInitial000back_json')
            else:
                raise FileNotFoundError(f'No suitable json folder found in {well[0]}')
            img_name_parts = f.split('_')
            name_prefix = '_'.join(img_name_parts[:-2])

            # load json
            json_name = f'{name_prefix}.json'
            json_path = os.path.join(json_data, json_name)
            with open(json_path) as file:
                json_file = json.load(file)

            # if not already done, create subdirectory for classes, exclude 'CUT' class
            classes = json_file['classes']
            for classification in classes:
                if classification['name'] == 'CUT':
                    continue
                if classification['name'] == 'BOOM':
                    classification['name'] = 'DEAD'
                
                if not os.path.exists(os.path.join(mode_save_path, classification['name'])):
                    os.mkdir(os.path.join(mode_save_path, classification['name']))

            embryos_info = json_file['detection_list']
            # get embryo id from filename (last part without file-ending) 
            embryo_id = int(img_name_parts[-1][:-4])

            for embryo_info in embryos_info:
                if embryo_info['id'] == embryo_id:
                    current_embryo_info = embryo_info

            class_id = current_embryo_info['classId']
            class_name = classes[class_id]['name']

            # exclude 'CUT' embryos
            if class_name == 'CUT':
                continue

            img_name_prefix = f.split('.')[0]
            new_img_name = f'{identifier}-{img_name_prefix}_{class_id}-.jpg'

            # save crop
            embryo_save_path = os.path.join(mode_save_path, class_name, new_img_name)
            cv.imwrite((embryo_save_path), img)
            class_name = None

        # subtract number of embryos in well from crops to be saved
        number_crops -= well[1]
        
        # break loop if correct number of crops was saved
        if number_crops <= 0:
            break


def main() -> None:
    '''
    Creates train and val dataset based on given datasplit and given timeframe; train/val split is always 90/10 of the given datasplit.
    '''
    path, output_path, data_split, min_hour, max_hour = get_args()
    # set parameters
    random.seed(0)
    val_data_split = data_split * 0.1

    max_hour_rescaled = (max_hour - 2) / 24
    min_hour_rescaled = (min_hour - 2) / 24

    output_dataset_path = os.path.join(output_path, f'{data_split}split_{min_hour}h_{max_hour}h')

    if not os.path.exists(output_dataset_path):
        os.mkdir(output_dataset_path)

    for f in listdir_nohidden(path):
        compound = os.path.join(path, f)
        # exclude test data
        if compound.endswith('29') or compound.endswith('30') or compound.endswith('32') or compound.endswith('34') or compound.endswith('35'):
            continue        

        compound_dataset_path = os.path.join(compound, 'data', 'dataset')

        # handle special case for severities data
        for f in listdir_nohidden(compound_dataset_path):
            severities_path = os.path.join(compound_dataset_path, f)
            if 'BMP' in list(listdir_nohidden(severities_path)):
                compound_dataset_path = os.path.join(compound_dataset_path, 'Acquifer')

        current_phenotype_wells = defaultdict(list)
        current_phenotype_embryo_counter = Counter()

        for microscope_type in listdir_nohidden(compound_dataset_path):
            microscope = os.path.join(compound_dataset_path, microscope_type)
            for f in listdir_nohidden(microscope):
                date = os.path.join(microscope, f)
                for f in listdir_nohidden(date):
                    
                    well = os.path.join(date, f)
                    well_crops = os.path.join(well, 'crops')

                    # get highest timestamp
                    max_time = 0
                    possible_times = set()
                    crops_counter = 0

                    # determine number of timesteps of current well
                    for crop_name in listdir_nohidden(well_crops):
  
                        time = get_time(crop_name)
                        if time > max_time:
                            max_time = time

                        crops_counter += 1

                        possible_times.add(time)

                    # get approximate number of embryos in well
                    embryos_in_well = crops_counter // len(possible_times)
                    
                    exist_eligible_time = False
                    for time in possible_times:
                        time_rescaled = time / max_time
                        if min_hour_rescaled <= time_rescaled and max_hour_rescaled >= time_rescaled:
                            exist_eligible_time = True
                    if not exist_eligible_time:
                        raise ValueError('No data found for the chosen timeframe')

                    current_phenotype_wells[microscope_type].append((well, embryos_in_well, max_time, possible_times))
                    current_phenotype_embryo_counter[microscope_type] += embryos_in_well

        # iterate over both microscopes in current phenotype directory
        for number_embryos, wells in zip(current_phenotype_embryo_counter.values(), current_phenotype_wells.values()):
            number_val_crops = math.ceil(number_embryos * val_data_split)
            number_train_crops = math.ceil(number_embryos * (data_split - val_data_split))

            # sort well based on well name as a prerequisite for deterministic shuffling
            wells.sort(key=lambda x: x[0].split('/')[-1])
            # shuffle wells
            random.shuffle(wells)

            number_val_wells = math.ceil(len(wells) * val_data_split)

            val_wells = wells[-number_val_wells:]
            train_wells_new = wells[:-number_val_wells]

            save_crops('val', val_wells, number_val_crops, min_hour_rescaled, max_hour_rescaled, output_dataset_path)
            save_crops('train', train_wells_new, number_train_crops, min_hour_rescaled, max_hour_rescaled, output_dataset_path)


if __name__ == '__main__':
    main()