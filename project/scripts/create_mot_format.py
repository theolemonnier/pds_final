import json
import matplotlib.pyplot as plt
from PIL import Image
import os
import numpy as np
from os.path import join 
import shutil
from tqdm import tqdm
from pathlib import Path


from project.config import TRAIN_JSON, TEST_JSON, MOT_FORMAT_DIR, RAW_DIR, DATA_DIR
# from project.utils import load_json

"Goal of this file is to create det.txt "
"in data/mot_format/{train or test}/seq_name/det "
"from json files "

def load_json(path):
    """
    Load a JSON file and return its content as a Python object (dict or list).

    Parameters
    ----------
    path : str or Path
        Path to the JSON file.

    Returns
    -------
    data : dict or list
        Parsed JSON content.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    json.JSONDecodeError
        If the file is not valid JSON.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r") as f:
        return json.load(f)

def create_detections(json_path, save_npy = False, copy_images = False):

    data = load_json(json_path)

    images = data["images"]
    annotations = data["annotations"]
    categories = data["categories"]

    seq_names = []
    seq_detections = {}
    is_open = False
    prev_frame_id = None
    cut_idx = 1

    if json_path == TRAIN_JSON: 
        split = "train"

    elif json_path == TEST_JSON: 
        split = "test"


    root_mot_folder = join(MOT_FORMAT_DIR, split)
    root_raw_folder = join(RAW_DIR, split)
    detection_folder = join(DATA_DIR, "detections", split) # for npy files
    os.makedirs(detection_folder, exist_ok=True)



    for ann in tqdm(annotations): 
        img_id = ann["image_id"]-1

        file_name = images[img_id]["file_name"]   # e.g. "DJI_0150/img0001.jpg"
        seq_name, img_name = file_name.split('/', 1) # e.g. DJI_0150, img0001.jpg
        # Extract the digits between "img" and ".jpg"
        frame_id_regarding_to_full_video = int(img_name.replace("img", "").split('.')[0]) # e.g. 1

        # detect sequence change 
        if seq_name not in seq_names: 
            if is_open: 
                file.close()

            seq_names.append(seq_name)
            cut_idx = 1
            seq_dir = join(root_mot_folder, f"{seq_name}_cut{cut_idx}")
            det_dir = join(seq_dir, "det" ) 
            img_dir = join(seq_dir, "img1")
            os.makedirs(det_dir, exist_ok=True)
            os.makedirs(img_dir, exist_ok=True)

            det_txt_path = os.path.join(det_dir, "det.txt")

            file = open(det_txt_path, "w")
            seq_detections[(seq_name, cut_idx)] = []
            is_open = True
            prev_frame_id = frame_id_regarding_to_full_video

        # detect frame jump and start new file 
        elif prev_frame_id is not None and frame_id_regarding_to_full_video - prev_frame_id > 5: 
            file.close()
            cut_idx += 1 
            seq_dir = join(root_mot_folder, f"{seq_name}_cut{cut_idx}")
            det_dir = os.path.join(root_mot_folder, f"{seq_name}_cut{cut_idx}", "det" ) 
            img_dir = join(seq_dir, "img1")
            os.makedirs(det_dir, exist_ok=True)
            os.makedirs(img_dir, exist_ok=True)

            det_txt_path = os.path.join(det_dir, "det.txt")

            file = open(det_txt_path, "w")
            seq_detections[(seq_name, cut_idx)] = []

        # Write detection line 
        id = -1 # detection
        x, y, w, h = ann["bbox"]
        score = 1 # annotations, ie ground truth 
        category = ann["category_id"]

        file.write(f"{img_id},{id},{x},{y},{w:.1f},{h:.1f},{score:.3f}, {category}\n")
        seq_detections[(seq_name, cut_idx)].append([img_id, id, x, y, w, h, score, category])

        # copy img file in img1 dir if img file exists in data/raw/{test or train}
        source_base_dir = join(root_raw_folder, "frames")
        source_path = os.path.join(source_base_dir, seq_name, img_name) # e.g. "data/raw/train/frames/DJI_0150/img0001.jpg"

        destination_dir = img_dir
        destination_path = join(img_dir, img_name )

        if copy_images == True: 
            if os.path.exists(source_path):
                # The file exists, so we perform the copy
                try:
                    shutil.copy2(source_path, destination_path)
                    # print(f"✅ Successfully copied: {source_path} to {destination_dir}")
                except Exception as e:
                    print(f"❌ Error copying file: {e}")
            # else:
            #     # The file does not exist at the expected location
            #     print(f"⚠️ Source file not found: {source_path}. Nothing was copied.")

        # Update previous frame id
        prev_frame_id = frame_id_regarding_to_full_video

    # close last file 
    if is_open:
        file.close()

    if save_npy: 
        # --- Save each sequence as .npy ---

        for (seq_name, cut_idx), det_list in seq_detections.items():
            det_array = np.array(det_list, dtype=float)
            save_path = os.path.join(detection_folder, f"{seq_name}_cut{cut_idx}.npy")
            np.save(save_path, det_array)

def get_first_element(file_path): 
    with open(file_path, 'r') as file:
        # Lire la première ligne du fichier
        first_line = file.readline()
        
        # 1. Nettoyer les espaces (s'il y en a) et séparer la ligne par la virgule (',')
        elements = first_line.strip().split(',')
        
        # 2. Récupérer le premier élément (index 0)
        # On utilise .strip() à nouveau juste au cas où il y aurait des espaces autour de 366
        first_element = elements[0].strip()

        return int(first_element) # to return an int and not a string, usefull to access list elements

def get_number_of_line(file_path): 

    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            # Lit toutes les lignes et les stocke dans une liste
            lines = file.readlines()
            
            # Utilise la fonction len() sur la liste de lignes
            line_count = len(lines)
            
            return line_count
        
    except FileNotFoundError:
        print(f"Erreur : Le fichier '{file_path}' n'a pas été trouvé.")

def create_seqinfo(images, seq_dir, print_infos=False): 
    "create seqinfo.ini into seq_dir using det.txt and images from json infos"

    det_path = join(seq_dir, "det", "det.txt")

    seq_name = os.path.basename(seq_dir) # name of the video / sequence
    seqLenght = get_number_of_line(det_path) # lenght of the sequence 
    fps = 6 # 30 fps resampling garde 1 img sur 5 -> 30/5 = 6 fps

    # get image dim (w, h)
    id = get_first_element(det_path) # id of one of the image of the video 
    image = images[id]
    w = image["width"]
    h = image["height"]

    if print_infos == True: 
        print(f"seqname:{seq_name}, seqLenght:{seqLenght}, w:{w}, h:{h}")

    content = f"""[Sequence]
name={seq_name}
imDir=img1
frameRate={fps}
seqLength={seqLenght}
imWidth={w}
imHeight={h}
imExt=.jpg
    """
    with open(os.path.join(seq_dir, "seqinfo.ini"), "w") as f:
        f.write(content)

def generate_all_seqinfo(split, print_infos = False): 
    "goal is to iterate on all sequences from split to create seqinfo into seqdir"
    "split should be train or split"

    if split == "train":
        json_path = TRAIN_JSON
    elif split == "test": 
        json_path = TEST_JSON

    data = load_json(json_path)
    images = data["images"] # all images from data json 

    # 1. Define the path to your parent 'train' folder
    split_folder_path = join(MOT_FORMAT_DIR, split)

    # Check if the 'train' directory actually exists
    if not os.path.isdir(split_folder_path):
        print(f"Error: The directory '{split_folder_path}' was not found.")
    else:
        # Get a list of all files and directories inside 'train'
        for item_name in tqdm(os.listdir(split_folder_path)):
            
            # 2. Construct the full path to the item
            full_item_path = os.path.join(split_folder_path, item_name)
            
            # 3. Check if the item is a directory (i.e., a seq_dir)
            if os.path.isdir(full_item_path):
                
                # Now, 'full_item_path' is the seq_dir you wanted to loop on
                seq_dir = full_item_path 

                if print_infos == True: 
                    print(f"Processing sequence directory: {seq_dir}")
                create_seqinfo(images, seq_dir)

def main(): 
    create_detections(TRAIN_JSON, copy_images=True, save_npy=True)
    create_detections(TEST_JSON, copy_images=True, save_npy=True)

    generate_all_seqinfo("train")
    generate_all_seqinfo("test", print_infos=False)

if __name__ == "__main__": 
    main()












