import os 
import json 
from os.path import join
import numpy as np 
from project.config import MOT_FORMAT_DIR, DATA_DIR

import configparser

# TO SELECT ALL SEQUENCES LONGER THAN MIN_DURATION, TO BE DONE ONLY ONCE AFTER runnning 0_create_mot_format.py
MIN_DURATION = 60 

def create_dict_of_sequences(): 
    # Paths to your data
    train_dir = os.path.join(MOT_FORMAT_DIR, "train")
    test_dir = os.path.join(MOT_FORMAT_DIR, "test")

    # Collect folder names only
    train_folders = sorted(
        f for f in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, f))
    )
    test_folders = sorted(
        f for f in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, f))
    )

    # Build structure
    data = {
        'train': train_folders,
        'test': test_folders
    }
    return data


def read_seqLength(file):   
    config_ini = configparser.ConfigParser()
    config_ini.read(file)

    # extraire le frame rate et la lon,geur de sequences pour end éduire la durée de la séquence 
    try:
        seq_length = config_ini.getint('Sequence', "seqLength")
        frameRate = config_ini.getint('Sequence', "frameRate")

        # conversion en secondes: 
        seq_length_seconds = seq_length / frameRate

        return seq_length_seconds
    
    except configparser.NoSectionError:
        print(f"Erreur : La section [Sequence] n'a pas été trouvée.")
    except configparser.NoOptionError:
        print(f"Erreur : Une des clés n'a pas été trouvée dans la section [Sequence].")
    except ValueError:
        print("Erreur : La valeur de seqLength n'est pas un nombre valide.")


def get_selected_folders(sequences, split, min_duration = MIN_DURATION): 
    selected_folders = []
    non_selected_folders = []

    for seq in sequences: 
        seqinfo_path = join(MOT_FORMAT_DIR, split, seq, "seqinfo.ini" )
        seqLength = read_seqLength(seqinfo_path)
        if seqLength >= min_duration: 
            selected_folders.append(seq)
        else: 
            non_selected_folders.append(seq)
    return selected_folders


def main(): 
    # create  a dcit with all possible sequences 
    dict_of_sequences = create_dict_of_sequences()

    # list of sequences in train and test split
    train_seq = dict_of_sequences["train"]
    test_seq = dict_of_sequences["test"]

    # keep only sequences for which duration >= min_duration
    selected_train_folders = get_selected_folders(train_seq, "train")
    selected_test_folders = get_selected_folders(test_seq, "test")

    # create selected_sequences dict 
    data = {"train":selected_train_folders, "test": selected_test_folders} 

    # Save as Python file at data/selected_sequences.py
    output_path = join(DATA_DIR, "selected_sequences.py")
    with open(output_path, "w") as f:
        f.write(f"sequences = {json.dumps(data, indent=4)}\n")

    print(f"✅ Saved to {output_path}")


if __name__ == "__main__": 
    main()
