# Vendored from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/datasets/Data_utils.py
#
# Copied rather than reimplemented, so that "our port differs from their code" can never explain a
# gap: the only edits are import paths and the removal of wandb/dotenv. The recipe that runs it is
# `RECIPE` in scripts/train/train_slr.py.
# Behavioural changes are listed here — a silent divergence would reopen the question this
# vendoring exists to close (does our copy behave like theirs?).

import tqdm
import h5py
import pandas as pd


def get_data_from_h5(path: str):
    return h5py.File(path, 'r')


def load_keypoints_reference(landmarks_ref_path: str):
    df_keypoints = pd.read_csv(landmarks_ref_path)
    section_keypoints = (df_keypoints['Section'] + '_' + df_keypoints['Key']).values
    #print(f'section_keypoints : {len(section_keypoints)} -- uniques: {len(set(section_keypoints))}')
    #print('section_keypoints used:')
    #print(section_keypoints)
    symmetric_index = df_keypoints['SymmetricIndex']-1
    return section_keypoints,symmetric_index


def encode_labels(labels):
    unique_labels = sorted(set(labels))
    dict_labels = {label: idx for idx, label in enumerate(unique_labels)}
    inv_dict_labels = {idx: label for label, idx in dict_labels.items()}
    return dict_labels, inv_dict_labels


def get_dataset_from_hdf5(
    path,
    landmarks_ref,
    dict_labels_dataset=None,
    inv_dict_labels_dataset=None,
    use_filter_frames=False,
    min_frames_possible=6
):
    print(f'path                  : {path}')
    print(f'landmarks_ref         : {landmarks_ref}')

    section_keypoints,symmetric_index = load_keypoints_reference(landmarks_ref)

    print('Reading dataset metadata...')
    data = get_data_from_h5(path)
    keys = list(data.keys())

    # Extract all labels and video names
    labels_dataset = []
    video_name_dataset = []

    valid_keys = []

    for key in tqdm.tqdm(keys):
        entry = data[key]
        data_video = entry['data']
        data_label = entry['label'][()].decode('utf-8')
        data_video_name = entry['video_name'][()].decode('utf-8')

        if use_filter_frames:
            if data_video.shape[0] < min_frames_possible:
                continue

        labels_dataset.append(data_label)
        video_name_dataset.append(data_video_name.encode('utf-8'))
        valid_keys.append(key)

    if dict_labels_dataset is None or inv_dict_labels_dataset is None:
        dict_labels_dataset, inv_dict_labels_dataset = encode_labels(labels_dataset)

    #print('Label frequency:')
    #print(dict(Counter(labels_dataset)))


    encoded_dataset = [dict_labels_dataset[label] for label in labels_dataset]
    #print(f'label encoding completed. Total encoded samples: {len(encoded_dataset)}')
    #print(f'total unique labels: {len(dict_labels_dataset)}')

    return (
        data,                # h5py.File object (to access on-demand)
        valid_keys,          # keys for __getitem__
        video_name_dataset,  # just names
        labels_dataset,      # raw labels (for backup or use in logs)
        encoded_dataset,     # labels as integers
        dict_labels_dataset,
        inv_dict_labels_dataset,
        section_keypoints,
        symmetric_index
    )
