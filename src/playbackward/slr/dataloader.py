# Vendored from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/datasets/DataLoaderFactory.py
#
# Copied rather than reimplemented, so that "our port differs from their code" can never explain a
# gap: the only edits are import paths and the removal of wandb/dotenv. The recipe that runs it is
# `RECIPE` in scripts/train/train_slr.py.
# Behavioural changes are listed here — a silent divergence would reopen the question this
# vendoring exists to close (does our copy behave like theirs?).

# data_loader_factory.py

from .dataset import SignertDataset
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from .dataset import SignertDataset
from .augmentations.gaussian_noise import GaussianNoise
from torchvision import transforms
from collections import Counter
import json
import torch


from torch.nn.utils.rnn import pad_sequence

PAD_IDX = 0
flag_padding = True
args_global = None
MAX_SEQ_TRAINING = 300 #because of OOM harward limit


def pad_sequence_gcn(keypoints, train: bool = True):
    """`pose_tgcn*` / `gcn_bert*` want a fixed 50-frame window. `train` decides how it is chosen.

    DIVERGENCE FROM THE VENDORED PIPELINE, see docs/paper/protocol.md. The crop
    start was `torch.randint` unconditionally, and `collate_fn` is shared by the train, val and test
    loaders -- so validation scored a DIFFERENT random window every epoch. Three consequences, all
    of them silent: `best["top1"]` is a maximum over ~2000 noisy epochs and is biased upward by the
    crop noise, and the bias grows with `--epochs`; the dumped `_val_logits.npy` / `_rev_logits.npy`
    correspond to one unreproducible draw; and `same_top1_rate` for those two backbone-table rows
    carries crop noise the transformer rows do not, so the rows are not comparable.

    Training keeps the random crop -- it is a legitimate temporal augmentation, and a centred one
    would change what the vendored recipe trains on. Evaluation takes the CENTRED window, which is
    deterministic and is the same window every epoch.
    """
    fixed_len = 50
    batch_size = len(keypoints)
    device = keypoints[0].device
    dtype = keypoints[0].dtype
    padded = torch.full((batch_size, fixed_len, 96, 2), PAD_IDX, device=device, dtype=dtype)

    for i, seq in enumerate(keypoints):
        L = seq.size(0)
        if L >= fixed_len:
            start = (torch.randint(0, L - fixed_len + 1, (1,), device=device).item() if train
                     else (L - fixed_len) // 2)
            padded[i] = seq[start:start + fixed_len]
        else:
            padded[i, :L] = seq

    return padded


def apply_padding(keypoints, train: bool = True):
    global flag_padding, args_global
    # keypoints is a list of [seq_len, 96, 2]
    if args_global.model_name in ["pose_tgcn","pose_tgcn_v2", "gcn_bert", "gcn_bert2","gcn_bert_paper","gcn_bert_v3"]:
        keypoints = pad_sequence_gcn(keypoints, train=train)
    else:
        keypoints = pad_sequence(keypoints, batch_first=True, padding_value=PAD_IDX)
    # keypoints: [batch, max_seq_len, 96, 2]
    keypoints = keypoints.flatten(start_dim=2).float()  # [batch, max_seq_len, 192]
    if keypoints.shape[1]>MAX_SEQ_TRAINING:
        keypoints = keypoints[:,:MAX_SEQ_TRAINING,:]
    # Padding mask: True where there is padding
    padding_mask = (keypoints == PAD_IDX).all(dim=2)  # [batch, max_seq_len]

    """
    if flag_padding:
        print("\nPadding masks (primeros 4 ejemplos):")
        for i in range(min(4, padding_mask.size(0))):
            print(padding_mask[i, :].tolist())
        flag_padding = False
    """
    return keypoints, padding_mask


def eval_collate(batch):
    """`collate_fn` with the deterministic window. Named rather than a lambda so DataLoader workers
    can pickle it."""
    return collate_fn(batch, train=False)


def collate_fn(batch, train: bool = True):
    depth_maps, labels, video_names, indexes_videos = zip(*batch)
    depth_maps,  depth_masks   = apply_padding(depth_maps, train=train)
    labels   = torch.tensor(labels, dtype=torch.long).to(depth_maps.device)
    return depth_maps,depth_masks, labels, video_names, list(indexes_videos)



def prepare_datasets(args, transform=None,g=None,device=None):
    global  args_global
    args_global = args
    transform = transforms.Compose([GaussianNoise(args.gaussian_mean, args.gaussian_std)])

    transform_train = transform if bool(args.train_augmentation) else None

    print("args.train_balance:",args.train_balance)
    train_set = SignertDataset(args.training_set_path, 
                            transform=transform_train, 
                            has_augmentation=bool(args.train_balance),
                            factor=args.train_factor_balance,
                            args = args,device=device)




    # List of the most frequent classes
    class_counts = Counter(train_set.labels)
    if args.curriculum_inv:
        sorted_classes = [c for c, _ in sorted(class_counts.items(), key=lambda x: x[1])]  # menos frecuentes primero
    else:
        sorted_classes = [c for c, _ in class_counts.most_common()]

    # Define curriculum stages based on number of classes and training epochs
    total_epochs = args.epochs
    num_classes = args.num_classes

    # Safely compute epoch thresholds to avoid zero-epoch intervals
    def safe_epoch(x): return max(1, int(total_epochs * x))

    """
    schedule = [
        (safe_epoch(1/6), set(sorted_classes[:max(1, num_classes // 16)])),  # ~16.7% of training: rarest classes
        (safe_epoch(2/6), set(sorted_classes[:max(1, num_classes // 8)])),   # ~33.3%: add more rare classes
        (safe_epoch(3/6), set(sorted_classes[:max(1, num_classes // 4)])),   # ~50%: lower half of class freq
        (safe_epoch(4/6), set(sorted_classes[:max(1, num_classes // 2)])),   # ~66.7%: top half
        (total_epochs,      set(sorted_classes))                             # 100%: full set for final training
    ]
    """

    schedule = [
        (safe_epoch(1/6), set(sorted_classes[:max(1, num_classes // 50)])),  # ~16.7% of training: rarest classes
        (safe_epoch(2/6), set(sorted_classes[:max(1, num_classes // 10)])),   # ~33.3%: add more rare classes
        (safe_epoch(3/6), set(sorted_classes[:max(1, num_classes // 4)])),   # ~50%: lower half of class freq
        (safe_epoch(4/6), set(sorted_classes[:max(1, num_classes // 2)])),   # ~66.7%: top half
        (total_epochs,      set(sorted_classes))                             # 100%: full set for final training
    ]

    if args.validation_set_path:

        transform_val = transform if bool(args.val_augmentation) else None
        val_set    = SignertDataset(args.validation_set_path, 
                                    transform=transform_val,
                                    factor=args.val_factor_balance,
                                    dict_labels_dataset     = train_set.dict_labels_dataset,
                                    inv_dict_labels_dataset = train_set.inv_dict_labels_dataset,
                                    has_augmentation=False,
                                   args=args,device=device)
        #val_loader = SpoterDataLoader(val_set, shuffle=False, generator=g, batch_size=args.batch_size, num_workers=args.num_workers)
        val_loader = DataLoader(val_set, shuffle=False, generator=g, batch_size=args.batch_size, num_workers=args.num_workers,
        collate_fn=eval_collate, pin_memory=True,persistent_workers=args.num_workers > 0,
        **({'prefetch_factor': 2} if args.num_workers > 0 else {}))

    else:
        val_loader = None

    # Testing set
    if args.testing_set_path:
        transform_test = transform if bool(args.test_augmentation) else None
        eval_set = SignertDataset(args.testing_set_path, 
                                transform=transform_test,
                                factor=args.test_factor_balance,
                                dict_labels_dataset= train_set.dict_labels_dataset,
                                inv_dict_labels_dataset = train_set.inv_dict_labels_dataset,
                                has_augmentation=False,#bool(args.test_augmentation),
                                 args = args,device=device)
        #eval_loader = SpoterDataLoader(eval_set, shuffle=False, generator=g, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
        eval_loader = DataLoader(eval_set, shuffle=False, generator=g, batch_size=args.batch_size, num_workers=args.num_workers,
        collate_fn=eval_collate, pin_memory=True,persistent_workers=args.num_workers > 0,
        **({'prefetch_factor': 2} if args.num_workers > 0 else {}))
    else:
        eval_loader = None



    train_loader = DataLoader(train_set, shuffle=True, generator=g, batch_size=args.batch_size,
                            num_workers=args.num_workers,
                            collate_fn = collate_fn, pin_memory=True,persistent_workers=args.num_workers > 0,
    **({'prefetch_factor': 2} if args.num_workers > 0 else {}))


    class_weight = None
    if args.loss_weighted_factor!=0:
        # CLASS WEIGHT
        #if eval_loader is not None:
        #    print("eval_set.factors",len(eval_set.factors))
        #    class_weight = [eval_set.factors[i]**args.loss_weighted_factor for i in range(args.num_classes)]
        #    min_factor = sum(class_weight) # the sum does not matter: it is normalised 
        #    class_weight = [value/min_factor for value in class_weight]
        #    name_factors = {eval_set.inv_dict_labels_dataset[i]:value for i, value in enumerate(class_weight)}
        # DIVERGENCE FROM THE VENDORED PIPELINE, see docs/paper/protocol.md.
        #
        # The weights come from TRAIN, unconditionally. This branch used to prefer `val_set.factors`
        # whenever a validation loader existed -- which is always -- so the validation split's class
        # frequencies entered the training objective. `RECIPE["loss_weighted_factor"] = 2` is on by
        # default, so every pose run this repo has produced trained with it.
        #
        # It is a leak in kind and it is also noise in practice: `factors = int(max_freq/count+0.5)`
        # is computed on 3-7 clips per class on ASLCitizen100 val against 13-24 in train, giving
        # per-class weights 0.17x to 2.67x the train-derived ones, and on ASLCitizen2731 the val
        # count falls to 1-3 clips so the vector is mostly quantisation.
        print("train_set.factors",len(train_set.factors))
        class_weight = [train_set.factors[i]**args.loss_weighted_factor for i in range(args.num_classes)]
        min_factor = sum(class_weight) # the sum does not matter: it is normalised
        class_weight = [value/min_factor for value in class_weight]
        name_factors = {train_set.inv_dict_labels_dataset[i]:value for i, value in enumerate(class_weight)}
            
        print("name_factors:")
        print(json.dumps(name_factors, indent=4))
        print("\\\\\\"*20)
        print("class_weight:",class_weight)

    return train_set,train_loader,val_set, val_loader,eval_set, eval_loader,class_weight