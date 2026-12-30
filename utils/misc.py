"""Helpers for settings, devices, and the files of saved models."""
import copy
import glob
from argparse import Namespace


def move_to_device(dictionary, device="cpu"):
    for key in dictionary.keys():
        dictionary[key] = dictionary[key].to(device)
    return dictionary


def update_props_from_config(config: dict, props: Namespace) -> Namespace:
    props_ray_tune = copy.deepcopy(props)
    for key, value in config.items():
        if not hasattr(props, key):
            raise ValueError(f"Unknown hyperparameter: {key}")
        setattr(props_ray_tune, key, value)
    
    return props_ray_tune


def get_model_folder(props: Namespace) -> str:
    return f"models/{props.topo}_pred_{props.pred}_{props.num_paths_per_pair}sp"


def get_model_path(props: Namespace) -> str:
    """Where training saves its model, without "_<validation loss>.pkl". The name has every hyperparameter."""
    name = (f"HARP_lr{float(props.lr)}_bs{props.batch_size}_gnn{props.num_gnn_layers}_tf{props.num_transformer_layers}"
            f"_heads{props.num_heads}_mlp{props.num_mlp1_hidden_layers}-{props.num_mlp2_hidden_layers}"
            f"_drop{float(props.dropout)}_raus{props.num_for_loops}_meta{props.meta_learning}_seed{props.seed}")
    return f"{get_model_folder(props)}/{name}"


def find_best_model(props: Namespace) -> str:
    """The model with the lowest validation loss among those saved for this topology. The loss ends the file name."""
    paths = glob.glob(f"{get_model_folder(props)}/*.pkl")
    if not paths:
        raise FileNotFoundError(f"No model in {get_model_folder(props)}. Train one first.")
    return min(paths, key=lambda path: float(path.removesuffix(".pkl").split("_")[-1]))
