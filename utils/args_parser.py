import torch

def add_default_args(parser):
    
    # Topology arguments
    parser.add_argument("--topo", type=str, required=True, help="Name of the topology to be used.")
    parser.add_argument("--weight", type=str, default=None, help="name of metric used to represent weights of the edges.")
    parser.add_argument("--metric", type=str, default="MLU", help="Only supports MLU (Maximum Link Utilization) for now.")
    
    ############ HARP arguments #############
    parser.add_argument('--mode', type=str.lower, choices=["train", "test"], default="train", help="Mode of operation: 'train', 'test'. Default is 'train'.")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs. Default is 1.")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate for the optimizer. Default is 0.001.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for training and validation. Default is 1.")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of background processes that read snapshots. 0 reads them in the main process. Default is 4.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the initial weights and the order of the training batches. Default is 0.")
    parser.add_argument("--num_paths_per_pair", type=int, default=8, help="Number of paths per pair of nodes. Default is 8.")
    parser.add_argument("--framework", type=str.lower, choices=["harp", "gurobi"], default="harp", help="Framework to be used. Default is 'harp'.")
    parser.add_argument("--num_transformer_layers", type=int, default=2, help="Number of Transformer layers. Default is 2.")
    parser.add_argument("--num_heads", type=int, default=0, help="Number of attention heads in the Transformer. Default is 0.")
    parser.add_argument("--num_gnn_layers", type=int, default=3, help="Number of GNN layers. Default is 3.")
    parser.add_argument("--num_mlp1_hidden_layers", type=int, default=2, help="Number of hidden layers in the first MLP. Default is 2.")
    parser.add_argument("--num_mlp2_hidden_layers", type=int, default=2, help="Number of hidden layers in the second MLP. Default is 2.")
    parser.add_argument("--dropout", type=float, default=0, help="Dropout rate for the transformer. Default is 0.")
    parser.add_argument("--num_for_loops", type=int, default=None, help="Number of RAUs for HARP. Default is 3 in training, and the number used in training when testing.")
    parser.add_argument("--failure_id", type=int, default=None, help="ID of the failure scenario to simulate. Optional, defaults to None.")
    parser.add_argument("--dynamic", type=int, choices=[0, 1], default=1, help="Flag to indicate if the topology is dynamic. Default is 1 (True).")
    parser.add_argument("--dtype", type=str.lower, choices=["float32", "float16"], default="float32", help="Data type for computations. Default is 'float32'. You can also use float16 corresponding to bfloat16")
    
    parser.add_argument("--train_start_indices", type=int, nargs="+", help="HARP: Start indices for training clusters.")
    parser.add_argument("--train_end_indices", type=int, nargs="+", help="HARP: End indices for training clusters.")
    parser.add_argument("--val_start_indices", type=int, nargs="+", help="HARP: Start indices for validation clusters.")
    parser.add_argument("--val_end_indices", type=int, nargs="+", help="HARP: End indices for validation clusters.")
    parser.add_argument("--test_start_idx", type=int, help="HARP: Start index for the test cluster.")
    parser.add_argument("--test_end_idx", type=int, help="HARP: End index for the test cluster.")
    parser.add_argument("--train_clusters", type=int, nargs="+", help="HARP: Cluster IDs to be used for training.")
    parser.add_argument("--val_clusters", type=int, nargs="+", help="HARP: Cluster IDs to be used for validation.")
    parser.add_argument("--test_cluster", type=int, help="HARP: Cluster ID to be used for testing.")
    parser.add_argument("--opt_start_idx", type=int, help="Gurobi: Start index for optimal computation.")
    parser.add_argument("--opt_end_idx", type=int, help="Gurobi: End index for optimal computation.")
    parser.add_argument("--checkpoint", type=int, choices=[0, 1], default=0, help="Flag to indicate if checkpoint is used. Default is 0 (False).")
    parser.add_argument("--meta_learning", type=int, choices=[0, 1], default=0, help="Flag to indicate if meta-learning is used. Default is 0 (False).")
    
    # Hyperparameter search arguments
    parser.add_argument("--num_hp_trials", type=int, default=24, help="tune_harp.py: Number of hyperparameter sets to try, for each grid_search value if there are any. Default is 24. Ignored if no setting is random.")
    parser.add_argument("--gpus_per_trial", type=float, default=0.5, help="tune_harp.py: GPU share of each trial, e.g., 0.25 runs 4 trials per GPU. Default is 0.25.")
    parser.add_argument("--search_name", type=str, default=None, help="tune_harp.py: Name of a stopped search to continue, e.g., trial_2026-12-28_21-09-09.")
    
    # Prediction arguments
    parser.add_argument("--pred", type=int, choices=[0, 1], default=0, help="Flag to indicate if predicted TMs are used. Default is 0 (False).")
    parser.add_argument("--pred_type", type=str, default="esm", help="Type of predicted TMs to be used. Default is 'esm'.")
    
    return parser
    
def parse_args(args):
    import argparse
    parser = argparse.ArgumentParser()
    parser = add_default_args(parser)
    args_ = parser.parse_args(args)
    
    # Each cluster needs its own start and end index
    for split in ["train", "val"]:
        names = [f"{split}_clusters", f"{split}_start_indices", f"{split}_end_indices"]
        lengths = [len(getattr(args_, name) or []) for name in names]
        if len(set(lengths)) > 1:
            parser.error(f"--{names[0]}, --{names[1]} and --{names[2]} need the same number of values, got {lengths}.")
        
    return args_

def prepare_props(args):
    props = parse_args(args)
    props.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    props.dtype = {"float32": torch.float32, "float16": torch.bfloat16}[props.dtype]
    if props.mode == "train" and props.num_for_loops is None:
        props.num_for_loops = 3
    return props