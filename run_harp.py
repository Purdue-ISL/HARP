import sys
import os

cwd = os.getcwd()
sys.path.append(cwd + "/utils")
from utils.args_parser import parse_args
from utils.build_dataset_within_cluster import DM_Dataset_within_Cluster
from utils.training_utils import create_dataloaders, validate, loss_mlu, move_to_device, train

import torch
device = torch.device('cuda' if  torch.cuda.is_available() else 'cpu')
from torch.utils.data import DataLoader
from tqdm import tqdm
from frameworks.harp_system import HARP
import copy

# Arguments that define HARP's architecture and its number of RAUs. They are saved with the weights, and testing
# uses the saved values instead of the command-line ones. Only --num_for_loops, if given, is kept when testing.
ARCH_KEYS = ["num_gnn_layers", "num_transformer_layers", "num_heads",
             "num_mlp1_hidden_layers", "num_mlp2_hidden_layers", "dropout", "num_for_loops"]

props = parse_args(sys.argv[1:])
props.device = device
props_geant = copy.deepcopy(props)
model_path = f"models/HARP_{props.topo}_pred_{props.pred}_{props.num_paths_per_pair}sp.pkl"

if props.dtype.lower() == "float32":
    props.dtype = torch.float32
elif props.dtype.lower() == "float16":
    props.dtype = torch.bfloat16
else:
    print("Only float32 and float16 are allowed")
    exit(1)


# Retrieve batch size and number of epochs
batch_size = props.batch_size
n_epochs = props.epochs

    
if props.mode.lower() == "train":
    os.makedirs("models", exist_ok=True)
    torch.manual_seed(props.seed)
    if props.num_for_loops is None:
        props.num_for_loops = 3
    # Instaniate HARP
    model = HARP(props)
    model = model.to(device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=props.lr)

    
    if props.meta_learning:
        print("Meta-Training HARP")
        rau = 7
        props_geant.topo = "geant"
        props_geant.num_paths_per_pair = 8
        props_geant.train_clusters = [0]
        props_geant.train_start_indices = [0]
        props_geant.train_end_indices = [6464]
        props_geant.epochs = 10
        props_geant.batch_size = 32
        props_geant.dynamic = 0
        props_geant.num_for_loops = rau
        props_geant.device = device
        props_geant.dtype = props.dtype
        geant_optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        geant_ds_list, geant_dl_list = create_dataloaders(props_geant, props_geant.batch_size, training = True, shuffle = True)
        for i in range(props_geant.epochs):
            train(model, props_geant, geant_ds_list, geant_dl_list, geant_optimizer, i, props_geant.epochs)
        print("Meta-Training Done")


    ds_list, dl_list = create_dataloaders(props, batch_size, training = True, shuffle = True)
    val_ds_list, val_dl_list = create_dataloaders(props, batch_size, training = False, shuffle = False)
    
    
    # Train harp for #n_epochs, and keep the model of the epoch with the best validation loss
    best_val_loss = float("inf")
    for epoch in range(n_epochs):
        model.train()
        train(model, props, ds_list, dl_list, optimizer, epoch, n_epochs)
        # Iterate over validation clusters
        model.eval()
        val_cluster_losses = []
        for i in range(len(val_ds_list)):
            val_dataset = val_ds_list[i]
            val_dl = val_dl_list[i]
            val_dataset.edges_to_paths = val_dataset.edges_to_paths.to(device=props.device)
            val_dataset.padded_edge_ids_per_path = val_dataset.padded_edge_ids_per_path.to(device=props.device)
            move_to_device(val_dataset.edge_ids_dict_tensor, props.device)
            move_to_device(val_dataset.original_pos_edge_ids_dict_tensor, props.device)
            val_norm_mlu = validate(model, props, val_dataset, val_dl)
            val_avg_loss = sum(val_norm_mlu)/len(val_norm_mlu)
            val_cluster_losses.append(val_avg_loss)
            print(f"Validation Avg loss: {round(val_avg_loss, 5)}")
            
            val_dataset.edges_to_paths = val_dataset.edges_to_paths.to(device="cpu")
            val_dataset.padded_edge_ids_per_path = val_dataset.padded_edge_ids_per_path.to(device="cpu")
            move_to_device(val_dataset.edge_ids_dict_tensor, "cpu")
            move_to_device(val_dataset.original_pos_edge_ids_dict_tensor, "cpu")
        
        # Every cluster counts equally, whatever its number of snapshots
        val_loss = sum(val_cluster_losses)/len(val_cluster_losses)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"config": {key: getattr(props, key) for key in ARCH_KEYS}, "state_dict": model.state_dict()},
                       model_path)
            print(f"Saved the model of epoch {epoch+1}. Average over validation clusters: {round(val_loss, 5)}")
        
elif props.mode.lower() == "test": #test
    cluster = props.test_cluster
    start = props.test_start_idx
    end = props.test_end_idx
    test_dataset = DM_Dataset_within_Cluster(props, cluster, start, end)
    test_dl = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0) # all snapshots are already in memory
    test_dataset.edges_to_paths = test_dataset.edges_to_paths.to(device=props.device)
    test_dataset.padded_edge_ids_per_path = test_dataset.padded_edge_ids_per_path.to(device)
    move_to_device(test_dataset.edge_ids_dict_tensor, props.device)
    move_to_device(test_dataset.original_pos_edge_ids_dict_tensor, props.device)
    # Load the model. The saved architecture overrides the command-line arguments.
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    for key, value in ckpt["config"].items():
        if key == "num_for_loops" and props.num_for_loops is not None:
            continue
        setattr(props, key, value)
    if props.num_for_loops is None:
        raise ValueError("This model was saved without its number of RAUs. Pass --num_for_loops.")
    model = HARP(props)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device=device)
    model.eval()
    
    with torch.no_grad():
        with tqdm(test_dl) as tests:
            test_losses = []
            file = open(f"results/{props.topo}/{props.num_paths_per_pair}sp/{props.test_cluster}/harp_values_{cluster}_failure_id_{props.failure_id}.txt", 'w')
            for inputs in tests:
                node_features, capacities, tms, tms_pred, opt = inputs
                node_features = node_features.to(device=device)
                capacities = capacities.to(device=device)
                tms = tms.to(device=device)
                opt = opt.to(device=device)
                
                # If prediction is on, feed the predicted matrix
                if props.pred:
                    tms_pred = tms_pred.to(device=device)
                    
                    predicted = model(props, node_features, test_dataset.edge_index, capacities,
                            test_dataset.padded_edge_ids_per_path,
                            tms, tms_pred, test_dataset.edges_to_paths, test_dataset.edge_ids_dict_tensor, test_dataset.original_pos_edge_ids_dict_tensor)

                # If prediction is off, feed the actual matrix as predicted matrix
                else:
                    predicted = model(props, node_features, test_dataset.edge_index, capacities,
                            test_dataset.padded_edge_ids_per_path,
                            tms, tms, test_dataset.edges_to_paths, test_dataset.edge_ids_dict_tensor, test_dataset.original_pos_edge_ids_dict_tensor)
                
                test_loss, test_loss_value = loss_mlu(predicted, opt)
                test_losses.append(test_loss_value)
                file.write(str(test_loss_value) + "\n")
            avg_loss = sum(test_losses) / len(test_losses)
            print(f"Test Error: \nAvg loss: {avg_loss:>8f} \n")
            file.close()
            
            with open(f"results/{props.topo}/{props.num_paths_per_pair}sp/{props.test_cluster}/harp_stats_{cluster}_failure_id_{props.failure_id}.txt", 'w') as f:
                import statistics
                dists = [float(v) for v in test_losses]
                dists.sort()
                f.write('Average: ' + str(statistics.mean(dists)) + '\n')
                f.write('Median: ' + str(dists[int(len(dists) * 0.5)]) + '\n')
                f.write('25TH: ' + str(dists[int(len(dists) * 0.25)]) + '\n')
                f.write('75TH: ' + str(dists[int(len(dists) * 0.75)]) + '\n')
                f.write('90TH: ' + str(dists[int(len(dists) * 0.90)]) + '\n')
                f.write('95TH: ' + str(dists[int(len(dists) * 0.95)]) + '\n')
                f.write('99TH: ' + str(dists[int(len(dists) * 0.99)]) + '\n')
                f.write('100TH: ' + str(dists[int(len(dists)-1)]) + '\n')
