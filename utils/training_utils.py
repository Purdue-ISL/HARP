import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from utils.build_dataset_within_cluster import DM_Dataset_within_Cluster
from utils.misc import get_model_path, move_to_device, update_props_from_config
from frameworks.harp_system import HARP
import copy
import os
from argparse import Namespace

# Arguments that define HARP's architecture and its number of RAUs. They are saved with the weights, and testing
# uses the saved values instead of the command-line ones. Only --num_for_loops, if given, is kept when testing.
ARCH_KEYS = ["num_gnn_layers", "num_transformer_layers", "num_heads",
             "num_mlp1_hidden_layers", "num_mlp2_hidden_layers", "dropout", "num_for_loops"]

def loss_mlu(y_pred_batch, y_true_batch):
    losses = []
    loss_vals = []
    batch_size = y_pred_batch.shape[0]
    for i in range(batch_size):
        y_pred = y_pred_batch[[i]]
        opt = y_true_batch[[i]]
        max_cong = torch.max(y_pred)
        loss = 1.0 - max_cong if max_cong.item() == 0.0 else max_cong/max_cong.item()
        loss_val = 1.0 if opt == 0.0 else max_cong.item() / opt.item()
        losses.append(loss)
        loss_vals.append(loss_val)
    ret = sum(losses) / len(losses)
    ret_val = sum(loss_vals) / len(loss_vals)
    return ret, ret_val

def create_dataloaders(props, batch_size_dl, training = True, shuffle = True):
    ds_list = []
    dl_list = []
    if training:
        clusters = props.train_clusters
        start_indices = props.train_start_indices
        end_indices = props.train_end_indices
    else:
        clusters = props.val_clusters
        start_indices = props.val_start_indices
        end_indices = props.val_end_indices
    for clstr, start, end in zip(clusters, start_indices, end_indices):
        dataset = DM_Dataset_within_Cluster(props, clstr, start, end)
        dl = DataLoader(dataset, batch_size=batch_size_dl, shuffle = shuffle, num_workers=props.num_workers)
        ds_list.append(dataset)
        dl_list.append(dl)
    
    return ds_list, dl_list

def train(model, props, train_ds_list, train_dl_list, optimizer, epoch, n_epochs):
    for i in range(len(train_ds_list)):
        train_dataset = train_ds_list[i]
        train_dl = train_dl_list[i]
        train_dataset.edges_to_paths = train_dataset.edges_to_paths.to(device=props.device)
        train_dataset.padded_edge_ids_per_path = train_dataset.padded_edge_ids_per_path.to(device=props.device)
        move_to_device(train_dataset.edge_ids_dict_tensor, props.device)
        move_to_device(train_dataset.original_pos_edge_ids_dict_tensor, props.device)
        
        with tqdm(train_dl) as tepoch:
            epoch_train_loss = []
            loss_sum = loss_count = 0
            for i, inputs in enumerate(tepoch):
                optimizer.zero_grad()
                tepoch.set_description(f"Epoch {epoch+1}/{n_epochs}")
                # Retrieve inputs to HARP
                node_features, capacities, tms, tms_pred, opt = inputs
                
                # If the topology does not change across examples/snapshots (static topology), just take the first example
                if not props.dynamic:
                    node_features = node_features[:1]
                    capacities = capacities[:1]
                    
                node_features = node_features.to(device=props.device)
                capacities = capacities.to(device=props.device)
                tms = tms.to(device=props.device)
                opt = opt.to(device=props.device)
                
                # If prediction is on, feed the predicted matrix. Otherwise, feed the actual matrix as predicted matrix
                tms_pred = tms_pred.to(device=props.device) if props.pred else tms
                predicted = model(props, node_features, train_dataset.edge_index, capacities,
                        train_dataset.padded_edge_ids_per_path,
                        tms, tms_pred, train_dataset.edges_to_paths, train_dataset.edge_ids_dict_tensor, train_dataset.original_pos_edge_ids_dict_tensor)
                
                loss, loss_val = loss_mlu(predicted, opt)
                loss.backward()
                optimizer.step()
                epoch_train_loss.append(loss_val)
                loss_sum += loss_val
                loss_count += 1
                loss_avg = loss_sum / loss_count
                tepoch.set_postfix(loss=loss_avg)
                # if torch.cuda.is_available():
                #     max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
                #     print(f"Max CUDA memory allocated: {max_allocated:.3f} GB")
                    

                
        train_dataset.edges_to_paths = train_dataset.edges_to_paths.to(device="cpu")
        train_dataset.padded_edge_ids_per_path = train_dataset.padded_edge_ids_per_path.to(device="cpu")
        move_to_device(train_dataset.edge_ids_dict_tensor, "cpu")
        move_to_device(train_dataset.original_pos_edge_ids_dict_tensor, "cpu")


def validate(model, props, val_ds_list, val_dl_list):
    """Return the validation loss: the normalized MLU averaged within each cluster, then over the clusters."""
    val_cluster_losses = []
    for val_dataset, val_dl in zip(val_ds_list, val_dl_list):
        val_dataset.edges_to_paths = val_dataset.edges_to_paths.to(device=props.device)
        val_dataset.padded_edge_ids_per_path = val_dataset.padded_edge_ids_per_path.to(device=props.device)
        move_to_device(val_dataset.edge_ids_dict_tensor, props.device)
        move_to_device(val_dataset.original_pos_edge_ids_dict_tensor, props.device)
        
        val_norm_mlu = []
        with torch.no_grad():
            for inputs in tqdm(val_dl):
                node_features, capacities, tms, tms_pred, opt = inputs
                
                # If the topology does not change across examples/snapshots (static topology), just take the first example
                if not props.dynamic:
                    node_features = node_features[:1]
                    capacities = capacities[:1]
                    
                node_features = node_features.to(device=props.device)
                capacities = capacities.to(device=props.device)
                tms = tms.to(device=props.device)
                opt = opt.to(device=props.device)
                
                # If prediction is on, feed the predicted matrix. Otherwise, feed the actual matrix as predicted matrix
                tms_pred = tms_pred.to(device=props.device) if props.pred else tms
                predicted = model(props, node_features, val_dataset.edge_index, capacities,
                        val_dataset.padded_edge_ids_per_path, tms, tms_pred, val_dataset.edges_to_paths,
                        val_dataset.edge_ids_dict_tensor, val_dataset.original_pos_edge_ids_dict_tensor)
                
                # One value per snapshot, so a smaller last batch does not count more in the average
                val_norm_mlu += [loss_mlu(predicted[[j]], opt[[j]])[1] for j in range(len(opt))]
        
        val_avg_loss = sum(val_norm_mlu)/len(val_norm_mlu)
        val_cluster_losses.append(val_avg_loss)
        print(f"Validation Avg loss: {round(val_avg_loss, 5)}")
        
        val_dataset.edges_to_paths = val_dataset.edges_to_paths.to(device="cpu")
        val_dataset.padded_edge_ids_per_path = val_dataset.padded_edge_ids_per_path.to(device="cpu")
        move_to_device(val_dataset.edge_ids_dict_tensor, "cpu")
        move_to_device(val_dataset.original_pos_edge_ids_dict_tensor, "cpu")
    
    # Every cluster counts equally, whatever its number of snapshots
    return sum(val_cluster_losses)/len(val_cluster_losses)


def train_and_val(model, props, train_ds_list, train_dl_list, val_ds_list, val_dl_list, optimizer, epoch):
    """Train for one epoch, then return the validation loss."""
    model.train()
    train(model, props, train_ds_list, train_dl_list, optimizer, epoch, props.epochs)
    model.eval()
    return validate(model, props, val_ds_list, val_dl_list)

def meta_train_harp(props: Namespace, model: HARP) -> None:
        props_geant = copy.deepcopy(props)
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
        props_geant.device = props.device
        props_geant.dtype = props.dtype
        geant_optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        geant_ds_list, geant_dl_list = create_dataloaders(props_geant, props_geant.batch_size, training = True, shuffle = True)
        for epoch in range(props_geant.epochs):
            train(model, props_geant, geant_ds_list, geant_dl_list, geant_optimizer, epoch, props_geant.epochs)
        print("Meta-Training Done")

def train_harp(config: dict, props: Namespace, report=None, state=None) -> float:
    torch.manual_seed(props.seed)
    props_ray_tune = update_props_from_config(config, props)
    model_path = get_model_path(props_ray_tune)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model = HARP(props_ray_tune)
    model = model.to(device=props.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=props_ray_tune.lr)
    if props.meta_learning and not state:
        meta_train_harp(props_ray_tune, model)
    
    train_ds_list, train_dl_list = create_dataloaders(props_ray_tune, props_ray_tune.batch_size, training = True, shuffle = True)
    val_ds_list, val_dl_list = create_dataloaders(props_ray_tune, props_ray_tune.batch_size, training = False, shuffle = False)
    
    
    # Train harp for #n_epochs, and keep the model of the epoch with the best validation loss
    best_val_loss = float("inf")
    best_model_path = None
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state['optimizer'])
        starting_epoch = state['epoch'] + 1
        best_val_loss = state['best_val_loss']
        best_model_path = state["best_model_path"]
    else:
        starting_epoch = 0
    for epoch in range(starting_epoch, props_ray_tune.epochs):
        val_loss = train_and_val(model, props_ray_tune, train_ds_list, train_dl_list, val_ds_list, val_dl_list, optimizer, epoch)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Keep only this run's best epoch
            if best_model_path and os.path.exists(best_model_path):
                os.remove(best_model_path)
            best_model_path = f"{model_path}_{best_val_loss:.6f}.pkl"
            torch.save({"config": {key: getattr(props_ray_tune, key) for key in ARCH_KEYS}, "state_dict": model.state_dict()},
                    best_model_path)
            print(f"Saved the model of epoch {epoch+1}. Average over validation clusters: {round(val_loss, 5)}")
        if report:
            state = {"model": model.state_dict(),
                     "optimizer": optimizer.state_dict(),
                     "epoch": epoch,
                     "best_val_loss": best_val_loss,
                     "best_model_path": best_model_path}
            
            report(val_loss, state)

    

    return best_val_loss
