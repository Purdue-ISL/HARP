import sys
import os

cwd = os.getcwd()
sys.path.append(cwd + "/utils")
from utils.args_parser import prepare_props
from utils.build_dataset_within_cluster import DM_Dataset_within_Cluster
from utils.misc import find_best_model, move_to_device
from utils.training_utils import loss_mlu, train_harp

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from frameworks.harp_system import HARP

device = torch.device('cuda' if  torch.cuda.is_available() else 'cpu')
props = prepare_props(sys.argv[1:])


if props.mode.lower() == "train":
    train_harp({}, props)

elif props.mode.lower() == "test": #test
    model_path = find_best_model(props)
    cluster = props.test_cluster
    print(f"Testing {model_path.split('/')[-1]} on cluster {cluster} of topology {props.topo} with failure_id {props.failure_id}")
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
                
                # If prediction is on, feed the predicted matrix. Otherwise, feed the actual matrix as predicted matrix
                tms_pred = tms_pred.to(device=device) if props.pred else tms
                predicted = model(props, node_features, test_dataset.edge_index, capacities,
                        test_dataset.padded_edge_ids_per_path, tms, tms_pred, test_dataset.edges_to_paths,
                        test_dataset.edge_ids_dict_tensor, test_dataset.original_pos_edge_ids_dict_tensor)
                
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
