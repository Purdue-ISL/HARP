from concurrent.futures import ThreadPoolExecutor
from utils.snapshot_utils import Read_Snapshot
from utils.cluster_utils import Cluster_Info
from torch.utils.data import Dataset
import numpy as np
import os
import pickle

class DM_Dataset_within_Cluster(Dataset):
    """
    Snapshots start:end of a cluster. In training, each snapshot is read from disk only when it is requested.
    In testing, all snapshots are read at once, so a slow disk can't stall the run.
    """
    def __init__(self, props, cluster, start, end):
        self.props = props
        self.cluster = cluster
        self.parent_dir_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        self.results_path = f"{self.parent_dir_path}/results/{self.props.topo}/{props.num_paths_per_pair}sp/{self.cluster}"
        filenames = np.loadtxt(f"{self.results_path}/filenames.txt", dtype="U", delimiter=",").reshape(-1, 3)
        total = len(filenames)
        filenames = filenames[start:end]
        if len(filenames) == 0:
            raise ValueError(f"No snapshots in range {start}:{end}. Cluster {self.cluster} of {self.props.topo} has {total} snapshots.")
        
        if self.props.failure_id == None:
            file = open(f"{self.results_path}/optimal_values.txt")
            opts = np.loadtxt(file, dtype=np.float32).ravel()
            file.close()
            opts = opts[start:end]
        else:
            file = open(f"{self.results_path}/optimal_values_failure_id_{self.props.failure_id}.txt")
            opts = np.loadtxt(file, dtype=np.float32).ravel()
            file.close()
            if len(opts) == 0:
                raise ValueError(f"Failure {self.props.failure_id} has no optimal values for cluster {self.cluster} of {self.props.topo}. Gurobi found no usable solution for any snapshot.")
                    
        # Under a failure, there can be fewer optimal values than filenames
        num_snapshots = min(len(filenames), len(opts))
        self.filenames = filenames[:num_snapshots]
        self.optimal_values = opts[:num_snapshots]
        
        if not props.dynamic and len(set(self.filenames[:, 0])) > 1:
            if props.mode.lower() == "test":
                raise ValueError("--dynamic 0 reuses the first topology for the whole test, but this cluster has several topology files. Use --dynamic 1.")
            print("Warning: --dynamic 0, but this cluster has several topology files. Only the first one in each batch is used.")
        
        # All snapshots of a cluster share the same tunnels, so one snapshot is enough to build them
        snapshot = self.read_snapshot(num_snapshots - 1)
        cluster_info = Cluster_Info(snapshot, props, self.cluster)
        self.edge_index = cluster_info.sp.get_edge_index().to(props.device)
        pij = cluster_info.compute_ksp_paths(props.num_paths_per_pair, cluster_info.sp.pairs)
        # HARP only multiplies by the transposed matrix, so transpose and sort it once. It stays in float32 for any --dtype:
        # float16 is not supported, and would lose too much precision when summing the traffic of many tunnels.
        self.edges_to_paths = cluster_info.get_paths_to_edges_matrix(pij).t().coalesce()
        self.padded_edge_ids_per_path, self.edge_ids_dict_tensor, self.original_pos_edge_ids_dict_tensor = cluster_info.get_padded_edge_ids_per_path(pij, cluster_info.edges_map)
        self.num_pairs = cluster_info.num_pairs
        
        self.items = None
        if props.mode.lower() == "test":
            # The threads mostly wait for the disk, so there can be more of them than CPU cores
            with ThreadPoolExecutor(32) as pool:
                self.items = list(pool.map(self.load_item, range(num_snapshots)))
        
    def read_snapshot(self, idx):
        topology_filename, pairs_filename, tm_filename = self.filenames[idx]
        return Read_Snapshot(self.props, topology_filename, pairs_filename, tm_filename)
        
    def __len__(self):
        return len(self.filenames)
    
    def __getitem__(self, idx):
        return self.load_item(idx) if self.items is None else self.items[idx]
    
    def load_item(self, idx):
        snapshot = self.read_snapshot(idx)
        tm_pred = snapshot.tm_pred if self.props.pred else snapshot.tm
        return snapshot._node_features, snapshot.capacities, snapshot.tm, tm_pred, self.optimal_values[idx]
