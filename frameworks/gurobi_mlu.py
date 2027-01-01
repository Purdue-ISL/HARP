"""
Computes the optimal MLU of every snapshot in a range of the manifest.

Consecutive snapshots with the same nodes, pairs, and edges form a cluster and share their tunnels.
Results go to results/<topo>/<K>sp/<cluster>/:
- optimal_values.txt: one optimal MLU per line.
- filenames.txt: the snapshot (topology, pairs, traffic matrix) of each line.
- runtime.txt: Gurobi's runtime in seconds for each line.
With --failure_id, only optimal_values_failure_id_<id>.txt and runtime_failure_id_<id>.txt are written.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import numpy as np
from scipy.sparse import csr_matrix
from tqdm import tqdm

from frameworks.mlu_solver import MLUSolver
from utils.args_parser import parse_args
from utils.cluster_utils import Cluster_Info
from utils.snapshot_utils import Read_Snapshot

# Snapshots with a smaller optimal MLU carry almost no traffic and are left out
MIN_MLU = 0.01


class ClusterResults:
    """The output files of one cluster."""

    def __init__(self, folder, failure_id=None):
        folder.mkdir(parents=True, exist_ok=True)
        self.count = 0
        if failure_id is None:
            self.optimal_values = open(folder / "optimal_values.txt", "w")
            self.filenames = open(folder / "filenames.txt", "w")
            self.runtimes = open(folder / "runtime.txt", "w")
        else:
            self.optimal_values = open(folder / f"optimal_values_failure_id_{failure_id}.txt", "w")
            self.filenames = None
            self.runtimes = open(folder / f"runtime_failure_id_{failure_id}.txt", "w")

    def add(self, snapshot_files, mlu, runtime):
        self.optimal_values.write(f"{round(mlu, 9)}\n")
        self.runtimes.write(f"{runtime:.6f}\n")
        if self.filenames:
            self.filenames.write(",".join(snapshot_files) + "\n")
        self.count += 1

    def close(self):
        self.optimal_values.close()
        self.runtimes.close()
        if self.filenames:
            self.filenames.close()


def read_manifest(path, start, end):
    """Return one [topology, pairs, traffic matrix] list of filenames per snapshot in start:end."""
    manifest = np.loadtxt(path, dtype="U", delimiter=",", ndmin=2)
    if len(manifest[start:end]) == 0:
        raise ValueError(f"No snapshots in range {start}:{end}. {path.name} has {len(manifest)} snapshots.")
    return [[name.strip() for name in row] for row in manifest[start:end]]


def starts_new_cluster(previous, current):
    """Whether two consecutive snapshots differ in nodes, pairs, or edges (including their order), and so need different tunnels."""
    return (set(previous.graph.nodes()) != set(current.graph.nodes())
            or not np.array_equal(previous.pairs, current.pairs)
            or list(previous.graph.edges()) != list(current.graph.edges()))


def create_solver(props, snapshot, cluster):
    """Compute the cluster's tunnels, or load them if cached, and build a solver for them."""
    cluster_info = Cluster_Info(snapshot, props, cluster)
    pij = cluster_info.compute_ksp_paths(props.num_paths_per_pair, snapshot.pairs)
    paths_to_edges = cluster_info.get_paths_to_edges_matrix(pij).coalesce()
    paths_to_edges = csr_matrix((paths_to_edges.values().numpy(), paths_to_edges.indices().numpy()),
                                shape=paths_to_edges.shape)
    return MLUSolver(paths_to_edges, props.num_paths_per_pair)


def next_cluster(props, cluster, is_empty):
    """
    Return the number of the cluster that follows. A normal run reuses the number of an empty cluster, so it also
    deletes that cluster's cached tunnels. A failure run never does: the caches belong to the normal run.
    """
    if not is_empty or props.failure_id is not None:
        return cluster + 1
    prefix = f"{props.topo}_{props.num_paths_per_pair}_paths"
    (ROOT / "topologies/paths" / f"{prefix}_cluster_{cluster}.pkl").unlink()
    (ROOT / "topologies/paths_dict" / f"{prefix}_dict_cluster_{cluster}.pkl").unlink()
    return cluster


def main(args):
    props = parse_args(args)
    props.framework = "gurobi"  # makes Read_Snapshot give failed links capacity 0, not HARP's 1e-4
    results_path = ROOT / "results" / props.topo / f"{props.num_paths_per_pair}sp"
    manifest = read_manifest(ROOT / "manifest" / f"{props.topo}_manifest.txt", props.opt_start_idx, props.opt_end_idx)

    cluster = 0
    previous = results = solver = None
    for snapshot_files in tqdm(manifest):
        snapshot = Read_Snapshot(props, *snapshot_files)
        
        if previous is None or starts_new_cluster(previous, snapshot):
            if results:
                results.close()
                cluster = next_cluster(props, cluster, is_empty=results.count == 0)
            results = ClusterResults(results_path / str(cluster), props.failure_id)
            solver = create_solver(props, snapshot, cluster)
        previous = snapshot
        
        mlu = solver.solve(snapshot.tm, snapshot.capacities.numpy().astype(np.float64))
        if mlu is not None and mlu >= MIN_MLU:
            results.add(snapshot_files, mlu, solver.model.Runtime)
    results.close()


if __name__ == "__main__":
    main(sys.argv[1:])
