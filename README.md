# HARP: Transferable Neural WAN TE for Changing Topologies
[HARP](https://dl.acm.org/doi/10.1145/3651890.3672237) is a transferable neural network for WAN Traffic Engineering that is designed to handle changing topologies. It was published at ACM SIGCOMM 2024.

If you use this code, please cite:
```
@inproceedings{HARP,
author = {AlQiam, Abd AlRhman and Yao, Yuanjun and Wang, Zhaodong and Ahuja, Satyajeet Singh and Zhang, Ying and Rao, Sanjay G. and Ribeiro, Bruno and Tawarmalani, Mohit},
title = {Transferable Neural WAN TE for Changing Topologies},
year = {2024},
isbn = {9798400706141},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3651890.3672237},
doi = {10.1145/3651890.3672237},
booktitle = {Proceedings of the ACM SIGCOMM 2024 Conference},
pages = {86–102},
numpages = {17},
keywords = {traffic engineering, wide-area networks, network optimization, machine learning},
location = {Sydney, NSW, Australia},
series = {ACM SIGCOMM '24}
}
```
Please contact `aalqiam@purdue.edu` for any questions.
### Environment Used
HARP was tested using the following setup:
- Rocky Linux 9.6 machine
- Python 3.13
- `torch==2.13.0+cu129` (PyTorch 2.16 does not work with `torch_geometric==2.8.1`)
- Check the rest in requirements.txt
- **Update (networkx)**: topology files now store links under `"edges"` instead of `"links"`, as networkx 3.6+ expects. In your own older files, rename that key.
### Required Libraries
1. Install PyTorch 2.13. For GPUs whose driver supports CUDA 12.9 or newer, use:
   `pip3 install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129`
   - For other setups (e.g., CPU), follow this [link](https://pytorch.org/get-started/locally/).
2. Install the required Python packages as listed in the requirements.txt. Use:
   `pip3 install -r requirements.txt`
3. Follow [Gurobi Website](https://www.gurobi.com/) to install and setup Gurobi Optimizer.
      
### Or Use Docker
Don't want to install all of this? Our [Docker image](https://hub.docker.com/r/aalqiam/harp) has everything except your data and your Gurobi license. We tested it on Windows 11 (RTX 5060) and Ubuntu 24.04 (Quadro RTX 6000).

1. Install [Docker](https://docs.docker.com/get-started/get-docker/). To use a GPU, you also need an NVIDIA driver that supports CUDA 12.9 or newer and, on Linux, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). No GPU? Delete the `gpus: all` line in `compose.yaml`.
2. Clone this repository, and run `docker compose pull` inside it.
3. Put your `gurobi.lic` in the same folder. It must be a [WLS license](https://license.gurobi.com) (free for academics), because other licenses don't work inside containers. No license? Delete the `gurobi.lic` line in `compose.yaml`. Gurobi then only solves small topologies, such as Abilene.
4. Put `docker compose run --rm harp` before any command in this README. For example:
   - ``docker compose run --rm harp python3 frameworks/gurobi_mlu.py --num_paths_per_pair 8 --opt_start_idx 0 --opt_end_idx 1 --topo abilene --framework gurobi``
   - If a command starts with `cd some_folder`, use `docker compose run --rm -w /app/some_folder harp` instead. For example:
     - ``docker compose run --rm -w /app/traffic_matrices harp python3 esm_predictor.py geant``

Your datasets, results, and models stay in the usual folders on your machine. If you change the code, build your own image with `docker build -t aalqiam/harp:cu129 .`

### How to Use HARP
- In the `manifest` folder, The user should provide a `txt` file that holds the topology name and describes at every time step the **topology_file.json**,**set_of_pairs_file.pkl**,**traffic_matrix.pkl** file that will be read at that time step. For every timestep, a corresponding file of these three should exist in the `topologies`, `pairs`, and `traffic_matrices` folders inside a directory with the topology name. 
- For details on the data format, please check [Data Format](#data-format)
- To compute optimal values and cluterize your dataset, run:
   - ``python3 frameworks/gurobi_mlu.py --num_paths_per_pair 8 --opt_start_idx 0 --opt_end_idx 2000 --topo TopoName --framework gurobi``
   - Please refer to our paper to check the definition of a "cluster" in this context.

 - To train, run (for example):
   - ``python3 run_harp.py --topo TopoName --mode train --epochs 100 --batch_size 32 --lr 0.001 --num_paths_per_pair 8 --num_transformer_layers 2 --num_gnn_layers 3 --num_mlp1_hidden_layers 2 --num_mlp2_hidden_layers 2 --num_for_loops 3 --train_clusters 0 1 2 3 --train_start_indices 0 0 0 0 --train_end_indices 200 200 200 200 --val_clusters 4 5 --val_start_indices 0 0 --val_end_indices 90 90 --framework harp --pred 0 --dynamic 1``
   - ``python3 run_harp.py --topo abilene --mode train --epochs 100 --lr 0.007 --batch_size 32 --num_paths_per_pair 8 --num_transformer_layers 2 --num_gnn_layers 3 --num_mlp1_hidden_layers 1 --num_mlp2_hidden_layers 1 --num_for_loops 3  --train_clusters 0 --train_start_indices 0 --train_end_indices 12096 --val_clusters 0 --val_start_indices 12096 --val_end_indices 14112 --framework harp --pred 0 --dynamic 0``
   - ``python3 run_harp.py --topo kdl --mode train --epochs 100 --lr 0.007 --batch_size 8 --num_paths_per_pair 4 --num_transformer_layers 1 --num_gnn_layers 1 --num_mlp1_hidden_layers 1 --num_mlp2_hidden_layers 1 --num_for_loops 3  --train_clusters 0 --train_start_indices 0 --train_end_indices 170 --val_clusters 0 --val_start_indices 170 --val_end_indices 200 --framework harp --pred 0 --dynamic 0``
   - The model of the epoch with the best average validation loss is saved in `models/`, under a name that lists its hyperparameters and validation loss. Every validation cluster counts equally.

- To test, run (for example):
   - ``python3 run_harp.py --topo TopoName --mode test --num_paths_per_pair 8 --num_for_loops 14  --test_cluster 6 --test_start_idx 0 --test_end_idx 150 --framework harp --pred 0 --dynamic 1``
   - ``python3 run_harp.py --topo abilene --mode test --num_paths_per_pair 8 --num_for_loops 3  --test_cluster 0 --test_start_idx 14112 --test_end_idx 16128 --framework harp --pred 0 --dynamic 0``
   - ``python3 run_harp.py --topo kdl --mode test --num_paths_per_pair 4 --num_for_loops 3  --test_cluster 0 --test_start_idx 200 --test_end_idx 278 --framework harp --pred 0 --dynamic 0``
   - The saved model with the lowest validation loss is tested.
   - **`--num_for_loops` is optional in testing.** By default, the number the model was trained with is used. If given, it overrides that number.
   - Results are saved in `results/TopoName/`: every normalized MLU in `harp_values_*.txt`, and a summary in `harp_stats_*.txt`.
   - Note that only one cluster is allowed per testing mode run.
   - Use the same `--num_paths_per_pair` for computing optimal values, training, and testing.
- For further explanation on command line arguments, see [Command Line Arguments Explanation](#command-line-arguments-explanation)

### Hyperparameter Search
- `tune_harp.py` searches for good hyperparameters with [Ray Tune](https://docs.ray.io/en/latest/tune/index.html). It tries many settings in parallel, and stops the weak ones early. For example:
   - ``python3 tune_harp.py --topo geant --epochs 50 --num_paths_per_pair 8 --train_clusters 0 --train_start_indices 0 --train_end_indices 6464 --val_clusters 0 --val_start_indices 6464 --val_end_indices 7540 --pred 0 --dynamic 0 --num_hp_trials 24 --gpus_per_trial 0.25``
- **What to search**: edit `search_spaces/TopoName.yaml`. Topologies without a file use `default.yaml`. The values in these files override the command line.
- **Results**: the best settings are printed at the end. The models are saved in `models/`, so you can test the best one right away with `run_harp.py --mode test`. The details of every trial are in `ray_results/`.
- **To continue a stopped search**, run the same command with `--search_name`, e.g., `--search_name trial_2026-12-28_21-09-09`. The names are the folders inside `ray_results/TopoName_pred_0_8sp/`.
- If you run out of GPU memory, increase `--gpus_per_trial`.

### Working with Public Datasets (Abilene and GEANT):
- Download `AbileneTM-all.tar` from this [link](https://www.cs.utexas.edu/~yzhang/research/AbileneTM/) and decompress it (twice) inside ``prepare_abilene`` folder.
   - `cd prepare_abilene`
   - `wget https://www.cs.utexas.edu/~yzhang/research/AbileneTM/AbileneTM-all.tar`
   - `tar -xvf AbileneTM-all.tar`
   - `gunzip *.gz`
   - Then, run ``python3 prepare_abilene_harp.py``
   - This example should serve as a reference on how to prepare any dataset.
- Execute `wget --content-disposition "https://app.box.com/shared/static/shzgaxnt36org6dmu9q228kzk28numue?dl=1" -P traffic_matrices/` to download GEANT traffic matrices.
  - Then, unzip them: `unzip traffic_matrices/geant.zip -d traffic_matrices/`
  - A preprocessed copy of the GEANT dataset in the format needed by HARP is available on this [link](https://app.box.com/s/shzgaxnt36org6dmu9q228kzk28numue)
  - Update: 09/30/2024: GEANT matrices were scaled down to have the same unit as capacities.
- Execute `wget --content-disposition "https://app.box.com/shared/static/qyq2zt160hxmmrwnt1eg792vctjmg64b?dl=1" -P traffic_matrices/` to download KDL traffic matrices.
  - Then, unzip them: `unzip traffic_matrices/kdl.zip -d traffic_matrices/`
  - A preprocessed copy of the KDL dataset in the format needed by HARP is available on this [link](https://app.box.com/s/qyq2zt160hxmmrwnt1eg792vctjmg64b).

### Working with Predicted Matrices
- By default, HARP trains over ground truth matrices.
- Running HARP with ``--pred 1`` trains it over predicted matrices rather than ground truth matrices.
- An ESM (Exponential Smoothing) predictor is provided in `traffic_matrices` directory.
  - To use it, run: `cd traffic_matrices && python3 esm_predictor.py TopoName`
- Provide the predicted traffic matrices using a predictor of your choice, then put them inside the `traffic_matrices` directory inside a folder named `TopoName_PredType`.
  - For example, for the GEANT dataset, original matrices will be under the `geant` directory whereas predicted matrices will be under the `geant_PredType` directory (e.g., `geant_esm`).
  - Make sure that at every time step, the predicted matrix corresponds to the ground truth matrix at that time step.
     - For example: t100.pkl in the `geant` and the `geant_PredType` folders correspond to each other.
 
 - You can specify ``--pred_type`` (default: `esm`) to indicate the predictor type if you manage multiple predicted datasets.

## Reproduce Single-link Failure Experiments on Abilene and GEANT
- After training HARP model on GEANT and Abilene, run:
  - ``python3 run_failures.py --topo geant --num_paths_per_pair 8 --num_for_loops X --test_start_idx start --test_end_idx end --pred 0 --test_cluster 0``
  - ``python3 run_failures.py --topo abilene --num_paths_per_pair 8 --num_for_loops X --test_start_idx start --test_end_idx end --pred 0 --test_cluster 0``
- This will compute the optimal for each failure scenario, and then run HARP for that scenario.

### Data Format:
- **Traffic matrices**: Numpy array of shape (num_pairs, 1)
- **Pairs**: Numpy array of shape (num_pairs, 2)
- Note: the kth demand in the traffic matrix must correspond to the kth pair in the set of pairs file. This relation must be preserved for all snapshots. **We suggest sorting the hash map (pairs/keys and values/demands) before separating**.
- **Paths**: By default, HARP computes K shortest paths and automatically puts them in the correct folders and format.
   - If you wish to use your paths:
     - create a Python dictionary where the keys are the pairs and the values are a list of $K$ lists, where the inner lists are a sequence of edges.
     - For example: {(s, t): [[(s, a), (a, t)], [(s, a), (a, b), (b, t)]]}.
     - Put it inside `topologies/paths_dict` and name it: *TopoName*\_*K*\_paths_dict_cluster_*NumCluster*.pkl
        - For example: abilene_8_paths_dict_cluster_0.pkl
     - Make sure all pairs have the same number of paths (replicate if needed).
     - List the pairs in the same order as in the set of pairs file.
     - If HARP or Gurobi already ran on this cluster, also delete its files in `topologies/paths` and `topologies/padded_edge_ids_per_path`. Otherwise, they still describe the old paths.

### Command Line Arguments Explanation

| Flag         | Meaning                                                                | Notes                                                                                                                                                                                                                |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| framework    | Determines the framework that solves the problem [harp, gurobi].       |                                                                                                                                                                                                                      |
| num_heads    | Number of transformer attention heads [int].                           | By default, it is equal to the number of GNN layers.                                                                                                                                                                 |
| num_for_loops| Determines HARP's Number of RAUs.                                      | Default: 3 in training. In testing, the number the model was trained with, unless you give another one. |
| dynamic      | If your topology varies across snapshots, set it to `1`. If it is static, set it to `0`. | In our paper, the AnonNet network is dynamic.<br>GEANT, Abilene, and KDL networks are static.<br>**This CLA is useful to save GPU memory when training for a (static) topology that does not change across snapshots**.|
| dtype        | Precision of HARP's computations [float32, float16]. `float16` uses mixed precision (`torch.autocast` with `torch.bfloat16`). | Default: `float32`.<br>With `float16`, the weights, the data, and the reported MLUs stay in float32. It saves GPU memory and time on large topologies such as KDL. |
| checkpoint   | Enables/disables gradient checkpointing while training HARP to reduce memory footprint.         | Gradient checkpointing trades off time for memory at the level of the mini-batch. <br> Default: 0 (disabled).                                                                                                        |
| meta_learning | Turn on/off meta learning. This is used to train HARP on geant dataset for a couple of epochs before training it on the desired dataset. | This is generally useful, but specifically when the network/dataset is highly dynamic with lots of failures, where HARP might struggle to/not converge. Meta-learning significantly improves the convergence. |
| pred_type    | Label for predicted TM source                                          | Default: `esm`. |
| num_workers  | Number of background processes that read snapshots during training and validation. | Default: 4. Testing reads all snapshots into memory at the start. |
| seed         | Seed for the initial weights and the order of the training batches.    | Default: 0. |
| num_hp_trials | `tune_harp.py`: number of hyperparameter settings to try.             | Default: 24. If the search space has `grid_search`, each of its values gets this many. If nothing in it is random, each combination runs once. |
| gpus_per_trial | `tune_harp.py`: GPU share of each trial.                             | Default: 0.25 (4 trials per GPU). |
| search_name  | `tune_harp.py`: name of a stopped search to continue.                  | Default: none (starts a new search). |
