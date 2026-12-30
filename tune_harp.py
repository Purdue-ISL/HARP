import sys
from utils.args_parser import prepare_props
from utils.misc import get_model_folder
from utils.training_utils import train_harp
import os
from pathlib import Path
import torch
import tempfile
import yaml

os.environ["RAY_CHDIR_TO_TRIAL_DIR"] = "0"
from ray import tune
from ray.tune import Checkpoint
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.sample import Domain

RESULTS_DIR = Path(__file__).resolve().parent / "ray_results"
SEARCH_SPACES_DIR = Path(__file__).resolve().parent / "search_spaces"


def load_search_space(topo):
    """Read the topology's YAML file (or default.yaml if it has none) into a dictionary for Ray Tune."""
    path = SEARCH_SPACES_DIR / f"{topo}.yaml"
    if not path.exists():
        path = SEARCH_SPACES_DIR / "default.yaml"
    print(f"Search space: {path.name}")
    with open(path) as file:
        settings = yaml.safe_load(file)

    search_space = {}
    for name, setting in settings.items():
        # A fixed value, e.g., 1
        if not isinstance(setting, dict):
            search_space[name] = setting
            continue

        # {"loguniform": [0.0001, 0.01]} becomes tune.loguniform(0.0001, 0.01)
        [(sampler, values)] = setting.items()
        if sampler in ["choice", "grid_search"]:  # these take the whole list
            search_space[name] = getattr(tune, sampler)(values)
        else:
            search_space[name] = getattr(tune, sampler)(*values)
    return search_space


def report_to_ray_tune(loss, state=None):
    with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
        torch.save(
            state,
            os.path.join(temp_checkpoint_dir, "model.pth")
        )
        checkpoint = Checkpoint.from_directory(temp_checkpoint_dir)
        tune.report({"val_loss": loss}, checkpoint=checkpoint)




def trial(config):
    state = None
    checkpoint = tune.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as folder:
            state = torch.load(os.path.join(folder, "model.pth"))
    train_harp(config, props, report=report_to_ray_tune, state=state)



if __name__ == "__main__":
    props = prepare_props(sys.argv[1:])
    RESULTS_DIR = f"{RESULTS_DIR}/{Path(get_model_folder(props)).name}"
    search_space = load_search_space(props.topo)
    
    # If no setting is random (e.g., choice or loguniform), all repeats would be the same. Once is enough.
    if not any(isinstance(setting, Domain) for setting in search_space.values()):
        print("No random settings: every combination is tried once, and --num_hp_trials is ignored.")
        props.num_hp_trials = 1

    trainable = tune.with_resources(trial, {"cpu": 4, "gpu": props.gpus_per_trial if torch.cuda.is_available() else 0})
    if props.search_name:
        search_path = f"{RESULTS_DIR}/{props.search_name}"
        tuner = tune.Tuner.restore(os.path.abspath(search_path),
                                trainable=trainable, resume_errored=True)
    else:
        tuner = tune.Tuner(
            trainable=trainable,
            param_space=search_space,
            tune_config=tune.TuneConfig(metric="val_loss", mode="min", num_samples=props.num_hp_trials,
                                        scheduler=ASHAScheduler(max_t=props.epochs, grace_period=min(10, props.epochs), reduction_factor=2)),
            run_config=tune.RunConfig(
                storage_path=str(RESULTS_DIR),
                failure_config=tune.FailureConfig(max_failures=1),
                checkpoint_config=tune.CheckpointConfig(num_to_keep=1),),
        )
    
    results = tuner.fit()
    print("Best settings:", results.get_best_result(scope="all").config)
