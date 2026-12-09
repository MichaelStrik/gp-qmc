from experiments import *
from kernels import UnanchoredSobolevKernel, AnchoredSobolevKernel

import os
import json
import time
import pickle
import subprocess


def get_head_commit_hash():
    """Returns the hash of the HEAD commit of the repository containing this file, or None if it cannot be determined.
    Uncommitted changes are not reflected in the hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, check=True,
            )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"Warning: could not determine the HEAD commit hash ({e}).")
        return None


# manually append jobs here
jobs = []
folder = os.path.abspath('./exp_data/')
# # artificial functions
# jobs.append(('run_experiment', folder+'artificial_experiment_anchored.json'))
# jobs.append(('run_experiment', folder+'artificial_experiment_mc.json'))
# jobs.append(('run_experiment', folder+'artificial_experiment_unanchored.json'))
# # PDE FEM basis
# jobs.append(('run_feminterpolation_experiment', folder+'feminterpolation_experiment_arcsine.json'))
# jobs.append(('run_feminterpolation_experiment', folder+'feminterpolation_experiment_lognormal.json'))
# jobs.append(('run_feminterpolation_experiment', folder+'feminterpolation_experiment_uniform.json'))

# # PDE quantity of interest
# jobs.append(('run_bvp_experiment', folder+'bvp_experiment_q15_r15.json'))
# jobs.append(('run_bvp_experiment', folder+'bvp_experiment_q15_r22.json'))
# jobs.append(('run_bvp_experiment', folder+'bvp_experiment_q15_r44.json'))
# jobs.append(('run_bvp_experiment', folder+'bvp_experiment_q22_r15.json'))
# jobs.append(('run_bvp_experiment', folder+'bvp_experiment_q22_r22.json'))
# jobs.append(('run_bvp_experiment', folder+'bvp_experiment_q22_r44.json'))
# # multiplication theorem
# jobs.append(('run_multiplication_experiment', folder+'multiplication_experiment_unanchored_lattice.json'))
# jobs.append(('run_multiplication_experiment', folder+'multiplication_experiment_unanchored_mc.json'))


# run jobs
for (exp_fun, exp_path) in jobs:
    # load the experiment
    with open(exp_path, 'r') as file:
        experiment_object = json.load(file)
    experiment_function = locals().get(exp_fun)

    print(f"Started {experiment_object['name']}")

    # replace kernel name by corresponding python class
    if type(experiment_object['kernel_class']) is str:
        kernel_dict = {'UnanchoredSobolevKernel':UnanchoredSobolevKernel, 'AnchoredSobolevKernel':AnchoredSobolevKernel}
        kernel_name = experiment_object['kernel_class']
        experiment_object['kernel_class'] = kernel_dict[kernel_name]
    
    # record metadata before the run, so that the hash refers to the code actually run even if commits are made meanwhile
    experiment_object['timestamp']   = time.strftime("%Y%m%d-%H%M%S")
    experiment_object['commit_hash'] = get_head_commit_hash()

    # run the experiment, report and save
    t1 = time.time()
    experiment_object = experiment_function(experiment_object)
    duration = time.time() - t1
    experiment_object['runtime'] = f"{duration//(60*60*24):.0f}d {duration//(60*60)%24:2.0f}h {duration//(60)%60:2.0f}m {duration%60:2.0f}s"
    print(f"Successfully finished {experiment_object['name']} with a runtime of {experiment_object['runtime']}.")
    filename = f"{experiment_object['name']}_{experiment_object['timestamp']}"
    with open(os.path.join(folder, filename), "wb") as file:
        pickle.dump(experiment_object, file)