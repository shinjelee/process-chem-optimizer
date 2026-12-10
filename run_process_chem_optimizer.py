from process_chem_optimizer import *
import json
import sys

########## Specify downloaded json file directory (downloaded from ASKCOS) for that target molecule
with open(os.path.join("examples", "network_doravirine.json"), "r") as f:
    network_data = json.load(f)

########## Retrieve target molecule SMILES directly from the network
target = network_data["dispGraph"]["nodes"][0]["smiles"]

########## Specify result output txt file directory
result_dir = "results_doravirine.txt"

########## (Optinal) Modify/add weight combinations for five objectives
weight_configs = [
    [0.200, 0.200, 0.200, 0.200, 0.200],
    [0.900, 0.025, 0.025, 0.025, 0.025],
    [0.025, 0.900, 0.025, 0.025, 0.025],
    [0.025, 0.025, 0.900, 0.025, 0.025],
    [0.025, 0.025, 0.025, 0.900, 0.025],
    [0.025, 0.025, 0.025, 0.025, 0.900],
]

opt = ProcessChemOptimizer()
opt.load_green_score(os.path.join("extended_solvent_list.csv"))
opt.load()
opt.preprocess_graph(target, network_data["dataGraph"])
opt.predict_and_evaluate_conditions()
opt.calculate_atom_economy()
opt.compute_ideal_point()
opt.compute_nadir_point()

sys.stdout = open(result_dir, "w")

for w in weight_configs:
    print(f"\n=== weights: {w} ===\n")
    opt.optimize_on_graph(weights=w)
