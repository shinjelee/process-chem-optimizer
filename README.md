# Process-Chem-Optimizer

Multi-objective optimization of chemical synthesis pathways using ASKCOS.

## Objectives

Optimizes five process chemistry metrics simultaneously:

- Route feasibility (F1)
- Number of steps (F2)
- Precursor cost (F3)
- Solvent greenness (F4)
- Atom economy (F5)

Formulated as a binary integer program (BIP) using the weighted sum method, with each objective
normalized between its ideal and nadir values. Route feasibility comes from the ASKCOS context
recommender and the WLN forward evaluator.

## Installation

```bash
conda env create -f environment.yml
conda activate process-chem-optimizer
```

Then download the model weights (below).

### Model Weights

Download the pre-trained context recommender weights ([weights.h5](https://github.com/shinjelee/process-chem-optimizer/releases/download/v1.0.0/weights.h5)) and place the downloaded file at:

    askcos/data/models/context/NeuralNet_Cont_Model/weights.h5

Or download via command line:
```bash
curl -L -o askcos/data/models/context/NeuralNet_Cont_Model/weights.h5 \
  https://github.com/shinjelee/process-chem-optimizer/releases/download/v1.0.0/weights.h5
```

## Usage

1. Build a reaction network for your target molecule at [askcos.mit.edu](https://askcos.mit.edu).
   - *Modules → Retrosynthesis → Interactive Path Planner → Build Tree*
2. Download the generated network JSON file.
   - *My Results → View in IPP → Save Results → My PC*
3. Edit `run_process_chem_optimizer.py`:
   - Specify the downloaded JSON file path
   - Specify the output `.txt` file path. The script overwrites this file, so use a new name if
     you don't want to replace one of the example results.
   - (Optional) Adjust weight combinations for the five objectives
4. Run `run_process_chem_optimizer.py`.

## Example data

The repository includes the reaction networks and optimizer results from the paper:

| Target       | Network                     | Results                    |             |
|--------------|-----------------------------|----------------------------|-------------|
| Doravirine   | `network_doravirine.json`   | `results_doravirine.txt`   | Main paper  |
| Flibanserin  | `network_flibanserin.json`  | `results_flibanserin.txt`  | Main paper  |
| Pexidartinib | `network_pexidartinib.json` | `results_pexidartinib.txt` | Main paper  |
| Nirmatrelvir | `network_nirmatrelvir.json` | `results_nirmatrelvir.txt` | SI          |

Each results file lists the selected route, conditions, and F1–F5 values for the six weight
combinations in `run_process_chem_optimizer.py`.

## Solvent greenness

F4 uses `extended_solvent_list.csv`, a merge of the ACS and GSK solvent selection guides. Each
solvent has a `Score` (+1 preferred, 0 neutral, −1 avoid, −2 highly hazardous) and a `Penalty`
(0, 1, 2, 3). The optimizer reads `Penalty` and caps it at 2 (`MAX_SOLVENT_PENALTY` in
`process_chem_optimizer.py`). Solvents not in the list count as neutral (penalty 1).

## Citation

If you use this code, please cite:

> S. Lee, S. K. Ha and K. F. Jensen, Multi-objective optimization of synthetic routes,
> *React. Chem. Eng.*, 2026, DOI: [10.1039/d6re00255b](https://doi.org/10.1039/d6re00255b).
