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
   - Specify the output `.txt` file path
   - (Optional) Adjust weight combinations for the five objectives
4. Run `run_process_chem_optimizer.py`.

## Example data

The `examples/` folder contains the reaction networks and optimizer results from the paper.
`run_process_chem_optimizer.py` runs on `examples/network_doravirine.json` by default and writes
`results_doravirine.txt` to the top folder, so you can compare it with `examples/results_doravirine.txt`.

| Target       | Network                              | Results                             |
|--------------|--------------------------------------|-------------------------------------|
| Doravirine   | `examples/network_doravirine.json`   | `examples/results_doravirine.txt`   |
| Flibanserin  | `examples/network_flibanserin.json`  | `examples/results_flibanserin.txt`  |
| Pexidartinib | `examples/network_pexidartinib.json` | `examples/results_pexidartinib.txt` |
| Nirmatrelvir | `examples/network_nirmatrelvir.json` | `examples/results_nirmatrelvir.txt` |

## Citation

> S. Lee, S. K. Ha and K. F. Jensen, Multi-objective optimization of synthetic routes,
> *React. Chem. Eng.*, 2026, DOI: [10.1039/d6re00255b](https://doi.org/10.1039/d6re00255b).
