# Process-Chem-Optimizer

Multi-objective optimization of chemical synthesis pathways using ASKCOS.

## Objectives

Optimizes five process chemistry metrics simultaneously:

- Route feasibility
- Number of steps
- Precursor cost
- Solvent greenness
- Atom economy

Formulated as a linear program using the weighted sum method.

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

### Model Weights

Download the pre-trained context recommender weights ([weights.h5](https://github.com/shinjelee/process-chem-optimizer/releases/download/v1.0.0/weights.h5)) and place the downloaded file at:

    askcos/data/models/context/NeuralNet_Cont_Model/weights.h5

Or download via command line:
```bash
wget -O askcos/data/models/context/NeuralNet_Cont_Model/weights.h5 \
  https://github.com/shinjelee/process-chem-optimizer/releases/download/v1.0.0/weights.h5
```
