# Process-Chem-Optimizer (with ASKCOS)
## Multi-Objective Optimization of Chemical Synthesis Pathways
### Five process chemistry metrics
reaction feasibility, number of steps, precursor cost, solvent greenness, atom economy
### Formulation of multi-objective optimization problem
Flow network, linear scalarization, binary integer programming
### Instructions
1. Build reaction network for a target molecule on the ASKCOS web (askcos.mit.edu).
   * Modules - Retrosynthesis - Interactive Path Planner - Build Tree 
2. Download the generated network json file.
   * My Results - View in IPP - Save Results - My PC
3. Modify target molecule and weight settings in `run_process_chem_optimizer.py`
   * Specify the target molecule SMILES.
   * Specify the downloaded json file directory.
   * (Optional) Modify weight combinations for five objectives
4. Run `run_process_chem_optimizer.py`
