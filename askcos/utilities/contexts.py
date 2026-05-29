def clean_contexts(contexts):
    """Clean a list of context tuples from v1 condition recommender."""
    return [clean_context(context) for context in contexts]


def clean_context(context):
    """Clean a single context tuple from v1 condition recommender.

    Output is intended to be passed to forward evaluator.
    """
    temperature, solvent, reagent, catalyst = context

    # Remove chemicals without parsable smiles
    solvent = remove_names(solvent)
    reagent = remove_names(reagent)
    catalyst = remove_names(catalyst)

    # Remove any trailing periods (seems unnecessary?)
    solvent = solvent.rstrip(".")
    reagent = reagent.rstrip(".")
    catalyst = catalyst.rstrip(".")

    # Keep first solvent only
    if "." in solvent:
        solvent = solvent.split(".")[0]

    # Return as a list of chemicals only
    return [c for c in [solvent, reagent, catalyst] if c]


def remove_names(smiles):
    """Remove chemicals without parsable SMILES from the input"""
    smiles_list = smiles.split(".")
    smiles_list = [smi for smi in smiles_list if "Reaxys" not in smi]
    return ".".join(smiles_list)
