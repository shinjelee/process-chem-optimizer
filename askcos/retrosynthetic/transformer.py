import numpy as np
import pandas as pd
import rdkit.Chem as Chem
from rdchiral.initialization import rdchiralReaction, rdchiralReactants
from rdchiral.main import rdchiralRun

import askcos.global_config as gc
from askcos.interfaces.template_transformer import TemplateTransformer
from askcos.prioritization.precursors.scscore import SCScorePrecursorPrioritizer
from askcos.prioritization.precursors.relevanceheuristic import (
    RelevanceHeuristicPrecursorPrioritizer,
)
from askcos.prioritization.templates.relevance import RelevanceTemplatePrioritizer
from askcos.synthetic.evaluation.fast_filter import FastFilterScorer
from askcos.utilities.canonicalization import canonicalize
from askcos.utilities.cluster import cluster_precursors
from askcos.utilities.descriptors import rms_molecular_weight, number_of_rings
from askcos.utilities.io.logger import MyLogger

retro_transformer_loc = "retro_transformer"


class RetroTransformer(TemplateTransformer):
    """Defines an object to perform one-step retrosyntheses for a molecule.

    Attributes:
        load_all (bool): Whether to load all of the templates into memory.
        templates (list): Templates to use for transformation.
        template_attributes (pd.DataFrame): Template attribute metadata.
        precursor_prioritizer (callable): Function to prioritize precursors.
        template_prioritizers (list): List of template prioritizer instances.
        fast_filter (callable): Fast filter for evaluation.
        scscorer (callable): SCScore model for precursor evaluation.
        cluster (callable): Function for clustering precursors.
        cluster_settings (dict): Options passed to cluster function.
    """

    def __init__(
        self,
        template_prioritizers="default",
        precursor_prioritizer="relevanceheuristic",
        scscorer="default",
        fast_filter="default",
        cluster="default",
        cluster_settings=None,
        load_all=gc.PRELOAD_TEMPLATES,
    ):
        """Initializes RetroTransformer.

        Args:
            template_prioritizers (list, optional): Template prioritizer(s) to
                use. This can either be a list of model names if they are set
                in the global config file, or a list of preloaded
                ``RelevanceTemplatePrioritizer`` instances.
                Can use 'default' to load default method and None to not load.
            precursor_prioritizer (callable, optional): Function for re-ordering
                precursors.
                Can use 'default' to load default method and None to not load.
            scscorer (callable, optional): Function that returns an scscore
                given a joined smiles string.
                Can use 'default' to load default method and None to not load.
            fast_filter (callable, optional): Function that returns a
                plausibility score given reactant and product smiles.
                Can use 'default' to load default method and None to not load.
            cluster (callable, optional): Function for clustering precursors.
                Can use 'default' to load default method and None to not load.
            cluster_settings (dict, optional): Settings to be passed to the
                cluster function as kwargs.
            load_all (bool, optional): Whether to load all of the templates
                into memory. (default: {gc.PRELOAD_TEMPLATES})
        """
        super().__init__(load_all=load_all)

        self.template_attributes = {}
        self.template_prioritizers = template_prioritizers
        self.precursor_prioritizer = precursor_prioritizer
        self.scscorer = scscorer
        self.fast_filter = fast_filter
        self.cluster = cluster
        self.cluster_settings = cluster_settings or {}

    @staticmethod
    def load_template_prioritizers(template_prioritizers):
        """Load template prioritizer models and return them.

        These are tensorflow models, so be careful if using multiprocessing.
        """
        models = []
        for template_prioritizer in template_prioritizers:
            if template_prioritizer in gc.RELEVANCE_TEMPLATE_PRIORITIZATION:
                model = RelevanceTemplatePrioritizer()
                model.load_model(model_name=template_prioritizer)
                models.append(model)
            elif isinstance(template_prioritizer, RelevanceTemplatePrioritizer):
                models.append(template_prioritizer)
            else:
                raise ValueError(
                    "Unsupported template prioritizer: {0}".format(template_prioritizer)
                )

        return models

    @staticmethod
    def load_precursor_prioritizer(pricer=None):
        """Load precursor prioritizer and return reordering function."""
        model = RelevanceHeuristicPrecursorPrioritizer(pricer=pricer)
        return model.reorder_precursors

    @staticmethod
    def load_fast_filter():
        """Load fast filter model and return scoring function.

        This is a tensorflow model, so be careful if using multiprocessing.
        """
        model = FastFilterScorer()
        model.load()
        return model.predict

    @staticmethod
    def load_scscorer(pricer=None):
        """Load scscore model and return scoring function."""
        model = SCScorePrecursorPrioritizer(pricer=pricer)
        model.load_model()
        return model.get_max_score_from_joined_smiles

    def load(self, template_filename=None, load_templates=True):
        """Load data and models used by RetroTransformer

        Args:
            template_filename (str, optional): Path to template filename
            load_templates (bool, optional): Whether or not to try to load
                templates from files
        """
        if self.template_prioritizers == "default":
            self.template_prioritizers = ["reaxys"]

        if self.template_prioritizers:
            MyLogger.print_and_log(
                "Loading template prioritizers for RetroTransformer",
                retro_transformer_loc,
            )
            self.template_prioritizers = self.load_template_prioritizers(
                self.template_prioritizers
            )

        if self.precursor_prioritizer == "relevanceheuristic":
            MyLogger.print_and_log(
                "Loading precursor prioritizer for RetroTransformer",
                retro_transformer_loc,
            )
            self.precursor_prioritizer = self.load_precursor_prioritizer()

        if self.fast_filter == "default":
            MyLogger.print_and_log(
                "Loading fast filter for RetroTransformer", retro_transformer_loc
            )
            self.fast_filter = self.load_fast_filter()

        if self.cluster == "default":
            MyLogger.print_and_log(
                "Using default clustering for RetroTransformer", retro_transformer_loc
            )
            self.cluster = cluster_precursors

        if self.scscorer == "default":
            MyLogger.print_and_log(
                "Loading scscorer for RetroTransformer", retro_transformer_loc
            )
            self.scscorer = self.load_scscorer()

        if load_templates:
            MyLogger.print_and_log(
                "Loading templates for RetroTransformer", retro_transformer_loc
            )
            template_sets = list(
                {model.template_set for model in self.template_prioritizers}
            )
            self.load_templates(template_sets=template_sets)

    def load_templates(self, template_filename=None, template_sets=None):
        """Loads the requested template sets from file.

        If ``template_filename`` is specified, load only from that file and
        filter based on ``template_sets``.
        Otherwise, load files associated with all requested ``template_sets``
        based on ``global_config.RETRO_TEMPLATES``.
        """
        if template_filename is not None:
            self.load_from_file(template_filename, template_sets=template_sets)
        elif template_sets is not None:
            for template_set in template_sets:
                if template_set in gc.RETRO_TEMPLATES:
                    self.load_from_file(
                        gc.RETRO_TEMPLATES[template_set]["file_name"],
                        template_sets=[template_set],
                    )
                else:
                    raise ValueError("Unknown template set: {0}".format(template_set))

    def get_one_template_by_idx(self, index, template_set=None):
        """Returns one template from given template set with given index.

        Args:
            index (int): index of template to return
            template_set (str): name of template set to return template from

        Returns:
            Template dictionary ready to be applied (i.e. - has 'rxn' object)

        """
        if template_set is None:
            template_set = self.template_sets[0]

        template = [
            x for x in self.templates_by_set[template_set] if x["index"] == index
        ]

        if not template:
            raise ValueError(
                'Could not find template from template set "{}" with index "{}"'.format(
                    template_set, index
                )
            )

        if len(template) != 1:
            raise ValueError(
                "Duplicate templates found when trying to retrieve one unique template!"
            )
        template = template[0]

        if not self.load_all:
            template = self.doc_to_template(template)

        return template

    def get_templates_by_indices(self, indices, template_set=None):
        """Returns templates from given template set with given indices

        Args:
            indices (np.array): indices of templates to return
            template_set (str, optional): Template set from which to
                retrieve templates

        Returns:
            list: templates ready to be applied (with `rxn` attribute)

        """
        if template_set is None:
            template_set = self.template_sets[0]

        index_list = indices.tolist()

        templates = [
            x for x in self.templates_by_set[template_set] if x["index"] in indices
        ]

        templates.sort(key=lambda x: index_list.index(x["index"]))

        if not self.load_all:
            # return generator of templates with rchiralReaction if rdchiralReaction initialization was successful
            templates = (
                x
                for x in (self.doc_to_template(temp) for temp in templates)
                if x.get("rxn")
            )

        return templates

    def filter_by_attributes(
        self, scores, indices, attribute_filter, template_set=None
    ):
        """Filters template indices by attribute filter(s)

        Args:
            scores (np.array): scores predicted for prioritized templates
            indices (np.array): indices of prioritized templates
            attribute_filter (list[dict]): list of dictionaries defining
                attribute filters. The format should be {'name': <str>,
                'logic': <str>, 'value': <int/float>} where `logic` should be
                one of ['>', '>=', '<', '<=', '==].
            template_set (str, optional): select the template set to use.

        Returns:
            np.array, np.array: scores, indices, of prioritized templates
                following application of attribute filters
        """
        if template_set is None:
            template_set = self.template_sets[0]

        if self.template_attributes.get(template_set) is None:
            self.template_attributes[template_set] = pd.DataFrame(
                [
                    template.get("attributes", {})
                    for template in self.templates_by_set[template_set]
                ]
            )
        filters = [
            x
            for x in attribute_filter
            if x.get("name") in self.template_attributes[template_set]
        ]
        if not filters:
            return scores, indices
        filtered_indices = (
            self.template_attributes[template_set]
            .query(
                " and ".join(
                    [
                        "({name} {logic} {value})".format(**filter_query)
                        for filter_query in filters
                    ]
                )
            )
            .index.values
        )
        bool_mask = np.isin(indices, filtered_indices)
        indices = indices[bool_mask]
        scores = scores[bool_mask]
        return scores, indices

    def get_outcomes(
        self,
        smiles,
        precursor_prioritizer=None,
        scscorer=None,
        template_set=None,
        template_prioritizer=None,
        fast_filter=None,
        fast_filter_threshold=0.75,
        max_num_templates=100,
        max_cum_prob=0.995,
        cluster_precursors=True,
        cluster=None,
        cluster_settings=None,
        selec_check=False,
        attribute_filter=[],
        banned_chemicals=None,
        banned_reactions=None,
        **kwargs
    ):
        """Performs a one-step retrosynthesis given a SMILES string.

        Applies each transformation template sequentially to given target
        molecule to perform retrosynthesis.

        Args:
            smiles (str): Target SMILES string to find precursors for.
            template_prioritizer (optional, Prioritizer): Use to override
                prioritizer created during initialization. This can be
                any Prioritizer instance that implements a predict method
                that accepts (smiles, max_num_templates, max_cum_prob)
                as arguments and returns a (scores, indices) for templates
                up until max_num_templates or max_cum_prob.
            precursor_prioritizer (optional, callable): Use to override
                prioritizer created during initialization. This can be
                any callable function that reorders a list of precursor
                dictionary objects.
            scscorer (optional, callable): Use to override scscorer created
                during initialization. This should be a callable function that
                returns an scscore for a joined smiles string.
            template_set (str, optional): Template set from which to
                retrieve templates
            fast_filter (optional, callable): Use to override fast filter
                created during initialization. This can be any callable
                function that accepts (reactants, products) smiles strings
                as arguments and returns a score on the range [0.0, 1.0].
            fast_filter_threshold (float): Fast filter threshold to filter
                bad predictions. 1.0 means use all templates.
            max_num_templates (int): Maximum number of template scores and
                indices to return when calculating next probabilities.
            max_cum_prob (float): Maximum cumulative probabilites of template
                scores to try and apply.
            cluster_precursors (optional, bool): Whether to run clustering
            cluster (optional, callable): Use to override cluster method.
                This can be any callable that accepts
                ``(target, outcomes, **cluster_settings)`` where target is a smiles
                string, outcomes is a list of precursor dictionaries, and cluster_settings
                are cluster specific cluster settings.
            cluster_settings (optional, dict): Dictionary of cluster specific settings
                to be passed to clustering method.
            selec_check (optional, bool): Apply selectivity checking for the predicted precursors
            attribute_filter (list[dict]): list of dictionaries defining
                attribute filters. The format should be {'name': <str>,
                'logic': <str>, 'value': <int/float>} where `logic` should be
                one of ['>', '>=', '<', '<=', '=='].
            banned_chemicals (list[str], optional): list of chemical SMILES to exclude from results
            banned_reactions (list[str], optional): list of reaction SMILES to exclude from results
            **kwargs: Additional kwargs to pass through to prioritizers or to
                handle deprecated options.

        Returns:
             list: list of dictionaries representing precursor results
        """

        if template_set is None:
            template_set = self.template_sets[0]

        if template_prioritizer is None:
            template_prioritizer = self.template_prioritizers[0]

        if precursor_prioritizer is None:
            precursor_prioritizer = self.precursor_prioritizer

        if fast_filter is None:
            fast_filter = self.fast_filter

        if cluster is None:
            cluster = self.cluster

        if cluster_settings is None:
            cluster_settings = self.cluster_settings

        if scscorer is None:
            scscorer = self.scscorer

        if banned_chemicals is not None:
            banned_chemicals = set(canonicalize(smi) for smi in banned_chemicals)

        if banned_reactions is not None:
            banned_reactions = set(canonicalize(smi) for smi in banned_reactions)

        mol = Chem.MolFromSmiles(smiles)
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        mol = rdchiralReactants(smiles)

        # Step 1: Get templates
        scores, indices = template_prioritizer.predict(
            smiles, max_num_templates=None, max_cum_prob=None
        )

        scores, indices = self.filter_by_attributes(
            scores, indices, attribute_filter, template_set
        )

        scores, indices = template_prioritizer.truncate(
            scores,
            indices,
            max_num_templates=max_num_templates,
            max_cum_prob=max_cum_prob,
        )

        templates = self.get_templates_by_indices(indices, template_set)

        # Step 2: Apply templates to generate precursors
        results = []
        smiles_to_index = {}
        for rank, (template, score) in enumerate(zip(templates, scores), start=1):
            precursors = self.apply_one_template(mol, template, record_rxn=selec_check)
            for precursor in precursors:
                joined_smiles = ".".join(precursor["smiles_split"])
                plausibility = fast_filter(joined_smiles, smiles)
                # Skip if no transformation happened or plausibility is below threshold
                if (
                    smiles in precursor["smiles_split"]
                    or plausibility < fast_filter_threshold
                ):
                    continue
                if banned_chemicals and any(
                    smi in banned_chemicals for smi in precursor["smiles_split"]
                ):
                    continue
                if (
                    banned_reactions
                    and joined_smiles + ">>" + smiles in banned_reactions
                ):
                    continue
                if joined_smiles in smiles_to_index:
                    # Precursor was already generated by another template -> update metadata
                    # Templates are ordered by score, so no need to update template score or rank
                    res = results[smiles_to_index[joined_smiles]]
                    res["tforms"] |= {precursor["template_id"]}
                    res["num_examples"] += precursor["num_examples"]
                else:
                    # New precursor -> generate metadata
                    precursor["template_score"] = score
                    precursor["template_rank"] = rank
                    precursor["rms_molwt"] = rms_molecular_weight(joined_smiles)
                    precursor["num_rings"] = number_of_rings(joined_smiles)
                    precursor["plausibility"] = plausibility
                    precursor["scscore"] = scscorer(joined_smiles)
                    precursor["tforms"] = {precursor["template_id"]}
                    smiles_to_index[joined_smiles] = len(results)
                    results.append(precursor)
        for result in results:
            # Convert tforms back into list
            result["tforms"] = list(result["tforms"])
            result["tsources"] = [template_set] * len(result["tforms"])
            # Remove extraneous 'template_id' and 'template_set' fields
            del result["template_id"]
            del result["template_set"]

        # Step 3: Rerank precursors using prioritizer (adds 'rank' and 'score' keys)
        results = precursor_prioritizer(results)

        # Step 4: Cluster precursors if requested
        if cluster_precursors and results:
            cluster_ids, names = cluster(smiles, results, **cluster_settings)
            for precursor, cluster_id in zip(results, cluster_ids):
                precursor["group_id"] = cluster_id
                precursor["group_name"] = names[cluster_id]

        # Step 5: Perform selectivity check if requested
        if selec_check:
            for precursor in results:
                (
                    mapped_products,
                    mapped_precursors,
                ) = self.apply_one_template_to_precursors(
                    precursor["smiles"], precursor["reaction_smarts"]
                )
                if smiles not in mapped_products:
                    # We couldn't recover the original product for some reason
                    precursor["selec_error"] = True
                    continue

                # Look for other products besides the target with the same number of heavy atoms
                product_atom_count = Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()
                other_products = [
                    x
                    for x in mapped_products
                    if x != smiles
                    and Chem.MolFromSmiles(x).GetNumHeavyAtoms() == product_atom_count
                ]

                if len(other_products) > 0:
                    precursor["outcomes"] = ".".join(
                        [smiles] + [x for x in other_products]
                    )
                    precursor["mapped_outcomes"] = ".".join(
                        [mapped_products[smiles]]
                        + [mapped_products[x] for x in other_products]
                    )
                    precursor["mapped_precursors"] = mapped_precursors

        return results

    def apply_one_template(self, mol, template, record_rxn=False):
        """Applies one template to a molecule and returns precursors.

        Args:
            mol (rdchiralReactants): rdchiral reactants molecules to apply
                the template to.
            template (dict): Dictionary representing template to apply. Must
                have 'rxn' key where value is a rdchiralReaction object.
            record_rxn (bool): wether to include the reaction template smiles in the result

        Returns:
            list: list of dictionaries representing precursors generated from
                template application.

        """
        results = []

        try:
            outcomes, mapped_outcomes = rdchiralRun(
                template["rxn"], mol, return_mapped=True
            )
        except Exception:
            return results

        for j, outcome in enumerate(outcomes):
            smiles_list = []
            smiles_list = outcome.split(".")
            if template["intra_only"] and len(smiles_list) > 1:
                # Disallowed intermolecular reaction
                continue
            if template["dimer_only"] and (
                len(set(smiles_list)) != 1 or len(smiles_list) != 2
            ):
                # Not a dimer
                continue
            reacting_atoms = mapped_outcomes.get(
                ".".join(smiles_list), (".".join(smiles_list), (-1,))
            )
            result = {
                "smiles": ".".join(smiles_list),
                "smiles_split": sorted(smiles_list),
                "mapped_smiles": reacting_atoms[0],
                "reacting_atoms": reacting_atoms[1],
                "template_id": str(template["_id"]),
                "template_set": str(template["template_set"]),
                "num_examples": template["count"],
                "necessary_reagent": template["necessary_reagent"],
            }
            if record_rxn:
                result["reaction_smarts"] = template["reaction_smarts"]
            results.append(result)

        return results

    def apply_one_template_to_precursors(self, precursors, template):
        """Apply one reversed retro template to precursors to get outcomes.

        Args:
            precursors (str): atom mapped smiles for precursors
            template (str): retro template to be applied

        Returns:
            (dict) {smiles: mappedsmiles}
        """
        try:
            products, _, reactants = template.split(">")
            forward_template = "({0})>>({1})".format(reactants, products)
            forward_rxn = rdchiralReaction(str(forward_template))
            precursor_reacts = rdchiralReactants(precursors)

            outcomes = rdchiralRun(forward_rxn, precursor_reacts, return_mapped=True)
        except Exception:
            MyLogger.print_and_log(
                "cannot create forward template from {}".format(template),
                retro_transformer_loc,
            )
            return {}, None

        if outcomes:
            _, mapped_products = outcomes
            mapped_products = {k: v[0] for k, v in mapped_products.items()}
        else:
            mapped_products = {}

        try:
            mapped_precursors = precursor_reacts.smiles()  # rdchiral_cpp
        except AttributeError:
            # Python version of rdchiral
            mapped_precursors = Chem.MolToSmiles(precursor_reacts.reactants)

        return mapped_products, mapped_precursors

    def apply_one_template_by_idx(
        self,
        _id,
        smiles,
        template_idx,
        calculate_next_probs=True,
        fast_filter_threshold=0.75,
        max_num_templates=100,
        max_cum_prob=0.995,
        template_prioritizers=None,
        template_set=None,
        fast_filter=None,
    ):
        """Applies one template by index.

        Args:
            _id (int): Pathway id used by tree builder.
            smiles (str): SMILES string of molecule to apply template to.
            template_idx (int): index of template to apply.
            calculate_next_probs (bool): Fag to caculate probabilies (template
                relevance scores) for precursors generated by template
                application.
            fast_filter_threshold (float): Fast filter threshold to filter
                bad predictions. 1.0 means use all templates.
            max_num_templates (int): Maximum number of template scores and
                indices to return when calculating next probabilities.
            max_cum_prob (float): Maximum cumulative probabilites to use
                when returning next probabilities.
            template_prioritizers (list): Use to override prioritizers
                created during initialization. This can be a list of
                any Prioritizer instances that implement a predict method
                that accepts (smiles, templates, max_num_templates, max_cum_prob)
                as arguments and returns (scores, indices) for templates
                up until max_num_templates or max_cum_prob.
            fast_filter (callable): Use to override fast filter created during
                initialization.
            template_set (str): Name of template set to use when multiple
                template sets are available.

        Returns:
            List of outcomes wth (_id, smiles, template_idx, precursors, fast_filter_score)
        """
        if template_prioritizers is None:
            template_prioritizers = self.template_prioritizers

        if template_set is None:
            template_set = self.template_sets[0]

        if fast_filter is None:
            fast_filter = self.fast_filter

        mol = Chem.MolFromSmiles(smiles)
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        mol = rdchiralReactants(smiles)

        all_outcomes = []
        seen_reactants = {}
        seen_reactant_combos = []

        template = self.get_one_template_by_idx(template_idx, template_set)

        try:
            template["rxn"] = rdchiralReaction(template["reaction_smarts"])
        except ValueError:
            all_outcomes.append(
                (_id, smiles, template_idx, [], 0.0, template_set)
            )  # dummy outcome
            return all_outcomes

        for precursor in self.apply_one_template(mol, template):
            reactant_smiles = precursor["smiles"]
            if reactant_smiles in seen_reactant_combos:
                continue
            seen_reactant_combos.append(reactant_smiles)
            if smiles in precursor["smiles_split"]:
                continue
            fast_filter_score = fast_filter(reactant_smiles, smiles)
            if fast_filter_score < fast_filter_threshold:
                continue

            reactants = []
            if calculate_next_probs:
                for reactant_smi in precursor["smiles_split"]:
                    if reactant_smi not in seen_reactants:
                        results = []
                        for template_prioritizer in template_prioritizers:
                            scores, indices = template_prioritizer.predict(
                                reactant_smi,
                                max_num_templates=max_num_templates,
                                max_cum_prob=max_cum_prob,
                            )
                            results.extend(
                                zip(
                                    scores.tolist(),
                                    indices.tolist(),
                                    [template_prioritizer.template_set] * len(indices),
                                )
                            )
                        # Re-sort predictions from all prioritizers by score
                        results.sort(key=lambda x: x[0], reverse=True)
                        scores, indices, sources = zip(*results)
                        scores, indices, sources = (
                            list(scores),
                            list(indices),
                            list(sources),
                        )
                        value = 1  # Placeholder value for the node, normally from a value network
                        seen_reactants[reactant_smi] = (
                            reactant_smi,
                            scores,
                            indices,
                            value,
                            sources,
                        )
                    reactants.append(seen_reactants[reactant_smi])
                all_outcomes.append(
                    (
                        _id,
                        smiles,
                        template_idx,
                        reactants,
                        fast_filter_score,
                        template_set,
                    )
                )
            else:
                all_outcomes.append(
                    (
                        _id,
                        smiles,
                        template_idx,
                        precursor["smiles_split"],
                        fast_filter_score,
                        template_set,
                    )
                )
        if not all_outcomes:
            all_outcomes.append(
                (_id, smiles, template_idx, [], 0.0, template_set)
            )  # dummy outcome

        return all_outcomes

    def retrieve_template_metadata(self, template_ids, template_sets=None):
        """
        Retrieve metadata for the given list of template IDs.

        Args:
            template_ids (list): template IDs to look up
            template_sets (list, optional): list of template sets corresponding to each template id

        Returns:
            dict containing `tforms`, `num_examples`, and `necessary_reagent`
        """
        if template_sets is None:
            template_sets = [self.template_sets[0]] * len(template_ids)

        templates_by_set = {}
        for template_id, template_set in zip(template_ids, template_sets):
            templates_by_set.setdefault(template_set, []).append(template_id)

        templates = []
        for template_set, template_ids in templates_by_set.items():
            templates.extend(
                x
                for x in self.templates_by_set[template_set]
                if x["index"] in template_ids
            )

        return {
            "tforms": [str(t.get("_id", -1)) for t in templates],
            "tsources": [t.get("template_set") for t in templates],
            "num_examples": int(sum([t.get("count", 1) for t in templates])),
            "necessary_reagent": templates[0].get("necessary_reagent", ""),
        }


if __name__ == "__main__":
    MyLogger.initialize_logFile()
    t = RetroTransformer()
    t.load()  # chiral=True, refs=False, rxns=True)
    # def get_outcomes(
    #             self, smiles, precursor_prioritizer=None,
    #             template_set='reaxys', template_prioritizer=None,
    #             fast_filter=None, fast_filter_threshold=0.75,
    #             max_num_templates=100, max_cum_prob=0.995,
    #             cluster=None, cluster_settings={},
    #             **kwargs
    # ):
    # Test using a chiral molecule
    # outcomes = t.get_outcomes('CCOC(=O)[C@H]1C[C@@H](C(=O)N2[C@@H](c3ccccc3)CC[C@@H]2c2ccccc2)[C@@H](c2ccccc2)N1')#, \
    #     #100, (gc.relevanceheuristic, gc.relevance))
    # print(outcomes)

    # #Test using a molecule that give many precursors
    # outcomes = t.get_outcomes('CN(C)CCOC(c1ccccc1)c2ccccc2')#, \
    #     #100, (gc.relevanceheuristic, gc.relevance))
    # print(outcomes)

    # test with one template
    outcomes = t.apply_one_template_by_idx(
        1,
        "CCOC(=O)[C@H]1C[C@@H](C(=O)N2[C@@H](c3ccccc3)CC[C@@H]2c2ccccc2)[C@@H](c2ccccc2)N1",
        109659,
    )

    print(outcomes)
