import pickle
from pathlib import Path

import click
import numpy as np
import scipy
from himalaya.scoring import correlation_score
from sklearn.metrics import r2_score

from encoding_solvers.cross_validation import define_groups
from encoding_solvers.solvers import (
    mlp_pytorch,
    ompCV_ridge_sklearn,
    ompCV_sklearn,
    ridgeCV_rrr,
    ridgeCV_sklearn,
)


def explainable_variance(y_matrix, bias_correction=True, do_zscore=True):
    """
    Adapted from gallantlab/himalaya
    BSD 3-Clause License
    Copyright (c) 2020, the himalaya developers All rights reserved.

    Compute explainable variance for a set of voxels.

    Parameters
    ----------
    y_matrix : array of shape (n_repeats * n_stimuli, n_voxels)
        fMRI responses of the repeated test set.
    bias_correction: bool
        Perform bias correction based on the number of repetitions.
    do_zscore: bool
        z-score the data in time. Only set to False if your data time courses
        are already z-scored.

    Returns
    -------
    ev : array of shape (n_voxels, )
        Explainable variance per voxel.
    """
    n_repeats = 3  # NOTE : Hard-coded for THINGS dataset
    n_stimuli, n_voxels = y_matrix.shape
    data = y_matrix.reshape((n_stimuli // n_repeats, n_repeats, n_voxels)).swapaxes(
        0, 1
    )

    if do_zscore:
        data = scipy.stats.zscore(data, axis=1)

    mean_var = data.var(axis=1, dtype=np.float64, ddof=1).mean(axis=0)
    var_mean = data.mean(axis=0).var(axis=0, dtype=np.float64, ddof=1)
    expl_var = var_mean / mean_var

    if bias_correction:
        n_repeats = data.shape[0]
        expl_var = expl_var - (1 - expl_var) / (n_repeats - 1)
    return expl_var


@click.command()
@click.option(
    "--sub_name",
    type=click.Choice(
        ["sub-01", "sub-02", "sub-03", "sub-06", "subj01", "subj02", "subj05", "subj07"]
    ),
    default="sub-01",
    help="Subject identifier.",
)
@click.option(
    "--roi",
    default=None,
    type=click.Choice(
        [None, "EBA", "FFA", "OFA", "pSTS", "MPA", "OPA", "PPA", "V1", "V2"]
    ),
    help="Region-of-interest",
)
@click.option(
    "--cv_strategy",
    type=click.Choice(["image", "category", "kfold", "multilabel"]),
    default="image",
    help="Cross-validation strategy",
)
@click.option(
    "--solver",
    default="himalaya",
    type=click.Choice(["sklearn", "rrr", "ompCV", "ompCV_ridge", "mlp"]),
    help="Engine for running encoding analyses. Must be either 'sklearn' "
    "'rrr', 'ompCV', 'ompCV_ridge', or 'mlp'.",
)
@click.option(
    "--scoring_metric",
    type=click.Choice(["r2_score", "correlation_score"]),
    default="r2_score",
    help="Desired scoring metric. Currently only 'r2_score' and 'correlation_score' "
    "are supported.",
)
@click.option(
    "--feat_model",
    type=click.Choice(["clip", "clip-all-layers", "dino"]),
    default="clip",
    help="Feature embedding to use for encoding analysis. Must be either "
    "'clip', 'clip-all-layers', or 'dino'.",
)
@click.option(
    "--data_dir",
    # default="/home/emdupre/links/projects/rrg-pbellec/emdupre/things.betas",
    default="/Users/emdupre/Desktop/UdeM-Projects/",
    help="Data directory.",
)
@click.option(
    "--data_percentage",
    type=click.FloatRange(0, 1, min_open=True),
    default=1,
    help="Percentage of data to include in analysis. Must be between 0 and 1.",
)
def main(
    sub_name,
    roi,
    cv_strategy,
    solver,
    scoring_metric,
    feat_model,
    data_dir,
    data_percentage=1,
):
    """ """
    if sub_name in ["sub-01", "sub-02", "sub-03", "sub-06"]:
        space = "T1w"
        dataset = "things"
    else:
        space = "fsaverage"
        dataset = "nsd"

    # set scoring function callable from string
    if scoring_metric == "r2_score":
        scoring = r2_score
    if scoring_metric == "correlation_score":
        scoring = correlation_score

    # load data
    if dataset == "things":
        fname = f"{sub_name}_stim_features.npy"
    elif dataset == "nsd":
        fname = f"{sub_name}_shared1000_{feat_model}-trialFeatures.npy"

    X_matrix = np.load(
        Path(
            data_dir,
            dataset,
            "encoding.inputs",
            f"{feat_model}-features",
            fname,
        )
    )

    if roi is not None:
        if dataset == "things":
            fname = f"{sub_name}_space-{space}_roi-{roi}_brain_responses.npy"
            synth_preds = None
        elif dataset == "nsd":
            fname = f"{sub_name}_shared1000_{space}_roi-{roi}_trialBetas.npy"
            synth_preds = np.load(
                Path(
                    data_dir,
                    dataset,
                    "encoding.inputs",
                    space,
                    sub_name,
                    f"{sub_name}_shared1000_roi-{roi}_brain-synthesizer-predictions.npy",
                )
            )

        y_matrix = np.load(
            Path(
                data_dir,
                dataset,
                "encoding.inputs",
                space,
                sub_name,
                fname,
            )
        )
    else:
        if dataset == "things":
            fname = f"{sub_name}_space-{space}_brain_responses.npy"
            synth_preds = None
        elif dataset == "nsd":
            fname = f"{sub_name}_shared1000_{space}-trialBetas.npy"
            synth_preds = np.load(
                Path(
                    data_dir,
                    dataset,
                    "encoding.inputs",
                    space,
                    sub_name,
                    f"{sub_name}_shared1000_brain-synthesizer-predictions.npy",
                )
            )

        y_matrix = np.load(
            Path(
                data_dir,
                dataset,
                "encoding.inputs",
                space,
                sub_name,
                fname,
            )
        )

    # ignore inner groups for now
    groups, _ = define_groups(cv_strategy, sub_name, data_dir, space, feat_model)

    # Apply data_percentage, subset data if data_percentage < 1. This assumes
    # that the data is ordered by stimulus, and that each stimulus repeated
    # n_repeats times. Subset the images according to percentage.
    n_repeats = 3  # NOTE : Hard-coded for THINGS dataset
    n_stimuli_total = len(X_matrix) // n_repeats
    n_stimuli_kept = int(data_percentage * n_stimuli_total)
    n_samples = n_stimuli_kept * n_repeats
    print(
        f"Data percentage is {data_percentage}, "
        f"using {n_samples} samples for train and test."
    )
    X_matrix = X_matrix[:n_samples]
    y_matrix = y_matrix[:n_samples]
    if groups is not None:
        groups = groups[:n_samples]
    if synth_preds is not None:
        synth_preds = synth_preds[:n_samples]
        brain_synth_score = scoring(y_matrix, synth_preds, multioutput="raw_values")

    if solver == "sklearn":
        scores = ridgeCV_sklearn(
            X_matrix,
            y_matrix,
            groups=groups,
            scoring=scoring,
            cv_strategy=cv_strategy,
        )

    elif solver == "rrr":
        scores = ridgeCV_rrr(
            X_matrix,
            y_matrix,
            ranks=[2**i for i in range(7)],
            groups=groups,
            scoring=scoring,
            cv_strategy=cv_strategy,
        )

    elif solver == "ompCV":
        scores = ompCV_sklearn(
            X_matrix,
            y_matrix,
            groups=groups,
            scoring=scoring,
            cv_strategy=cv_strategy,
            max_nonzero_coefs=100,
            inner_cv=5,
        )

    elif solver == "ompCV_ridge":
        scores = ompCV_ridge_sklearn(
            X_matrix,
            y_matrix,
            groups=groups,
            scoring=scoring,
            cv_strategy=cv_strategy,
            max_nonzero_coefs=100,
            inner_cv=5,
        )

    elif solver == "mlp":
        scores = mlp_pytorch(
            X_matrix,
            y_matrix,
            groups=groups,
            scoring=scoring,
            cv_strategy=cv_strategy,
            batch_size=64,
        )

    expl_var = explainable_variance(y_matrix)
    scores["explainable_variance"] = expl_var
    scores["brain_synth_score"] = brain_synth_score if synth_preds is not None else None

    if roi is None:
        roi = "wholebrain"

    out_dir = Path(data_dir, f"encoding-results_{feat_model}")
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
    out_file = Path(
        out_dir,
        f"{sub_name}_{dataset}_space-{space}_roi-{roi}_dataPercent-{data_percentage}_cv-{cv_strategy}_{scoring_metric}_{solver}.pkl",
    )

    # if not out_file.is_file():
    with open(out_file, "wb") as f:
        pickle.dump(scores, f)

    # to un-pickle
    # with open(out_file, 'rb') as f:
    #     check = pickle.load(f)


if __name__ == "__main__":
    main()
