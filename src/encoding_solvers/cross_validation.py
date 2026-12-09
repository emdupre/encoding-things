import warnings
from pathlib import Path

import numpy as np


def leave_one_THINGSplus_out(cat53_X, cat53_y):
    """
    Parameters
    ----------
    sub_name : str
        Subject name
    data_dir : str

    Returns
    -------
    X : np.arr
    y : np.arr
    groups : np.arr

    Note
    ----
    The resulting train, test splits will be of unequal sizes ;
    that is, images that are not labelled "animal" may also be not labelled
    "breakfast food," and so assigned to the training split multiple times.
    The resulting distribution of labels is known to have a significant
    rightward-skew given the pre-existing label distribution (i.e., the category
    "animal" is more likely to occur overall).
    """
    groups = []
    X = []
    y_idx = []
    for grp_lbl in range(53):
        for idx, (y_, X_) in enumerate(zip(cat53_y, cat53_X)):
            if y_[grp_lbl] == 1:
                X.append(X_)
                y_idx.append(idx)
                groups.append(grp_lbl + 1)

    X = np.asarray(X)
    y_idx = np.asarray(y_idx)
    groups = np.asarray(groups)

    return X, y_idx, groups


def define_groups(cv_strategy, sub_name, data_dir, space="T1w", feat_model="clip"):
    """
    Note that "category" will return `incl_labels` corresponding
    to image categories (e.g., 'acorn')
    and "image" will return `incl_labels` corresponding
    to image identities (e.g., 'acorn_01b').

    Note that we are not currently using inner_groups and only separating
    by image type.
    """
    if sub_name in ["sub-01", "sub-02", "sub-03", "sub-06"]:
        dataset = "THINGS"
    else:
        space = "fsaverage"
        dataset = "nsd"

    groups = np.loadtxt(
        Path(
            data_dir,
            dataset,
            "encoding.inputs",
            space,
            sub_name,
            (
                f"{sub_name}_stim_labels.txt"
                if dataset == "things"
                else f"{sub_name}_shared1000_trialStimuli.txt"
            ),
        ),
        dtype=np.str_,
    )
    inner_groups = np.loadtxt(
        Path(
            data_dir,
            dataset,
            "encoding.inputs",
            space,
            sub_name,
            (
                f"{sub_name}_session_labels.txt"
                if dataset == "things"
                else f"{sub_name}_shared1000_trialSessions.txt"
            ),
        ),
        dtype=np.str_,
    )

    if cv_strategy == "kfold":
        return None, inner_groups

    if cv_strategy == "image":
        return groups, inner_groups

    if cv_strategy == "category":
        if dataset == "things":
            groups = np.asarray([g.rsplit("_", 1)[0] for g in groups])
            return groups, inner_groups
        else:
            warnings.warn(
                "Category-based cross-validation is not currently supported for NSD."
            )
