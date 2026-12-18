import pickle
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

Q = 99


def _get_solver_colors(solver):
    solver_colors = {
        "sklearn": "pink",
        "rrr": "mediumorchid",
        "ompCV": "cornflowerblue",
        "ompCV_ridge": "mediumaquamarine",
        "mlp": "teal",
    }

    return solver_colors[solver]


def _get_solver_names(solver):
    solver_plot_names = {
        "sklearn": "Ridge",
        "rrr": "Reduced Rank Ridge",
        "ompCV": "Orthogonal Matching Pursuit (OMP)",
        "ompCV_ridge": "OMP-refined Ridge",
        "mlp": "Multi-layer Perceptron",
    }
    return solver_plot_names[solver]


def _set_auto_yaxis(axes, all_values, scale="auto", log_ratio=10):
    """Set a shared y scale and limits from the data.

    scale: 'auto' | 'log' | 'linear'
    'auto' uses log if max/min >= log_ratio (and all values > 0).
    """
    vmin, vmax = np.min(all_values), np.max(all_values)

    if scale == "auto":
        use_log = vmin > 0 and (vmax / vmin) >= log_ratio
    else:
        use_log = scale == "log"

    ax = axes[0]  # sharey=True, so one axis is enough
    if use_log:
        ax.set_yscale("log")
        pad = 10**0.3  # about half a decade of padding
        ax.set_ylim(vmin / pad, vmax * pad)
    else:
        ax.set_yscale("linear")
        pad = max(1, 0.1 * (vmax - vmin))
        ax.set_ylim(vmin - pad, vmax + pad)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # ranks are integers


def extract_solver_params(reg_params_all, solver="rrr"):
    """Reshape reg_params_all[roi][percent][solver] -> {roi: {percent: {solver: values}}}.

    Percents where the solver is missing are skipped.
    """
    return {
        roi: {
            pct_key: {solver: params[solver]}
            for pct_key, params in percents.items()
            if solver in params
        }
        for roi, percents in reg_params_all.items()
    }


def load_pkl_keys(results_pkl):
    """
    Grab fields necessary for plotting from a given results.pkl file.

    Parameters
    ----------
    results_pkl : str
        Pathname

    Returns
    -------
    test_scores: list
    reg_params: list
    fit_times: list
    """
    with open(results_pkl, "rb") as p:
        scores = pickle.load(p)

    test_scores = scores["per_target_test_scores"]
    fit_times = scores["fit_time"]
    n_train_samples = [len(idx) for idx in scores["indices"]["train"]]
    explainable_variance = scores["explainable_variance"]

    if "nsd_space-fsaverage" in str(results_pkl):
        brain_synth_score = scores["brain_synth_score"]
    else:
        brain_synth_score = None

    # grab different regularization params for each of the solvers handle
    reg_params = []
    if "ompCV.pkl" in str(results_pkl):
        for fold in scores["estimator"]:
            n_coefs = []
            for feature_pl in fold.estimators_:
                n_coefs.append(
                    feature_pl.named_steps[
                        "orthogonalmatchingpursuitcv"
                    ].n_nonzero_coefs_
                )
            reg_params.append(np.asarray(n_coefs))
    elif "ompCV_ridge.pkl" in str(results_pkl):
        for fold in scores["estimator"]:
            n_coefs = []
            for feature_pl in fold.estimators_:
                n_coefs.append(
                    feature_pl.named_steps["ompselectridge"].omp_n_nonzero_coefs_
                )
            reg_params.append(np.asarray(n_coefs))
    elif "rrr" in str(results_pkl):
        reg_params = scores["ranks"]
    else:
        reg_params = scores["alphas"]

    return (
        test_scores,
        reg_params,
        fit_times,
        n_train_samples,
        explainable_variance,
        brain_synth_score,
    )


def create_results_dict(sub_name, roi, solver, metric, data_percent, data_path):
    """
    Create a results dictionary for a given subject, ROI, and metric.

    Parameters
    ----------
    sub_name: str
    roi: str
    metric: str
    data_path: str of Path-like
    """
    res_dict = defaultdict()

    results_pkl = list(
        Path(data_path).rglob(
            f"{sub_name}*_roi-{roi}_dataPercent-{data_percent}_cv-kfold_{metric}_{solver}.pkl"
        )
    )[0]
    (
        test_scores,
        reg_params,
        fit_times,
        n_train_samples,
        explainable_variance,
        brain_synth_score,
    ) = load_pkl_keys(results_pkl)

    res_dict["test_scores"] = test_scores
    res_dict["regularization_params"] = reg_params
    res_dict["fit_times"] = fit_times
    res_dict["n_train_samples"] = n_train_samples
    res_dict["explainable_variance"] = explainable_variance
    res_dict["brain_synth_score"] = brain_synth_score

    return res_dict


def compute_quantile_and_std(test_scores, q=0.9, ddof=1):
    """
    From results_dict[solver] (list of n_folds arrays, each array =
    per-target scores for that fold), compute:
      - quantile_scores[solver]: mean across folds of the q-quantile
        of the per-target scores within each fold
      - std_scores[solver]: std across folds of those per-fold
        q-quantiles (used as the error bar on the bar plot)

    ddof=1 gives the sample std (usually preferable with few folds);
    use ddof=0 to match np.std's default.
    """
    folds = [np.asarray(fold) for fold in test_scores]
    fold_quantiles = np.array([np.quantile(f, q) for f in folds])

    quantile_scores = fold_quantiles.mean()
    std_scores = fold_quantiles.std(ddof=ddof)

    return quantile_scores, std_scores


def gather_test_scores(sub_name, roi, data_path, metric="r2_score", data_percent=1.0):
    """
    Parameters
    ----------
    sub_name: str
    roi: str
    data_path: str or Path-like
    metric: str

    Returns
    -------
    scores: dict
    highest_scores: dict
    std_scores: dict
    """
    solvers = ["sklearn", "rrr"]  # "himalaya", "ompCV", "ompCV_ridge", "mlp"
    scores = defaultdict()
    highest_scores = defaultdict()
    std_scores = defaultdict()
    reg_params = defaultdict()

    for solver in solvers:
        try:
            res_dict = create_results_dict(
                sub_name, roi, solver, metric, data_percent, data_path
            )
            test_scores = res_dict["test_scores"]
            highest_test_scores, std_test_scores = compute_quantile_and_std(
                test_scores, q=float(f"0.{Q}"), ddof=1
            )

            scores[solver] = test_scores
            highest_scores[solver] = highest_test_scores
            std_scores[solver] = std_test_scores
            reg_params[solver] = res_dict["regularization_params"]

        except FileNotFoundError:
            warnings.warn(
                f"{solver} results do not exist on {data_path}. "
                f"Verify that this solver has been run for {sub_name}, {roi} "
            )
            pass

    expl_var = res_dict["explainable_variance"]
    brain_synth_score = res_dict["brain_synth_score"]

    return scores, highest_scores, std_scores, reg_params, expl_var, brain_synth_score
