"""Local web interface for OGS (Streamlit). Start it with `ogs ui`."""
from __future__ import annotations

import io
import logging
import tempfile
import threading
import zipfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml
from streamlit import config as st_config

from ogs.config import METRICS, Config, DataConfig
from ogs.data import load_dataset
from ogs.errors import OGSError
from ogs.example import make_example
from ogs.runner import run, save_result

AUTHOR = "Rayol Neto"
EMAIL = "rayol.neto@gmail.com"
ARTICLE_TITLE = "A Gene Selection Method Based on Outliers for Breast Cancer Subtype Classification"
ARTICLE_URL = "https://ieeexplore.ieee.org/abstract/document/9635691/"
FILE_TYPES = ["csv", "tsv", "txt", "gz"]
SCORINGS = ["f1_macro", "balanced_accuracy", "accuracy", "matthews_corrcoef", "roc_auc", "average_precision"]
APPROACH_NAMES = {"opposite": "Opposite outlier", "normal": "Outlier versus normal", "both": "Both (union)"}
METRIC_NAMES = {"precision": "Precision", "recall": "Recall", "f1": "F1", "accuracy": "Accuracy", "mcc": "MCC",
                "auprc": "AUPRC", "specificity": "Specificity", "npv": "NPV"}
CLASSIFIER_NAMES = {"svm": "SVM", "knn": "KNN", "xgboost": "XGBoost"}
BLUES_LIGHT = ["#cce3fd", "#257de0", "#0e3d7e"]
BLUES_DARK = ["#0e3d7e", "#338ced", "#cce3fd"]


def main() -> None:
    st.set_page_config(page_title="OGS", page_icon="🧬", layout="wide")
    title, theme = st.columns([4, 1], vertical_alignment="center")
    title.title("OGS: Outlier-based Gene Selection")
    title.caption("Upload your dataset, adjust the steps of the method and run. Files stay on this computer.")
    with theme:
        theme_selector()

    data_tab, config_tab, run_tab, predict_tab = st.tabs(
        ["1. Data", "2. Configuration", "3. Run and results", "4. Classify new samples"])
    with data_tab:
        dataset = data_section()
    with config_tab:
        config = config_section(dataset) if dataset else None
        if not dataset:
            st.info("Upload the training set in the **1. Data** tab to configure the method.")
    with run_tab:
        run_section(dataset, config)
    with predict_tab:
        predict_section()
    footer()
    if st.session_state.pop("theme_changed", False):
        # The browser only receives the new theme at the start of a run. Rerunning here, after every
        # widget has been drawn, keeps the uploads and the configuration.
        st.rerun()


def theme_selector() -> None:
    if "theme" not in st.session_state:
        current = st_config.get_option("theme.base") or st.context.theme.type
        st.session_state.theme = "Dark" if current == "dark" else "Light"
    st.radio("Theme", ["Light", "Dark"], horizontal=True, key="theme", on_change=apply_theme)


def apply_theme() -> None:
    # Applies to the whole server, which is fine for a local, single-user app.
    st_config.set_option("theme.base", st.session_state.theme.lower())
    st.session_state.theme_changed = True


def footer() -> None:
    st.divider()
    st.markdown(f"Developed by **{AUTHOR}** · Contact: [{EMAIL}](mailto:{EMAIL})")
    st.markdown(f"Implementation of the method described in [{ARTICLE_TITLE}]({ARTICLE_URL}), "
                "IEEE/ACM Transactions on Computational Biology and Bioinformatics, 2022.")


# ---------- files ----------

def workdir() -> Path:
    """Temporary folder of the session, deleted when the session ends."""
    if "workdir" not in st.session_state:
        st.session_state.workdir = tempfile.TemporaryDirectory(prefix="ogs-")
    return Path(st.session_state.workdir.name)


def store(upload, role: str) -> str:
    """Save the uploaded file only once and return its path."""
    folder = workdir() / role
    path = folder / Path(upload.name.replace("\\", "/")).name
    if st.session_state.get(f"stored_{role}") != upload.file_id or not path.exists():
        folder.mkdir(exist_ok=True)
        for old in folder.iterdir():
            old.unlink()
        path.write_bytes(upload.getbuffer())
        st.session_state[f"stored_{role}"] = upload.file_id
    return str(path)


def clean(message: object) -> str:
    """Replace temporary paths with the names of the uploaded files."""
    text = str(message)
    for role in ("train", "train_labels", "test", "test_labels", "new", "example"):
        text = text.replace(f"{workdir() / role}/", "")
    return text


def example_files() -> tuple[str, str]:
    folder = workdir() / "example"
    train, test = folder / "example_train.csv", folder / "example_test.csv"
    if not test.exists():
        folder.mkdir(exist_ok=True)
        for path, sizes, seed, prefix in ((train, (25, 20, 35, 25), 0, "TR"), (test, (12, 10, 15, 12), 1, "TE")):
            X, y = make_example(sizes, seed=seed, sample_prefix=prefix)
            X.insert(0, "subtype", y)
            X.to_csv(path)
    return str(train), str(test)


@st.cache_data(show_spinner=False, max_entries=8)
def peek(path: str, version: str, separator: str | None) -> tuple[list[str], list[str]]:
    """Columns of the file and, among them, the non-numeric ones (candidate class or metadata)."""
    name = path.lower().removesuffix(".gz")
    sep = separator or ("\t" if name.endswith((".tsv", ".txt")) else ",")
    head = pd.read_csv(path, sep=sep, nrows=200)
    text = [c for c, kind in head.dtypes.items() if not pd.api.types.is_numeric_dtype(kind)]
    return [str(c) for c in head.columns], [str(c) for c in text]


# ---------- 1. data ----------

def data_section() -> dict | None:
    source = st.radio("What will you use?", ["Training only", "Training and test", "Example data (synthetic)"],
                      horizontal=True, key="source")
    if source.startswith("Example"):
        train, test = example_files()
        return load_and_summarize({"train": train, "test": test, "label_column": "subtype"}, "example")

    with_test = source == "Training and test"
    if not with_test:
        st.caption("Without a test set, performance is estimated on the training set (cross-validation or holdout).")
    left, right = st.columns(2)
    orientation = left.radio(
        "Matrix format", ["samples_in_rows", "genes_in_rows"], key="orientation",
        format_func={"samples_in_rows": "Samples in rows, genes in columns",
                     "genes_in_rows": "Genes in rows, samples in columns"}.get)
    genes_in_rows = orientation == "genes_in_rows"
    separate = genes_in_rows or right.checkbox("The classes are in a separate file", key="separate_labels")
    if genes_in_rows:
        right.info("In this format, the classes come in a separate file: sample ID and class.")
    format_help(genes_in_rows)

    options: dict = {"orientation": orientation}
    ids = []
    roles = [("train", "Training")] + ([("test", "Test")] if with_test else [])
    missing = False
    for column, (role, title) in zip(st.columns(len(roles)), roles):
        for suffix, text in [("", "expression matrix")] + ([("_labels", "classes")] if separate else []):
            upload = column.file_uploader(f"{title}: {text}", type=FILE_TYPES, key=f"upload_{role}{suffix}")
            if upload is None:
                missing = True
            else:
                options[role + suffix] = store(upload, role + suffix)
                ids.append(upload.file_id)
    with st.expander("Reading options"):
        a, b = st.columns(2)
        separator = {"Automatic": None, "Comma": ",", "Semicolon": ";", "Tab": "\t"}[
            a.selectbox("Separator", ["Automatic", "Comma", "Semicolon", "Tab"], key="separator",
                        help="Automatic: comma for .csv, tab for .tsv and .txt.")]
        options["separator"] = separator
        options["duplicate_genes"] = b.selectbox(
            "Duplicate genes", ["error", "mean", "first"], key="duplicates",
            format_func={"error": "Warn and stop", "mean": "Use the mean", "first": "Use the first"}.get)
    if missing:
        st.info("Upload the file(s) above to continue.")
        return None

    try:
        columns, text_columns = peek(options["train"], ids[0], separator)
        label_columns, label_text = (peek(options["train_labels"], ids[1], separator) if separate
                                     else (columns, text_columns))
    except (ValueError, OSError) as exc:   # includes pandas reading errors
        st.error(f"Could not read the file: {clean(exc)}")
        return None

    a, b, c = st.columns(3)
    options["id_column"] = a.selectbox(
        "Gene column" if genes_in_rows else "Sample ID column", columns[:20], key=f"id_{ids[0]}",
        accept_new_options=True, help="Usually the first column of the matrix.")
    # Plausible candidates only: listing tens of thousands of genes would freeze the browser.
    first = {label_columns[0], options["id_column"]}
    likely = [x for x in label_text if x not in first]
    edges = [x for x in label_columns[1:11] + label_columns[-10:] if x not in first]
    known = [x for x in likely + edges if x.lower() in ("subtype", "class", "classe", "label", "subtipo")]
    candidates = list(dict.fromkeys(known + likely + edges))
    label = b.selectbox("Class column", candidates, key=f"label_{ids[1] if separate else ids[0]}",
                        accept_new_options=True, help="If it is not in the list, type the column name.")
    if not label:
        st.info("Choose the column that contains the class.")
        return None
    options["label_column"] = label
    extra = [x for x in text_columns if x not in (options["id_column"], label)]
    options["ignore_columns"] = c.multiselect(
        "Columns to ignore (metadata)", list(dict.fromkeys(extra + columns[1:11] + columns[-10:])),
        default=extra, key=f"ignore_{ids[0]}_{label}", accept_new_options=True,
        help="Text columns are already selected. Numeric metadata, such as age, must be added by you; "
             "otherwise they will be treated as genes.")
    return load_and_summarize(options, tuple(ids))


def format_help(genes_in_rows: bool) -> None:
    with st.expander("How the data should look"):
        if genes_in_rows:
            a, b = st.columns(2)
            a.markdown("**Matrix:** first column with the gene, one column per sample.\n\n"
                       "| gene | S001 | S002 |\n|---|---|---|\n| TP53 | 0.52 | 0.11 |\n| ESR1 | -2.10 | 1.87 |")
            b.markdown("**Classes:** first column with the sample ID and one column with the class.\n\n"
                       "| sample | subtype |\n|---|---|\n| S001 | Basal |\n| S002 | LumA |")
        else:
            st.markdown("First column with the sample ID, one column with the class; all the others are genes.\n\n"
                        "| sample | TP53 | ESR1 | subtype |\n|---|---|---|---|\n"
                        "| S001 | 0.52 | -2.10 | Basal |\n| S002 | 0.11 | 1.87 | LumA |")
        st.markdown(
            "- `.csv`, `.tsv` or `.txt` files, optionally `.gz`. The decimal separator is a dot.\n"
            "- Missing data must be empty or `NA`, not 0.\n"
            "- Unique sample IDs and at least two classes. With fewer than 10 samples per class, "
            "results are unreliable.\n"
            "- Values already normalized between samples (TPM, FPKM, log-ratio...), not raw counts.\n"
            "- The test set needs the class column and the same gene identifiers and scale as the training set. "
            "For samples without a class, use tab 4 after training.")


def load_and_summarize(options: dict, ids) -> dict | None:
    key = (ids, repr(options))
    if st.session_state.get("dataset_key") != key:
        # A new dataset discards the previous one before loading.
        st.session_state.pop("dataset", None)
        st.session_state.dataset_key = None
        try:
            with st.spinner("Reading the data..."):
                data = DataConfig(**options)
                X, y = load_dataset(data.train, data.train_labels, data)
                parts = {"Training": describe(X, y)}
                genes, common = set(X.columns), None
                if data.test:
                    X_test, y_test = load_dataset(data.test, data.test_labels, data)
                    parts["Test"] = describe(X_test, y_test)
                    common = len(genes & set(X_test.columns))
        except (OGSError, ValueError, OSError) as exc:
            st.error(clean(exc))
            return None
        st.session_state.dataset = {"options": options, "parts": parts, "common": common, "key": key,
                                    "classes": sorted(y.unique()), "smallest": int(y.value_counts().min())}
        st.session_state.dataset_key = key
    dataset = st.session_state.dataset

    st.subheader("Summary")
    for column, (name, part) in zip(st.columns(len(dataset["parts"])), dataset["parts"].items()):
        with column.container(border=True):
            st.markdown(f"**{name}**")
            a, b, c = st.columns(3)
            a.metric("Samples", part["samples"])
            b.metric("Genes", part["genes"])
            c.metric("Missing data", f"{part['missing']:.1%}")
            st.dataframe(part["counts"], hide_index=True)
            st.caption(f"Values from {part['min']:.3g} to {part['max']:.3g}")
    if dataset["common"] is not None:
        st.write(f"Genes in common between training and test: **{dataset['common']}** (only these will be used).")
        if dataset["common"] == 0:
            st.error("Training and test sets have no genes in common. Do they use the same type of identifier?")
            return None
        unseen = set(dataset["parts"]["Test"]["counts"]["Class"]) - set(dataset["classes"])
        if unseen:
            st.error(f"The test set has class(es) absent from the training set: {sorted(unseen)}")
            return None
    if len(dataset["classes"]) < 2:
        st.error("At least two classes are required in the training set.")
        return None
    if len(dataset["classes"]) > 20:
        st.warning(f"{len(dataset['classes'])} classes were found. Is the class column right?")
    if dataset["smallest"] < 10:
        st.warning("Some class has fewer than 10 training samples; results will be unreliable.")
    train = dataset["parts"]["Training"]
    if train["min"] >= 0:
        log2 = " and **log2(x + 1)**" if train["max"] > 50 else ""
        st.info(f"The values do not seem to be centered at zero. In tab 2, under Preprocessing, consider "
                f"**z-score** normalization{log2}.")
    return dataset


def describe(X: pd.DataFrame, y: pd.Series) -> dict:
    counts = y.value_counts().rename_axis("Class").reset_index(name="Samples")
    return {"samples": X.shape[0], "genes": X.shape[1], "missing": X.isna().to_numpy().mean(),
            "min": X.min().min(), "max": X.max().max(), "counts": counts}


# ---------- 2. configuration ----------

def config_section(dataset: dict) -> Config | None:
    st.caption("Initial values follow the article whenever it gives a value.")
    raw: dict = {"data": dataset["options"]}
    try:
        with st.expander("Preprocessing"):
            raw["preprocessing"] = preprocessing_form()
        with st.expander("Outlier detection", expanded=True):
            raw["outlier_detection"] = detection_form()
        with st.expander("Outlier approach", expanded=True):
            raw["outlier_approach"] = approach_form(dataset["classes"])
        with st.expander("Gene set narrowing: RFE or Forward Selection", expanded=True):
            raw["gene_selection"] = selection_form(dataset["classes"])
        with st.expander("Classifier", expanded=True):
            raw["classifier"] = classifier_form()
        with st.expander("Order of the hierarchical classifier", expanded=True):
            raw["hierarchy"] = hierarchy_form(dataset["classes"])
        with st.expander("Evaluation and metrics", expanded=True):
            raw["evaluation"] = evaluation_form(dataset)
            a, b = st.columns(2)
            raw["seed"] = a.number_input("Random seed", 0, 2**31 - 1, 42, key="seed")
            raw["n_jobs"] = b.number_input("Parallel cores", -1, 256, -1, key="n_jobs",
                                           help="-1 uses every core.") or -1
        config = Config.from_dict(raw)
    except (OGSError, yaml.YAMLError) as exc:
        st.error(f"Invalid configuration: {exc}")
        return None
    st.download_button("Download configuration (YAML)", portable_yaml(config), "config.yaml", key="download_config",
                       help="Works with `ogs run -c config.yaml`, with the data in the same folder.")
    return config


def preprocessing_form() -> dict:
    a, b, c = st.columns(3)
    return {
        "max_missing_sample": a.slider("Maximum NA per sample", 0.0, 1.0, 0.6, 0.05, key="na_sample",
                                       help="Samples above the limit are removed."),
        "max_missing_gene": a.slider("Maximum NA per gene", 0.0, 1.0, 0.6, 0.05, key="na_gene",
                                     help="Genes above the limit are removed."),
        "normalize": b.selectbox(
            "Normalization per gene", ["none", "zscore", "center", "robust"], key="normalize",
            format_func={"none": "None (already centered)", "zscore": "Z-score", "center": "Center on the median",
                         "robust": "Robust (median and IQR)"}.get),
        "log2": b.checkbox("Apply log2(x + 1)", key="log2", help="For TPM, FPKM or CPM. Requires values >= 0."),
        "impute": c.selectbox("Fill missing values with", ["median", "mean", "zero"], key="impute",
                              format_func={"median": "Median", "mean": "Mean", "zero": "Zero"}.get,
                              help="For the classifier only; missing values never count as outliers."),
    }


def detection_form() -> dict:
    a, b, c = st.columns(3)
    result = {
        "iqr": {
            "multiplier": a.number_input("IQR multiplier", 0.0, 10.0, 1.5, 0.1, key="iqr_multiplier",
                                         help="Limits: Q1 - m x IQR and Q3 + m x IQR."),
            "reference": a.selectbox("IQR computed over", ["sample", "gene"], key="iqr_reference",
                                     format_func={"sample": "The genes of each sample (article)",
                                                  "gene": "Each gene in the other classes"}.get),
        },
        "min_outlier_fraction": b.slider(
            "Minimum fraction to be an outlier", 0.05, 1.0, 0.3, 0.05, key="min_outlier",
            help="The gene must be an outlier in at least this fraction of the class samples."),
        "min_normal_fraction": b.slider(
            "Minimum fraction to be normal", 0.05, 1.0, 0.5, 0.05, key="min_normal",
            help="The gene must be within the limits in at least this fraction of the samples."),
    }
    enabled = c.checkbox("Validate with Isolation Forest", True, key="forest")
    forest: dict = {"enabled": enabled}
    if enabled:
        forest["n_estimators"] = c.number_input("Trees", 10, 5000, 100, 10, key="forest_trees")
        if not c.checkbox("Automatic contamination", True, key="forest_auto"):
            forest["contamination"] = c.number_input(
                "Contamination", 0.001, 0.5, 0.1, 0.01, format="%.3f", key="forest_contamination",
                help="Fraction of genes considered anomalous. Lower is stricter.")
    return {**result, "isolation_forest": forest}


def approach_form(classes: list[str]) -> dict:
    a, b = st.columns(2)
    result: dict = {
        "default": a.radio("Approach", list(APPROACH_NAMES), format_func=APPROACH_NAMES.get, key="approach",
                           captions=["Outlier in the class and opposite outlier in another.",
                                     "Outlier in the class and normal in the others.", None]),
        "opposite_match": b.selectbox("Opposite in", ["any", "all"], key="opposite_match",
                                      format_func={"any": "Any other class", "all": "All other classes"}.get),
        "normal_match": b.selectbox("Normal in", ["all", "any"], key="normal_match",
                                    format_func={"any": "Any other class", "all": "All other classes"}.get),
        "compare_with": b.selectbox(
            "Compare with", ["all", "remaining"], key="compare_with",
            format_func={"all": "All classes", "remaining": "Only those left in the hierarchy"}.get),
    }
    if a.checkbox("If no genes are found, try the other approach", key="fallback"):
        result["if_empty"] = "other_approach"
    if st.checkbox("Set the approach per class", key="approach_by_class",
                   help="In the article: opposite for Basal and Her2, versus normal for the luminals."):
        columns = st.columns(4)
        result["per_class"] = {
            name: columns[i % 4].selectbox(name, list(APPROACH_NAMES), format_func=APPROACH_NAMES.get,
                                           index=list(APPROACH_NAMES).index(result["default"]),
                                           key=f"approach_{name}")
            for i, name in enumerate(classes)}
    return result


def selection_form(classes: list[str]) -> dict:
    a, b, c = st.columns(3)
    method = a.radio("Method", ["rfe", "forward", "none"], key="selection_method",
                     format_func={"rfe": "RFE (article)", "forward": "Forward Selection",
                                  "none": "None (use all candidates)"}.get)
    result: dict = {"method": method}
    if method == "none":
        return result
    # RFE needs per-gene weights, so the chosen classifier (which may be KNN) is only offered for forward.
    estimators = ["svm_linear", "xgboost"] + (["classifier"] if method == "forward" else [])
    result["estimator"] = b.selectbox(
        "Model used for selection", estimators, key=f"estimator_{method}",
        format_func={"svm_linear": "Linear SVM", "xgboost": "XGBoost", "classifier": "The chosen classifier"}.get)
    if result["estimator"] == "svm_linear":
        result["C"] = b.number_input("Linear SVM C", 0.0001, 10000.0, 0.1, format="%.4f", key="selection_C")
    result["cv"] = b.number_input("Selection folds", 2, 20, 5, key="selection_cv")
    result["scoring"] = b.selectbox("Selection metric", SCORINGS, key="selection_scoring")

    count = c.radio("Number of genes", ["Automatic", "Fixed", "Per class"], key="count_mode",
                    help="Automatic: chosen by cross-validation on the training set.")
    if count == "Automatic":
        result["min_genes"] = c.number_input("Minimum", 1, 10000, 1, key="min_genes")
        limit = c.number_input("Maximum (0 = no limit)", 0, 10000, 0, key="max_genes")
        result["max_genes"] = limit or None
    elif count == "Fixed":
        result["n_genes"] = c.number_input("Genes per layer", 1, 10000, 10, key="n_genes")
    else:
        st.caption("The last layer separates two classes and uses the value of the first one in the hierarchy.")
        columns = st.columns(4)
        result["n_genes"] = {name: columns[i % 4].number_input(f"Genes: {name}", 1, 10000, 10, key=f"n_genes_{name}")
                             for i, name in enumerate(classes)}
    if method == "rfe":
        result["rfe_step"] = a.number_input("Genes removed per step", 1, 1000, 1, key="rfe_step")
    else:
        result["forward_patience"] = a.number_input("Stop after N genes without improvement", 1, 100, 5, key="patience")
        result["forward_tol"] = a.number_input("Minimum improvement", 0.0, 1.0, 0.0001, 0.0001, format="%.4f",
                                               key="forward_tol")
        cut = a.number_input("Pre-filter candidates (0 = no)", 0, 100000, 0, key="forward_cut",
                             help="Keeps only the best ones by ANOVA. Faster when there are many candidates.")
        result["forward_max_candidates"] = cut or None
    return result


def classifier_form() -> dict:
    a, b = st.columns([1, 2])
    name = a.radio("Classifier", list(CLASSIFIER_NAMES), format_func=CLASSIFIER_NAMES.get, key="classifier")
    search = a.radio("Hyperparameters", ["grid", "fixed"], key="search",
                     format_func={"grid": "Grid search", "fixed": "Set manually"}.get)
    result: dict = {"name": name, "search": search,
                    "standardize": a.checkbox("Standardize genes in the classifier (z-score)", key="standardize")}
    with b:
        if search == "grid":
            grid = grid_form(name)
            result["grid"] = {name: grid}
            result["cv"] = st.number_input("Grid search folds", 2, 20, 5, key="grid_cv")
            result["scoring"] = st.selectbox("Grid search metric", SCORINGS, key="grid_scoring")
        else:
            result["params"] = {name: params_form(name)}
    return result


def params_form(name: str) -> dict:
    if name == "svm":
        kernel = st.selectbox("kernel", ["linear", "rbf", "poly", "sigmoid"], key="svm_kernel")
        params: dict = {"kernel": kernel, "C": st.number_input("C", 0.0001, 1e6, 0.1, format="%.4f", key="svm_C")}
        if kernel != "linear":
            params["gamma"] = parse_values(st.text_input("gamma", "scale", key="svm_gamma",
                                                         help="scale, auto or a number."), "gamma")[0]
    elif name == "knn":
        params = {"n_neighbors": st.number_input("n_neighbors", 1, 1000, 5, key="knn_k"),
                  "weights": st.selectbox("weights", ["uniform", "distance"], key="knn_weights"),
                  "metric": st.selectbox("metric", ["euclidean", "manhattan", "cosine"], key="knn_metric")}
    else:
        params = {"n_estimators": st.number_input("n_estimators", 1, 10000, 100, key="xgb_trees"),
                  "max_depth": st.number_input("max_depth", 1, 50, 3, key="xgb_depth"),
                  "learning_rate": st.number_input("learning_rate", 0.0001, 1.0, 0.1, format="%.4f", key="xgb_rate")}
    extra = yaml.safe_load(st.text_input("Other parameters (optional)", key=f"extra_{name}",
                                         placeholder="class_weight: balanced" if name == "svm" else "",
                                         help="Use name: value. For several, {a: 1, b: 2}.") or "{}")
    if not isinstance(extra, dict):
        raise OGSError("other parameters must be written as name: value.")
    return {**params, **extra}


def grid_form(name: str) -> list | dict:
    st.caption("Values to try, separated by commas.")

    def values(label: str, default: str) -> list:
        return parse_values(st.text_input(label, default, key=f"grid_{name}_{label}"), label)

    if name == "svm":
        kernels = st.multiselect("kernel", ["linear", "rbf", "poly", "sigmoid"], ["linear", "rbf"], key="grid_kernels")
        if not kernels:
            raise OGSError("choose at least one kernel for the grid.")
        C = values("C", "0.01, 0.1, 1, 10, 100")
        curved = [k for k in kernels if k != "linear"]
        grid: list | dict = [{"kernel": ["linear"], "C": C}] if "linear" in kernels else []
        if curved:
            # gamma has no effect on the linear kernel.
            grid.append({"kernel": curved, "C": C, "gamma": values("gamma", "scale, 0.001, 0.01, 0.1")})
    elif name == "knn":
        grid = {"n_neighbors": values("n_neighbors", "1, 3, 5, 7, 9"),
                "weights": values("weights", "uniform, distance"),
                "metric": values("metric", "euclidean, manhattan")}
    else:
        grid = {"n_estimators": values("n_estimators", "50, 100, 200"), "max_depth": values("max_depth", "2, 3, 5"),
                "learning_rate": values("learning_rate", "0.05, 0.1, 0.3")}
    total = 0
    for part in grid if isinstance(grid, list) else [grid]:
        size = 1
        for options in part.values():
            size *= len(options)
        total += size
    st.caption(f"{total} combinations per layer.")
    return grid


def parse_values(text: str, label: str) -> list:
    """'0.1, 1, scale' -> [0.1, 1, 'scale']"""
    result = []
    for item in (part.strip() for part in text.split(",")):
        if not item:
            continue
        for convert in (int, float, str):
            try:
                result.append(convert(item))
                break
            except ValueError:
                continue
    if not result:
        raise OGSError(f"enter at least one value for {label}.")
    return result


def hierarchy_form(classes: list[str]) -> dict:
    mode = st.radio("How to set the order", ["Automatic", "Manual"], horizontal=True, key="order_mode",
                    captions=["Class with most candidate genes first.", "You choose the class of each layer."])
    if mode == "Automatic":
        return {}
    memory = f"order_{'|'.join(classes)}"
    order = st.session_state.setdefault(memory, list(classes))
    st.caption("Each layer separates one class from the rest. Picking a class already in use swaps the two.")
    columns = st.columns(min(len(classes), 4))
    for i, name in enumerate(order):
        key = f"{memory}_{i}"
        st.session_state.setdefault(key, name)
        label = f"Layer {i + 1}" if i < len(classes) - 1 else "Remaining class"
        columns[i % len(columns)].selectbox(label, classes, key=key, on_change=swap_order, args=(memory, i))
    layers = [f"{name} vs {order[-1] if i == len(order) - 2 else 'rest'}" for i, name in enumerate(order[:-1])]
    st.markdown(" → ".join(f"**{i}.** {text}" for i, text in enumerate(layers, 1)))
    return {"order": list(order)}


def swap_order(memory: str, position: int) -> None:
    """The chosen class swaps places with the one at this position, so no class is repeated or missing."""
    order = st.session_state[memory]
    other = order.index(st.session_state[f"{memory}_{position}"])
    order[position], order[other] = order[other], order[position]
    st.session_state[f"{memory}_{other}"] = order[other]


def evaluation_form(dataset: dict) -> dict:
    a, b = st.columns(2)
    result: dict = {}
    if dataset["options"].get("test"):
        a.write("Evaluation on the uploaded **test** set.")
        result["mode"] = "test"
    else:
        result["mode"] = a.radio("Evaluation (no test set)", ["cv", "holdout", "none"], key="eval_mode",
                                 format_func={"cv": "Cross-validation", "holdout": "Holdout (sets a part aside)",
                                              "none": "Train only, no evaluation"}.get)
        if result["mode"] == "cv":
            result["folds"] = a.number_input("Evaluation folds", 2, 20, max(2, min(5, dataset["smallest"])),
                                             key="eval_folds")
        elif result["mode"] == "holdout":
            result["test_size"] = a.slider("Fraction held out for testing", 0.1, 0.5, 0.3, 0.05, key="test_size")
    if result["mode"] != "none":
        result["metrics"] = b.multiselect("Metrics", METRICS, METRICS, format_func=METRIC_NAMES.get, key="metrics")
        result["auprc_from"] = b.selectbox(
            "AUPRC computed from", ["labels", "scores"], key="auprc_from",
            format_func={"labels": "Predicted labels (article)", "scores": "Model scores"}.get)
    return result


def portable_yaml(config: Config) -> str:
    """Configuration with the uploaded file names in place of the temporary paths."""
    raw = config.to_dict()
    for name in ("train", "train_labels", "test", "test_labels"):
        if raw["data"][name]:
            raw["data"][name] = Path(raw["data"][name]).name
    raw["output"]["dir"] = "results"
    return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)


# ---------- 3. run ----------

class _StatusHandler(logging.Handler):
    """Show the progress of this session (each session runs in its own thread)."""

    def __init__(self, status):
        super().__init__(logging.INFO)
        self.status, self.thread, self.warnings = status, threading.get_ident(), []

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self.thread:
            return
        message = clean(record.getMessage())
        if record.levelno >= logging.WARNING and message not in self.warnings:
            self.warnings.append(message)
        self.status.write(message)


def run_section(dataset: dict | None, config: Config | None) -> None:
    if st.button("Run", type="primary", disabled=config is None, key="run"):
        execute(config)
    if config is None:
        st.info("Fix the configuration in tab 2." if dataset else "Upload the training set in tab 1.")
    outcome = st.session_state.get("outcome")
    if not outcome:
        return
    if config is None or outcome["config"] != config.to_dict():
        st.warning("The data or the configuration changed since this run. Run again to update.")
    show_results(outcome)


def execute(config: Config) -> None:
    st.session_state.pop("outcome", None)
    logger = logging.getLogger("ogs")
    logger.setLevel(logging.INFO)
    with st.status("Running...", expanded=True) as status:
        handler = _StatusHandler(status)
        logger.addHandler(handler)
        try:
            result = run(config)
            archive = build_archive(result, config)
        except (OGSError, ValueError) as exc:   # ValueError: parameters rejected by scikit-learn/XGBoost
            status.update(label="The run failed", state="error")
            st.error(clean(exc))
            return
        finally:
            logger.removeHandler(handler)
        status.update(label="Run finished", state="complete", expanded=False)
    st.session_state.outcome = {"result": result, "config": config.to_dict(), "archive": archive,
                                "warnings": handler.warnings}


def build_archive(result, config: Config) -> bytes:
    with tempfile.TemporaryDirectory(dir=workdir()) as folder:
        target = Config.from_dict(config.to_dict())
        target.output.dir = folder
        save_result(result, target)
        (Path(folder) / "config.yaml").write_text(portable_yaml(config), encoding="utf-8")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(Path(folder).iterdir()):
                archive.write(path, path.name)
        return buffer.getvalue()


def metric_name(metric: str) -> str:
    base = metric.removesuffix("_macro")
    return METRIC_NAMES[base] + (" (macro)" if base != metric else "")


def show_results(outcome: dict) -> None:
    result = outcome["result"]
    for message in outcome["warnings"]:
        st.warning(message)
    st.download_button("Download all results (.zip)", outcome["archive"], "ogs_results.zip",
                       "application/zip", key="download_results")

    if result.overall is not None:
        origin = {"test": "on the test set", "cv": "in cross-validation", "holdout": "on the holdout"}[result.mode]
        st.subheader(f"Performance {origin}")
        columns = st.columns(4)
        overall = result.overall.rename(index=metric_name).rename_axis("Metric")
        for i, (metric, value) in enumerate(overall["value"].items()):
            columns[i % 4].metric(metric, f"{value:.3f}")
        left, right = st.columns([3, 2])
        left.markdown("**Per class**")
        left.dataframe(result.per_class.rename(columns=METRIC_NAMES).rename_axis("Class").style.format("{:.3f}"))
        if "fold_mean" in overall:
            left.markdown("**Variation across folds**")
            left.dataframe(overall[["fold_mean", "fold_std"]].rename(
                columns={"fold_mean": "Mean", "fold_std": "Standard deviation"}).style.format("{:.3f}"))
        right.markdown("**Confusion matrix**")
        right.altair_chart(confusion_chart(result.confusion), theme=None, key="confusion")

    st.subheader("Selected genes")
    if result.mode == "cv":
        st.caption("Final model, trained on all samples.")
    table = result.model.gene_table()
    for i, layer in enumerate(result.model.layers_, 1):
        with st.expander(f"Layer {i}: {layer.name} ({len(layer.genes)} of {len(layer.candidates)} candidates)",
                         expanded=True):
            st.markdown(", ".join(f"`{gene}`" for gene in layer.genes))
            approach = ", ".join(f"{name}: {APPROACH_NAMES[how].lower()}" for name, how in layer.approach.items())
            params = ", ".join(f"{key} = {value}" for key, value in layer.params.items())
            st.caption(f"Approach: {approach}. Hyperparameters: {params or 'default'}.")
            if st.checkbox("Show candidates and fraction of outlier samples per class", key=f"details_{i}"):
                st.dataframe(table[table["layer"] == i].drop(columns=["layer", "layer_name"]), hide_index=True)
    if result.stability is not None:
        with st.expander("Gene stability across folds"):
            st.dataframe(result.stability.rename(columns={"layer_name": "Layer", "gene": "Gene",
                                                          "fold_fraction": "Fraction of folds"}), hide_index=True)
    if result.predictions is not None:
        with st.expander("Prediction for each sample"):
            errors = st.checkbox("Only the wrong ones", key="only_errors")
            rows = result.predictions
            st.dataframe(rows[rows["real"] != rows["predicted"]] if errors else rows)


def confusion_chart(matrix: pd.DataFrame) -> alt.LayerChart:
    """Color is the fraction of the actual class, so classes of different sizes are comparable."""
    dark = st.session_state.theme == "Dark"
    surface, ink, muted = ("#191919", "#efefef", "#9c9c9c") if dark else ("#ffffff", "#191919", "#666666")
    classes = list(matrix.columns)
    data = matrix.rename_axis("actual").reset_index().melt("actual", var_name="predicted", value_name="samples")
    data["fraction"] = data["samples"] / data.groupby("actual")["samples"].transform("sum").clip(lower=1)
    axis = {"labelColor": muted, "titleColor": muted, "ticks": False, "domain": False, "labelLimit": 160}
    base = alt.Chart(data).encode(
        x=alt.X("predicted:N", sort=classes, title="Predicted class", axis=alt.Axis(labelAngle=0, **axis)),
        y=alt.Y("actual:N", sort=classes, title="Actual class", axis=alt.Axis(**axis)),
        tooltip=[alt.Tooltip("actual:N", title="Actual"), alt.Tooltip("predicted:N", title="Predicted"),
                 alt.Tooltip("samples:Q", title="Samples"),
                 alt.Tooltip("fraction:Q", title="Fraction of the actual class", format=".0%")])
    cells = base.mark_rect(cornerRadius=4, stroke=surface, strokeWidth=2).encode(
        color=alt.Color("fraction:Q", legend=None,
                        scale=alt.Scale(domain=[0, 0.5, 1], range=BLUES_DARK if dark else BLUES_LIGHT)))
    # The text changes ink where the cell moves to the other end of the scale.
    contrast = (alt.when("datum.fraction > 0.75").then(alt.value("#191919")).otherwise(alt.value(ink)) if dark
                else alt.when("datum.fraction > 0.45").then(alt.value("#ffffff")).otherwise(alt.value(ink)))
    text = base.mark_text(fontSize=15).encode(text="samples:Q", color=contrast)
    return (cells + text).properties(height=max(260, 48 * len(classes)), width="container",
                                     background="transparent").configure_view(stroke=None)


# ---------- 4. new samples ----------

def predict_section() -> None:
    outcome = st.session_state.get("outcome")
    if not outcome:
        st.info("Run the method in tab 3 to train a model. Then upload samples without a class here.")
        return
    model = outcome["result"].model
    st.caption("Uses the model from the last run. The file must have the same format as the training matrix; "
               "the class column is optional.")
    upload = st.file_uploader("New samples", type=FILE_TYPES, key="upload_new")
    if upload is None:
        return
    try:
        X, _ = load_dataset(store(upload, "new"), None, model.config.data, require_labels=False)
        table = pd.DataFrame({"predicted": model.predict(X)}, index=X.index)
        table = table.join(model.predict_scores(X).add_prefix("score_"))
    except (OGSError, ValueError) as exc:
        st.error(clean(exc))
        return
    st.dataframe(table)
    st.download_button("Download predictions (CSV)", table.to_csv(), "predictions.csv", "text/csv", key="download_new")


if __name__ == "__main__":
    main()
