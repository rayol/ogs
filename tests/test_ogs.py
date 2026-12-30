import numpy as np
import pandas as pd
import pytest
import yaml

from ogs import Config, OGSClassifier, OGSError, load_config
from ogs.cli import TEMPLATE, main
from ogs.config import DataConfig, OutlierApproachConfig, OutlierDetectionConfig
from ogs.data import load_dataset
from ogs.example import make_example
from ogs.metrics import overall_metrics, per_class_metrics
from ogs.outliers import candidate_genes, detect_outliers
from ogs.runner import run

NORMAL = {"ClassC": "normal", "ClassD": "normal"}


def config(**sections):
    base = {"outlier_approach": {"per_class": dict(NORMAL)},
            "classifier": {"search": "fixed"}, "gene_selection": {"n_genes": 5}, "n_jobs": 1}
    for name, value in sections.items():
        if isinstance(value, dict):
            base[name] = {**base.get(name, {}), **value}
        else:
            base[name] = value
    return Config.from_dict(base)


@pytest.fixture(scope="module")
def data():
    return (*make_example(n_genes=300, seed=0), *make_example((12, 10, 15, 12), n_genes=300, seed=1))


# ---------- metrics ----------

def test_metrics_match_paper_ph_ogs():
    """Matrix of Fig. 8g against the PH-OGS values in Tables 5, 6 and 7."""
    classes = ["Basal", "Her2", "LumA", "LumB"]
    matrix = [[18, 0, 0, 0], [0, 9, 0, 3], [0, 0, 22, 1], [0, 0, 2, 22]]
    real = [r for r, row in zip(classes, matrix) for n in row for _ in range(n)]
    pred = [c for row in matrix for c, n in zip(classes, row) for _ in range(n)]
    metrics = ["precision", "recall", "f1", "accuracy", "mcc", "auprc", "specificity", "npv"]
    table = per_class_metrics(real, pred, classes, metrics)
    expected = {
        "precision": [1.0, 1.0, 0.92, 0.85], "recall": [1.0, 0.75, 0.96, 0.92],
        "f1": [1.0, 0.86, 0.94, 0.88], "auprc": [1.0, 0.79, 0.89, 0.80],
        "mcc": [1.0, 0.85, 0.91, 0.82], "npv": [1.0, 0.96, 0.98, 0.96],
        "specificity": [1.0, 1.0, 0.96, 0.92],
    }
    for metric, values in expected.items():
        assert table[metric].to_numpy() == pytest.approx(values, abs=0.0051), metric
    overall = overall_metrics(real, pred, table)
    for metric, value in {"f1_macro": 0.92, "accuracy": 0.92, "mcc": 0.89, "auprc_macro": 0.87,
                          "npv_macro": 0.98, "specificity_macro": 0.97}.items():
        # 0.01: the article averages already rounded values (NPV: 0.975 -> 0.98).
        assert overall[metric] == pytest.approx(value, abs=0.01), metric


def test_metrics_subset_and_absent_class():
    table = per_class_metrics(["a", "b"], ["a", "a"], ["a", "b", "c"], ["f1", "recall"])
    assert list(table.columns) == ["f1", "recall"]
    assert table.loc["c"].isna().all()
    assert overall_metrics(["a", "b"], ["a", "a"], table)["recall_macro"] == 0.5


# ---------- outliers ----------

def outlier_toy():
    rng = np.random.default_rng(0)
    values = rng.uniform(-1, 1, (20, 200))
    values[:4, 0] = 10     # 40% of class a
    values[:2, 1] = 10     # 20% of class a: below the threshold
    values[10:, 0] = -10   # gene 0 is opposite in class b
    values[:10, 2] = -10   # outlier in a only
    X = pd.DataFrame(values, columns=[f"g{i}" for i in range(200)])
    return X, pd.Series(["a"] * 10 + ["b"] * 10)


def detect(X, y, **options):
    cfg = OutlierDetectionConfig(**options)
    cfg.isolation_forest.enabled = False
    return detect_outliers(X, y, cfg, 0.6, 0, 1)


def test_outlier_fraction_threshold():
    X, y = outlier_toy()
    profile = detect(X, y)
    assert profile.over_fraction.at["g0", "a"] == pytest.approx(0.4)
    assert list(profile.over.index[profile.over["a"]]) == ["g0"]
    assert list(profile.under.index[profile.under["a"]]) == ["g2"]
    assert detect(X, y, min_outlier_fraction=0.2).over.at["g1", "a"]


def test_opposite_and_normal_approaches():
    X, y = outlier_toy()
    profile, cfg = detect(X, y), OutlierApproachConfig()
    assert list(candidate_genes(profile, "a", ["b"], "opposite", cfg)) == ["g0"]
    assert list(candidate_genes(profile, "a", ["b"], "normal", cfg)) == ["g2"]
    assert list(candidate_genes(profile, "a", ["b"], "both", cfg)) == ["g0", "g2"]


def test_missing_values_are_not_outliers_nor_counted():
    X, y = outlier_toy()
    X.loc[4:8, "g0"] = np.nan   # 5 samples left, 4 of them outliers
    assert detect(X, y).over_fraction.at["g0", "a"] == pytest.approx(0.8)
    X.loc[4:9, "g0"] = np.nan
    X.loc[0:0, "g0"] = np.nan   # 70% NA in the class: not eligible
    assert not detect(X, y).over.at["g0", "a"]


def test_isolation_forest_only_removes_genes():
    X, y = outlier_toy()
    with_forest = detect_outliers(X, y, OutlierDetectionConfig(), 0.6, 0, 1)
    without = detect(X, y)
    assert not (with_forest.outlier & ~without.outlier).any().any()
    assert with_forest.under.at["g2", "a"]


# ---------- full method ----------

@pytest.mark.parametrize("classifier", ["svm", "knn", "xgboost"])
@pytest.mark.parametrize("method", ["rfe", "forward"])
def test_all_classifiers_and_selectors(data, classifier, method):
    X, y, X_test, y_test = data
    model = OGSClassifier(config(classifier={"name": classifier}, gene_selection={"method": method})).fit(X, y)
    assert (model.predict(X_test) == y_test).mean() > 0.85
    for layer in model.layers_:
        assert len(layer.genes) == 5
        assert set(layer.genes) <= set(layer.candidates)
    scores = model.predict_scores(X_test)
    assert scores.sum(axis=1).to_numpy() == pytest.approx(1)


@pytest.mark.parametrize("classifier", ["svm", "knn", "xgboost"])
def test_grid_search(data, classifier):
    X, y, *_ = data
    grid = {"svm": {"C": [0.1, 1]}, "knn": {"n_neighbors": [3, 500]}, "xgboost": {"max_depth": [2, 3]}}
    cfg = config(classifier={"name": classifier, "search": "grid", "grid": grid})
    for layer in OGSClassifier(cfg).fit(X, y).layers_:
        key = next(iter(grid[classifier]))
        assert layer.params[key] in grid[classifier][key] and layer.params[key] != 500
        assert 0 < layer.cv_score <= 1


@pytest.mark.parametrize("method", ["rfe", "forward"])
def test_automatic_gene_count_respects_limits(data, method):
    X, y, *_ = data
    cfg = config(gene_selection={"method": method, "n_genes": "auto", "min_genes": 2, "max_genes": 4})
    assert all(2 <= len(layer.genes) <= 4 for layer in OGSClassifier(cfg).fit(X, y).layers_)


def test_genes_per_class_order_and_gene_reference(data):
    X, y, X_test, y_test = data
    order = ["ClassB", "ClassA", "ClassD", "ClassC"]
    cfg = config(hierarchy={"order": order}, gene_selection={"n_genes": {"ClassB": 3, "ClassC": 6}},
                 outlier_detection={"iqr": {"reference": "gene", "multiplier": 0.75}, "isolation_forest": {"enabled": False}},
                 outlier_approach={"default": "both"})
    model = OGSClassifier(cfg).fit(X, y)
    assert [layer.target for layer in model.layers_] == order[:-1]
    assert len(model.layers_[0].genes) == 3 and len(model.layers_[2].genes) == 6
    assert (model.predict(X_test) == y_test).mean() > 0.85


def test_two_classes(data):
    X, y, *_ = data
    rows = y.isin(["ClassA", "ClassB"])
    model = OGSClassifier(config(outlier_approach={"per_class": {}})).fit(X[rows], y[rows])
    assert len(model.layers_) == 1
    assert (model.predict(X[rows]) == y[rows]).mean() > 0.95


def test_prediction_does_not_depend_on_other_test_samples(data):
    X, y, X_test, _ = data
    model = OGSClassifier(config()).fit(X, y)
    together = model.predict(X_test)
    assert list(together[:5]) == [model.predict(X_test.iloc[[i]])[0] for i in range(5)]


def test_no_candidates_error_and_fallback(data):
    X, y, *_ = data
    options = {"default": "opposite", "per_class": {}}
    order = {"order": ["ClassD", "ClassA", "ClassB", "ClassC"]}
    with pytest.raises(OGSError, match="No candidate genes"):
        OGSClassifier(config(outlier_approach=options, hierarchy=order)).fit(X, y)
    options["if_empty"] = "other_approach"
    model = OGSClassifier(config(outlier_approach=options, hierarchy=order)).fit(X, y)
    assert model.layers_[0].approach == {"ClassD": "normal"}


def test_rfe_rejects_estimator_without_weights(data):
    X, y, *_ = data
    cfg = config(classifier={"name": "knn"}, gene_selection={"estimator": "classifier"})
    with pytest.raises(OGSError, match="RFE"):
        OGSClassifier(cfg).fit(X, y)


# ---------- configuration ----------

def test_template_matches_defaults():
    from_template = Config.from_dict(yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))).to_dict()
    defaults = Config().to_dict()
    from_template["data"].pop("train"), defaults["data"].pop("train")
    assert from_template == defaults


@pytest.mark.parametrize("raw", [
    {"classifiers": {}}, {"classifier": {"name": "rf"}}, {"evaluation": {"metrics": ["auc"]}},
    {"outlier_detection": {"min_outlier_fraction": 30}}, {"gene_selection": {"n_genes": 0}},
    {"outlier_approach": {"per_class": {"A": "opposed"}}}, {"preprocessing": {"log2": "yes please"}},
])
def test_invalid_config(raw):
    with pytest.raises(OGSError):
        Config.from_dict(raw)


def test_overrides_and_relative_paths(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("data: {train: a.csv}\n")
    cfg = load_config(path, ["classifier.name=knn", "outlier_detection.iqr.multiplier=2",
                             "classifier.params.svm.C=1e-2"])
    assert cfg.data.train == str(tmp_path / "a.csv")
    assert (cfg.classifier.name, cfg.outlier_detection.iqr.multiplier) == ("knn", 2)
    assert cfg.classifier.params["svm"]["C"] == 0.01


# ---------- data ----------

def test_orientations_are_equivalent(tmp_path):
    X, y = make_example((3, 3, 3, 3), n_genes=40)
    X.assign(subtype=y).to_csv(tmp_path / "rows.csv")
    X.T.rename_axis("gene").to_csv(tmp_path / "cols.tsv", sep="\t")
    y.to_csv(tmp_path / "labels.csv")
    a, ya = load_dataset(str(tmp_path / "rows.csv"), None, DataConfig())
    b, yb = load_dataset(str(tmp_path / "cols.tsv"), str(tmp_path / "labels.csv"),
                         DataConfig(orientation="genes_in_rows"))
    pd.testing.assert_frame_equal(a, b)
    assert list(ya) == list(yb) == list(y)


@pytest.mark.parametrize("content, message", [
    ("id,G1,G2\ns1,1,2\n", "Class column"),
    ("id,G1,subtype\ns1,high,A\n", "non-numeric"),
    ("id,G1,subtype\ns1,1,A\ns1,2,B\n", "Duplicate sample"),
    ("id,G1,G1,subtype\ns1,1,2,A\n", "duplicate gene"),
    ("G1,G2,subtype\n0.5,1,A\n0.7,2,B\n", "looks like a gene"),
    ("subtype,G1\nA,1\nB,2\n", "first column"),
    ("id,G1,subtype\ns1,inf,A\n", "infinite"),
])
def test_bad_files_have_clear_errors(tmp_path, content, message):
    path = tmp_path / "x.csv"
    path.write_text(content)
    with pytest.raises(OGSError, match=message):
        load_dataset(str(path), None, DataConfig())


def test_duplicate_genes_mean_and_ignored_columns(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("id,age,G1,G1,G2,subtype\ns1,x,1,3,5,A\ns2,y,2,4,6,\n")
    X, y = load_dataset(str(path), None, DataConfig(duplicate_genes="mean", ignore_columns=["age"]))
    assert X.to_dict("list") == {"G1": [2.0], "G2": [5.0]}   # s2 has no class
    assert list(y) == ["A"]


# ---------- execution ----------

@pytest.mark.parametrize("mode", ["cv", "holdout", "none"])
def test_run_modes(tmp_path, data, mode):
    X, y, *_ = data
    X.assign(subtype=y).to_csv(tmp_path / "t.csv")
    result = run(config(data={"train": str(tmp_path / "t.csv")}, evaluation={"mode": mode, "folds": 3}))
    if mode == "none":
        assert result.per_class is None
        return
    assert len(result.predictions) == (len(X) if mode == "cv" else 32)
    assert result.overall.at["accuracy", "value"] > 0.8
    assert (result.stability is not None) == (mode == "cv")


def test_cli_end_to_end(tmp_path):
    folder = tmp_path / "ex"
    assert main(["example", "-o", str(folder)]) == 0
    assert main(["example", "-o", str(folder)]) == 1   # does not overwrite
    cfg = str(folder / "config.yaml")
    assert main(["validate", "-c", cfg]) == 0
    assert main(["run", "-c", cfg, "--set", "gene_selection.n_genes=5", "--set", "classifier.search=fixed",
                 "--set", "evaluation.metrics=[f1, mcc]"]) == 0
    out = folder / "results"
    assert list(pd.read_csv(out / "metrics_per_class.csv").columns) == ["class", "f1", "mcc"]
    assert not (out / "gene_stability.csv").exists()
    # The saved configuration reproduces the run.
    assert load_config(out / "config.yaml").gene_selection.n_genes == 5

    new_samples = folder / "new_samples.csv"
    pd.read_csv(folder / "test.csv").drop(columns="subtype").to_csv(new_samples, index=False)
    assert main(["predict", "-m", str(out / "model.joblib"), "-i", str(new_samples),
                 "-o", str(tmp_path / "p.csv")]) == 0
    expected = pd.read_csv(out / "predictions.csv")["predicted"]
    assert list(pd.read_csv(tmp_path / "p.csv")["predicted"]) == list(expected)
