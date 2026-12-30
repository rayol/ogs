import io
import zipfile

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import ogs.app as app_module
from ogs import Config, OGSError
from ogs.example import make_example


def start():
    app = AppTest.from_file(app_module.__file__, default_timeout=60).run()
    assert not app.exception
    return app


def fast(app):
    app.radio(key="search").set_value("fixed")
    app.radio(key="count_mode").set_value("Fixed").run()
    app.number_input(key="n_genes").set_value(4)
    app.checkbox(key="fallback").set_value(True)
    app.number_input(key="n_jobs").set_value(2)
    return app


def execute(app):
    app.run()
    app.button(key="run").click().run()
    assert not app.exception
    assert not app.error, [e.value for e in app.error]
    return app.session_state["outcome"]


def upload(app, key, frame, name="data.csv", **options):
    app.file_uploader(key=key).upload(name, frame.to_csv(**options).encode(), "text/csv")


def test_starts_empty_with_run_disabled():
    app = start()
    assert app.button(key="run").disabled


def test_example_with_test_set_and_archive():
    app = start()
    app.radio(key="source").set_value("Example data (synthetic)").run()
    outcome = execute(fast(app))
    assert outcome["result"].mode == "test"
    names = zipfile.ZipFile(io.BytesIO(outcome["archive"])).namelist()
    assert {"config.yaml", "genes.csv", "model.joblib", "metrics_overall.csv"} <= set(names)
    # Tab 4: samples without a class get the same predictions as in the evaluation.
    X, _ = make_example((12, 10, 15, 12), seed=1, sample_prefix="TE")
    upload(app, "upload_new", X)
    app.run()
    assert not app.exception and not app.error
    shown = next(d.value for d in reversed(app.dataframe) if "predicted" in d.value and "real" not in d.value)
    assert list(shown["predicted"]) == list(outcome["result"].predictions["predicted"])
    # Changing the configuration after a run marks the result as outdated.
    app.radio(key="classifier").set_value("knn").run()
    assert any("changed since" in w.value for w in app.warning)


def test_train_only_upload():
    app = start()
    X, y = make_example((10, 10, 10, 10), n_genes=120)
    upload(app, "upload_train", X.assign(hospital="H1", grupo=y))
    app.run()
    assert not app.exception
    # Two text columns: the user picks the class and the other one becomes ignored.
    label = next(s for s in app.selectbox if s.label == "Class column")
    label.set_value("grupo").run()
    fast(app).number_input(key="eval_folds").set_value(3)
    outcome = execute(app)
    assert outcome["result"].mode == "cv"
    assert outcome["config"]["data"]["ignore_columns"] == ["hospital"]
    assert outcome["result"].overall.at["accuracy", "value"] > 0.7


def test_train_and_test_upload_with_genes_in_rows():
    app = start()
    app.radio(key="source").set_value("Training and test")
    app.radio(key="orientation").set_value("genes_in_rows").run()
    for role, seed in (("train", 0), ("test", 1)):
        X, y = make_example((10, 10, 10, 10), n_genes=120, seed=seed)
        upload(app, f"upload_{role}", X.T.rename_axis("gene"), f"{role}.csv")
        upload(app, f"upload_{role}_labels", y.to_frame(), f"{role}_classes.csv")
    app.run()
    outcome = execute(fast(app))
    assert outcome["result"].mode == "test" and len(outcome["result"].predictions) == 40


def test_bad_upload_shows_error_without_temporary_path():
    app = start()
    X, y = make_example((3, 3, 3, 3), n_genes=40)
    X.index = ["S1"] * len(X)
    upload(app, "upload_train", X.rename_axis("sample").assign(subtype=y), "bad.csv")
    app.run()
    assert not app.exception
    assert "Duplicate sample IDs in bad.csv" in app.error[0].value
    assert app.button(key="run").disabled


@pytest.mark.parametrize("name", ["svm", "knn", "xgboost"])
def test_form_defaults_match_config_defaults(name):
    app = start()
    app.radio(key="source").set_value("Example data (synthetic)").run()
    app.radio(key="classifier").set_value(name).run()
    text = app.get("download_button")
    assert text and not app.error
    defaults = Config().classifier.grid[name]
    shown = {t.key: t.value for t in app.text_input if t.key.startswith(f"grid_{name}_")}
    merged = {k: v for part in (defaults if isinstance(defaults, list) else [defaults]) for k, v in part.items()}
    merged.pop("kernel", None)
    for param, value in shown.items():
        param = param.removeprefix(f"grid_{name}_")
        if param != "C":   # the form uses the same C list for every kernel
            assert app_module.parse_values(value, param) == merged[param]


def test_manual_hierarchy_order_swaps_classes():
    app = start()
    app.radio(key="source").set_value("Example data (synthetic)").run()
    app.radio(key="order_mode").set_value("Manual").run()
    memory = "order_ClassA|ClassB|ClassC|ClassD"
    app.selectbox(key=f"{memory}_0").set_value("ClassD").run()
    app.selectbox(key=f"{memory}_1").set_value("ClassC").run()
    assert not app.error and not app.exception
    expected = ["ClassD", "ClassC", "ClassB", "ClassA"]
    assert [app.selectbox(key=f"{memory}_{i}").value for i in range(4)] == expected
    # The choice survives a trip to automatic mode.
    app.radio(key="order_mode").set_value("Automatic").run()
    app.radio(key="order_mode").set_value("Manual").run()
    assert [app.selectbox(key=f"{memory}_{i}").value for i in range(4)] == expected
    assert execute(fast(app))["result"].model.order_ == expected


def test_theme_switch_and_credits():
    from streamlit import config as st_config
    app = start()
    text = " ".join(m.value for m in app.markdown)
    assert "Rayol Neto" in text and "mailto:rayol.neto@gmail.com" in text and app_module.ARTICLE_URL in text
    try:
        for theme in ("Dark", "Light"):
            app.radio(key="theme").set_value(theme).run()
            assert not app.exception
            assert st_config.get_option("theme.base") == theme.lower()
    finally:
        st_config.set_option("theme.base", None)


def test_parse_values():
    assert app_module.parse_values("0.1, 1, scale,", "x") == [0.1, 1, "scale"]
    with pytest.raises(OGSError):
        app_module.parse_values(" , ", "x")
