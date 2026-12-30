# OGS: Outlier-based Gene Selection

OGS selects a small set of relevant genes for each class (for example, each cancer subtype) and uses them to classify
samples. This project implements the **classification** part of the method for any gene expression dataset, with a web
interface and a command line.

- **Developed by:** Rayol Neto
- **Contact:** [rayol.neto@gmail.com](mailto:rayol.neto@gmail.com)
- **Article:** Mendonca-Neto et al.,
  [A Gene Selection Method Based on Outliers for Breast Cancer Subtype Classification](https://ieeexplore.ieee.org/abstract/document/9635691/),
  IEEE/ACM TCBB 19(5), 2022. doi:10.1109/TCBB.2021.3132339

## What it does

1. **Preprocessing:** removes samples and genes with too much missing data.
2. **Outlier detection:** finds, in each class, genes with unusually high or low expression (IQR and Isolation Forest).
3. **Outlier approach:** keeps genes that are opposite outliers, or normal, in the other classes.
4. **Gene set narrowing:** reduces the set with RFE or Forward Selection.
5. **Hierarchical classification:** separates one class per layer with SVM, KNN or XGBoost.
6. **Evaluation:** measures performance on a test set, a holdout or by cross-validation.

Every step is configurable: thresholds, outlier approach, number of genes, order of the hierarchy, classifier, grid
search or fixed hyperparameters, and metrics.

## How to run

Requires Python 3.10 or later.

### 1. Install

From the project folder:

```bash
python3 -m venv .venv          # Debian/Ubuntu: may require the python3-venv package
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[ui,dev]"
```

### 2. Open the interface

```bash
ogs ui
```

The page opens at http://localhost:8501. If the port is in use, run `ogs ui --port 8502`. Press `Ctrl+C` in the terminal
to stop.

The interface has four tabs:

1. **Data:** upload a training set only, or training and test sets. A synthetic example is also available.
2. **Configuration:** every step of the method as a form, including the order of the hierarchical classifier.
3. **Run and results:** metrics, confusion matrix, selected genes and a `.zip` with everything.
4. **Classify new samples:** applies the trained model to samples without a class.

The light or dark theme is chosen at the top of the page.

Without a test set, the evaluation uses cross-validation or a holdout from the training set. Uploaded files stay in a
temporary folder on this computer. Download the results before closing the page, because they are not kept.

### Or use the command line

```bash
ogs example -o example               # synthetic data and a ready-to-use configuration
ogs run -c example/config.yaml
```

With your own data:

```bash
ogs init -o config.yaml              # commented configuration; edit the "data" section
ogs validate -c config.yaml          # checks data and configuration without training
ogs run -c config.yaml
ogs predict -m results/model.joblib -i new_samples.csv -o predictions.csv
```

`--set` overrides any option without editing the file:

```bash
ogs run -c config.yaml --set classifier.name=knn --set "hierarchy.order=[Basal, Her2, LumA, LumB]"
```

## How the data should look

### Format A: samples in rows (default)

The first column is the sample ID, one column holds the class and all the others are genes.

| sample | TP53 | ESR1  | ERBB2 | subtype |
|--------|------|-------|-------|---------|
| S001   | 0.52 | -2.10 | 0.33  | Basal   |
| S002   | 0.11 | 1.87  |       | LumA    |

```yaml
data: {train: train.csv, label_column: subtype}
```

### Format B: genes in rows (common in GEO, TCGA and CPTAC)

The first column is the gene and every other column is a sample. The classes come in a second file, with the sample ID
in the first column.

| gene | S001 | S002 |       | sample | subtype |
|------|------|------|-------|--------|---------|
| TP53 | 0.52 | 0.11 |       | S001   | Basal   |
| ESR1 | -2.1 | 1.87 |       | S002   | LumA    |

```yaml
data: {train: expression.tsv, train_labels: classes.csv, orientation: genes_in_rows, label_column: subtype}
```

### Rules

- **File:** `.csv` (comma), `.tsv` or `.txt` (tab), optionally `.gz`. Use `data.separator` for another separator. The
  decimal separator is a dot.
- **Values:** numeric. Missing data must be empty or `NA`; do not use 0 for missing values.
- **Metadata** (age, stage, gene description) must be listed in `data.ignore_columns`. A forgotten numeric column would
  be treated as a gene.
- **Sample IDs** must be unique. For duplicate genes, choose `duplicate_genes: mean` or `first`.
- **Classes:** two or more. The technical minimum is 2 training samples per class (and at least `folds` in `cv` mode),
  but with fewer than 10 the outlier fractions are unreliable.
- **Independent test set:** same format, same type of gene identifier and same scale as the training set. Only the genes
  common to both files are used.

### Scale of the values

The data must be normalized between samples (TPM, FPKM, CPM, log-ratio...), not raw counts. With the default
`iqr.reference: sample`, the genes of a sample are compared **with each other**, so they must be on comparable scales:

| Your data | Suggested configuration |
|---|---|
| Log-ratio or per-gene z-score, centered at 0 (as in CPTAC) | `log2: false`, `normalize: none` |
| TPM, FPKM or CPM | `log2: true`, `normalize: zscore` |
| Already log2, not centered (e.g. RMA microarray) | `log2: false`, `normalize: zscore` |

Otherwise, genes that are always highly expressed show up as outliers in every class. The program warns when it detects
this situation.

## Steps and options

The file created by `ogs init` ([ogs/templates/config.yaml](ogs/templates/config.yaml)) lists every option, with the
values from the article marked `[article]`.

| Step | What it does | Main options |
|---|---|---|
| 1. Preprocessing | Filters samples and genes with many NAs, transforms and imputes | `max_missing_sample`, `max_missing_gene`, `log2`, `normalize`, `impute` |
| 2. Outlier detection | Applies the IQR, requires a minimum fraction of samples and validates with Isolation Forest | `iqr.multiplier`, `iqr.reference`, `min_outlier_fraction`, `min_normal_fraction`, `isolation_forest.*` |
| 3. Approach | `opposite`: outlier in the class and opposite outlier in another. `normal`: outlier in the class and normal in the others. `both`: union | `default`, `per_class`, `opposite_match`, `normal_match`, `compare_with` |
| 4. Gene set narrowing | `rfe`, `forward` or `none`, with a fixed or automatic number of genes | `method`, `n_genes`, `estimator`, `min_genes`, `max_genes` |
| 5. Classification | Hierarchy with `svm`, `knn` or `xgboost` | `hierarchy.order`, `classifier.name`, `search`, `params`, `grid` |
| 6. Evaluation | Independent test set, holdout or cross-validation | `mode`, `metrics`, `auprc_from` |

**Hyperparameters.** `search: grid` tries the combinations in `classifier.grid`; `search: fixed` uses
`classifier.params`. Any parameter of `SVC`, `KNeighborsClassifier` and `XGBClassifier` is accepted:

```yaml
classifier:
  name: knn
  search: fixed
  params:
    knn: {n_neighbors: 7, weights: distance}
```

**RFE or Forward.** RFE needs an estimator that assigns weights to genes (`svm_linear` or `xgboost`), even if the final
classifier is KNN. Forward Selection accepts any of them: with `estimator: classifier`, it uses the chosen classifier
itself (with the values in `params`). It becomes slow with many candidates; limit them with `forward_max_candidates`.

**Evaluation.** In `cv` mode, the whole method is repeated in each fold, and gene selection never sees the held-out
samples. The `cv_score` of each layer in `layers.json` is different: it is computed after gene selection and tends to be
optimistic. Do not use it as a performance estimate.

**Metrics.** `precision`, `recall`, `f1`, `accuracy`, `mcc`, `auprc`, `specificity`, `npv`. They are computed per class
(one vs. rest) and overall: multiclass accuracy and MCC, macro average for the others.

### Configuration similar to the article

```yaml
data: {train: cptac_2c.csv, test: cptac_2d.csv}
outlier_approach:
  default: opposite
  per_class: {LumA: normal, LumB: normal}
gene_selection:
  n_genes: {Basal: 10, Her2: 8, LumA: 40}   # 40 genes in the LumA vs LumB layer
hierarchy:
  order: [Basal, Her2, LumA, LumB]
classifier:
  name: svm
  search: fixed                             # linear SVM, C = 0.1
```

## Results

Saved in `output.dir`; a new run in the same folder replaces the files.

| File | Contents |
|---|---|
| `genes.csv` | Candidates of each layer, whether they were selected and the fraction of outlier samples per class |
| `layers.json` | Genes, approach and hyperparameters of each layer |
| `metrics_per_class.csv`, `metrics_overall.csv` | Metrics |
| `confusion_matrix.csv`, `predictions.csv` | Confusion matrix and prediction for each sample |
| `gene_stability.csv` | `cv` mode only: fraction of folds in which each gene was selected |
| `model.joblib` | Model for `ogs predict`. Only open files from trusted sources |
| `config.yaml` | Full configuration used |

In `cv` mode, the saved model and genes come from a final training on all samples. In `test` and `holdout`, they are
those of the evaluated model.

## Use in Python

```python
from ogs import Config, OGSClassifier

config = Config.from_dict({"classifier": {"name": "xgboost"}, "outlier_approach": {"default": "both"}})
model = OGSClassifier(config).fit(X, y)     # X: samples x genes DataFrame; y: classes
model.predict(X_new)
model.layers_[0].genes
```

## Interpretations of the article

The text leaves some points open. These were the choices made; all of them can be changed in the configuration, except
those about the Isolation Forest and the last layer.

- **IQR per sample.** The limits are computed over the genes of each sample. If they were computed per gene within the
  class, at most 25% of the values could lie beyond each quartile, and the 30% criterion would be unreachable in one
  direction. The alternative `reference: gene` compares the class with the others, gene by gene.
- **Isolation Forest.** One forest per class, in which each gene is an observation described by the samples of the class.
  Genes flagged by both the IQR and the forest are kept.
- **Normal gene.** It is not an outlier in the class and lies within the limits in at least 50% of the samples.
- **Opposite outlier.** The article says "any" and later "all the other subtypes". The default is `any`, which follows
  the example given in the text.
- **Last layer.** Since it separates two classes, it uses the union of the candidate genes of both.
- **Hierarchy order.** Fixed in the article. The `auto` mode, created here, starts with the class that has the most
  candidate genes.
- **Number of genes.** The article does not say how it was chosen. The `auto` mode uses cross-validation on the training
  set and, on ties, the smallest set.
- **AUPRC.** The values in the article match a computation from predicted labels (`labels`). For the curve based on
  scores, use `auprc_from: scores`.

## Tests

```bash
pytest
```

One of the tests checks the metrics against the PH-OGS confusion matrix (Fig. 8g) and Tables 5 to 7 of the article.
