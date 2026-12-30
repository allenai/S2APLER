# S2APLER:  Semantic Scholar (S2) Agglomeration of Papers with Low Error Rate
This repository provides access to the paper clustering dataset and production model. This work was done by Shaurya Rohatgi (dataset mostly) and Sergey Feldman (model mostly), with lots of help from many folks, including: Doug Downey, Regan Huff, Rodney Kinney and Caroline Wu.

The model will be live on semanticscholar.org.

## TODO
- Re-make the dataset once we have production blocks and (possibly) better PDF extractions.
- Does `predict_incremental` work as we expect? Any differences from S2AND that need code changes?
- Do we need `altered_cluster_papers`? Not yet, but we might later. It'll need to be tested properly.
- How do we test the constraints that eng will make?

## Installation
S2APLER needs Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/). A source checkout also
needs Rust ([`rustup`](https://www.rust-lang.org/tools/install)), because it builds the native
extension that computes pair features:

```bash
git clone https://github.com/allenai/S2APLER.git
cd S2APLER
uv sync --extra dev
```

See [installation](docs/install.md), [development](docs/development.md) and
[releasing](docs/release.md) for details.

## Data

To obtain the paper clustering dataset, run the following command after the package is installed (from inside the `S2APLER` directory):  
```[Expected download size is: 3.1 GiB]```

`aws s3 sync --no-sign-request s3://ai2-s2-research-public/paper_clustering data/`

Note that this software package comes with tools specifically designed to access and model the dataset.

## Evaluation Performance
The pairwise model has this performance on the test set: 

`{'AUROC': 0.999, 'Average Precision': 0.999, 'F1': 0.987, 'Precision': 0.986, 'Recall': 0.988}`.

The final clustering has this performance on the test set, with an epsilon of 0.7: 

`{'Precision': 0.9989, 'Recall': 0.9983, 'B3 F1': 0.9986}`,

which is about a 50\% error reduction compared to the previous S2 paper clustering algorithm: 

`{'Precision': 0.9995, 'Recall': 0.9948, 'B3 F1': 0.9971}`. 

Note that the we are effectively trading off some precision for substantially better recall. These numbers were obtained by running the code in `scripts/analyze_final_data.ipynb` with a default random seed to control the which blocks end up where.

Note further that this comparison is not a "complete" one because it assumed that both the old and new algorithms started with the same blocking function, but the new paper clustering algorithm also has improved blocking.

## Configuration
Modify the config file at `data/path_config.json`. This file should look like this
```
{
    "main_data_dir": "absolute path to wherever you downloaded the data to",
}
```
As the dummy file says, `main_data_dir` should be set to the location of wherever you downloaded the data to.
You can leave it blank and it will default to the data directory of the package itself.

## How to use S2APLER for loading data and training a model
Once you have downloaded the datasets, you can go ahead and load it up:

```python
from os.path import join
from s2apler.data import PDData
from s2apler.consts import CONFIG

dataset = PDData(
    join(CONFIG["main_data_dir"], "papers.json"),
    clusters=join(CONFIG["main_data_dir"], "clusters.json"),
    name="paper_clustering_dataset",
    n_jobs=8,
    balanced_pair_sample=False,
    train_pairs_size=5000000,
    val_pairs_size=5000000,
    test_pairs_size=5000000,
)
```

This will take ~20m - there is a lot of text pre-processing to do.

The first step in the S2APLER pipeline is to specify a featurizer and then train a binary classifier
that tries to guess whether two paper records are the same paper. 

We'll do hyperparameter selection with the validation set and then get the test area under ROC curve.

Here's how to do all that:

```python
from s2apler.model import PairwiseModeler
from s2apler.featurizer import FeaturizationInfo, featurize
from s2apler.eval import pairwise_eval

featurization_info = FeaturizationInfo()
train, val, test = featurize(dataset, featurization_info, n_jobs=8)
X_train, y_train = train
X_val, y_val = val
X_test, y_test = test

# here is the pairwise model!
pairwise_model = PairwiseModeler(n_iter=25, n_jobs=8)
# this does hyperparameter selection, which is why we need to pass in the validation set.
pairwise_model.fit(X_train, y_train, X_val, y_val)

# this will also dump a lot of useful plots (ROC, PR, SHAP) to the figs_path
pairwise_metrics = pairwise_eval(
    X_test,
    y_test,
    pairwise_model.classifier,
    figs_path="figs/",
    title="example",
    shap_feature_names=featurization_info.feature_names,
)
print(pairwise_metrics)
```

The second stage in the S2APLER pipeline is to tune hyperparameters for the clusterer on the validation data
and then evaluate the full clustering pipeline on the test blocks.

We use agglomerative clustering as implemented in `fastcluster` with average linkage.
There is only one hyperparameter to tune.

```python
from s2apler.model import Clusterer, FastCluster
from s2apler.eval import cluster_eval
from hyperopt import hp

clusterer = Clusterer(
    featurization_info,
    pairwise_model.classifier,
    cluster_model=FastCluster(linkage="average"),
    search_space={"eps": hp.uniform("eps", 0, 1)},
    n_iter=25,
    n_jobs=8,
)
clusterer.fit(dataset)

# metrics_per_paper has B3 precision, recall and F1 for each paper
metrics, metrics_per_paper = cluster_eval(dataset, clusterer)
print(metrics)
```

That's pretty much it! Please see the script that fits the production model and saves it to disk: `scripts/dump_pairwise_model.py`. This script also serves as a tutorial.

## How to use S2APLER for predicting with a saved model
Assuming you have a clusterer already fit, you can dump the model to disk like so
```python
import pickle

with open("saved_model.pkl", "wb") as _pkl_file:
    pickle.dump(clusterer, _pkl_file)
```

You can then reload it, load a new dataset, and run prediction
```python
import pickle

with open("saved_model.pkl", "rb") as _pkl_file:
    clusterer = pickle.load(_pkl_file)

# load some PDData here
pddata = PDData(papers, name="new_papers", mode="inference")
pred_clusters, pred_distance_matrices = clusterer.predict(pddata.get_blocks(), pddata)
```

Our S2 production models are in the `data` folder.

### Large blocks and incremental prediction
For large blocks, `Clusterer` scores at most 65,536 pairs per batch. Set a smaller positive
`batch_size` to reduce temporary memory further. When the native classifier can group rows
by their LightGBM split bins, it reuses up to one batch of distinct scores across batches
within the same prediction. Full `predict` still returns a condensed
`float16` distance vector for each block of titled papers. That vector takes `n * (n - 1)`
bytes for `n` titled papers, and exact linkage can require additional quadratic memory.

When `PDData` has `require` seeds, `predict_incremental` streams new-paper comparisons to
those seeds without building the full cross-product. Each new paper joins the cluster with
the lowest average distance if it is strictly below `eps`. The remaining papers are clustered
together with full `predict`, so its memory requirements still apply to that subset.

## Inference constraints
`PDData` always cleans DOIs and finds container PDFs. The other rules below run when
`Clusterer.use_default_constraints_as_supervision` is on, as it is by default and in the TIMO
predictor.

### DOIs and container PDFs
A DOI is trimmed and lowercased, with any trailing period removed. A resolver prefix such as
`https://doi.org/` or `dx.doi.org/` is removed and the rest is percent-decoded. A `doi:` or
`urn:doi:` label is also removed. The DOI is kept only if it has the form
`10.<digits>[.<digits>...]/<suffix>` and the suffix has no whitespace or control characters.
Funder IDs (`10.13039/...`), suffixes that repeat the prefix, template placeholders such as
`%p` or `{{...}}`, and fields that list several DOIs are dropped. A DOI shared by three or
more records in one block is also dropped when those records look like unrelated works. For a
suffix of one to four letters under a 4–9 digit registrant, such as `10.1234/abc`, that means
at least three distinct titles and three distinct first-author surnames. For other DOIs, it
means at least three different first authors whose titles share almost no words.

A `pdf_hash` is a container, and never forces a merge, in three cases. Its records carry two
or more different non-arXiv DOIs anywhere in the request. Or at least three of its records
that are not PDF extractions describe unrelated works. Or a DOI dropped above lists several
DOIs or differs from another DOI on the same PDF.

### Before clustering
Pair constraints apply in this order, and the first match wins:

1. Cluster seeds: a `disallow` pair stays apart, and papers in the same `require` cluster
   merge. With `dont_merge_cluster_seeds` (the default), papers in different `require`
   clusters stay apart.
2. A shared DOI, PMID or non-container `pdf_hash` forces a merge. So does a shared source URI
   with identical titles, unless the DOIs, PMIDs or first-author surnames conflict.
3. Two records stay apart when their `source` names match (ignoring case and a leading
   `Dynamic:`), their non-null `source_id`s differ, neither record sets
   `allow_merge_distinct_ids: true`, and at least one record is strict
   (`allow_merge_distinct_ids: false`, or unset on a source in `PUBLISHER_SOURCES` in
   `s2apler/text.py` or SciELO). The pairwise model's publisher features remain exact-case
   to match the trained model.
4. A detected correction notice and a record that is not one stay apart.

### After clustering
Two records conflict in the cases below. None of them applies when the records share a DOI,
PMID, arXiv ID or source URI. Nor does any apply when both have normalized abstracts of at
least 200 characters that start with the same 200 characters or have near-identical word sets.

- One record is a correction notice and the other is not.
- Same source with different IDs: the `source` names match, ignoring case and a leading
  `Dynamic:`, and the non-blank `source_id`s differ. At least one record must be strict. A
  record is strict when it sets `allow_merge_distinct_ids: false`. A record that leaves it
  unset is strict when its source is in `PUBLISHER_SOURCES` or is SciELO. If either record
  sets `true`, this case does not apply. It also does not apply to identical titles with the
  same first-author surname. The exception is a title of at most four words when both years
  are known and at least three years apart.
- Different DOI suffixes (the part after the first `/`) or different PMIDs. This needs
  further evidence: the first-author surnames differ, and either both titles have at most four
  words or the years are at least three years apart. It also counts when both titles have at
  most four words, the years are at least five years apart, and a first-author surname is
  missing. Known preprint DOIs, such as bioRxiv, arXiv, SSRN and OSF, are ignored. The
  `ange.` and `anie.` suffixes of Angewandte Chemie's two editions count as equal.
- Both titles are generic, such as "Front Matter", "Table of Contents" or "Editorial Board",
  and the records are not on the same non-container PDF. They must also disagree on the
  first-author surname, on the year by at least two, on a non-preprint DOI suffix or on the
  PMID. A different `pdf_hash` also counts unless the first-author surnames match.
- Both records are running headers with the same title on different PDFs, and their
  first-author surnames do not match. A running header is a PDF extraction whose title
  appears on extractions from at least two non-container PDFs in the block. At least two of
  those PDFs must also carry records with titles that share no words with it, and there must
  be at least two such titles. An extraction is not treated as a running header when its
  abstract has at least 200 normalized characters and starts with the same 200 characters as
  an extraction from another PDF in the block.

Conflicts are used in three places:

- A cluster with a conflict is re-clustered on its own, with conflicting pairs kept apart.
  This can split the cluster but never merges it with another. Papers in the same `require`
  seed are never in conflict. Papers that share a DOI, PMID, arXiv ID or `require` seed stay
  together. So do papers with a shared source URI and identical title whose DOIs, PMIDs and
  first-author surnames do not conflict.
- After clustering, clusters that share a DOI, PMID, arXiv ID or non-container `pdf_hash` are
  joined unless cluster seeds forbid it. A `pdf_hash` join is refused if any pair across the
  two clusters conflicts, other than papers in the same `require` seed. Joins by the other
  identifiers do not check for conflicts. After a refused `pdf_hash` join, a titled PDF
  extraction on that PDF with no DOI, PMID, arXiv ID or seed can still move alone. It joins
  the cluster of the PDF's non-extraction records, if exactly one cluster holds them and no
  conflict blocks the move.
- In incremental prediction, a new paper skips a seeded cluster if it conflicts with any
  member. It may still join when it shares a DOI, PMID or arXiv ID with a member. It may also
  join when it shares a source URI and identical title with a member whose DOI, PMID and
  first-author surname do not conflict.

## Licensing
The code in this repo is released under the Apache 2.0 license (license included in the repo. The dataset is released under ODC-BY (included in S3 bucket with the data). We would also like to acknowledge that some of the affiliations data comes directly from the Microsoft Academic Graph (https://aka.ms/msracad).

## AI2
S2APLER is an open-source project developed by [the Allen Institute for Artificial Intelligence (AI2)](http://www.allenai.org).
AI2 is a non-profit institute with the mission to contribute to humanity through high-impact AI research and engineering.

Thanks to Mike D'Arcy for the name.
