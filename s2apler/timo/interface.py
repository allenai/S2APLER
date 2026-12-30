"""
This file contains the classes required by Semantic Scholar's
TIMO tooling.

You must provide a wrapper around your model, as well
as a definition of the objects it expects, and those it returns.
"""

from os.path import join
from typing import Optional, List, Dict, Union
from pydantic import BaseModel, BaseSettings, Field, validator
from s2apler.data import PDData, _clean_source_uris
from s2apler.model import load_clusterer
from s2apler.native_scorer import _preload_s2and_on_main_thread

_preload_s2and_on_main_thread()


class Author(BaseModel):
    author_info_first: Optional[str] = Field(required=False)
    author_info_middle: Optional[str] = Field(required=False)
    author_info_last: Optional[str] = Field(required=False)
    author_info_suffix: Optional[str] = Field(required=False)


class Paper(BaseModel):
    title: Optional[str] = Field(required=False)
    abstract: Optional[str] = Field(required=False)
    authors: Optional[List[Author]] = Field(default_factory=list)
    venue: Optional[str] = Field(required=False)
    journal_name: Optional[str] = Field(required=False)
    year: Optional[int] = Field(required=False)
    sourced_paper_id: str = Field(required=True, description="paper id from the paper sources table")
    corpus_paper_id: Optional[str] = Field(required=False, description="paper id *after* clustering")
    doi: Optional[str] = Field(required=False)
    pmid: Optional[str] = Field(required=False)
    source_id: Optional[str] = Field(required=False)
    pdf_hash: Optional[str] = Field(required=False)
    source: Optional[str] = Field(required=False)
    block: Optional[str] = Field(required=False)
    source_uris: Optional[List[str]] = Field(default=None)
    allow_merge_distinct_ids: Optional[bool] = Field(
        default=None,
        description="Per-record rule for records from the same normalized source with different source_ids. "
        "true on either record lifts the distinct-ID restriction for that pair; false enforces "
        "it even for a source outside the publisher list; null uses the publisher list. "
        "See 'Inference constraints' in README.md.",
    )

    @validator("source_uris", pre=True)
    def _validate_source_uris(cls, value: object) -> object:
        # Clean before Pydantic coerces non-strings (e.g. 0 -> "0", False -> "False").
        if value is None or not isinstance(value, (list, tuple)):
            return value
        return _clean_source_uris(value)


class Instance(BaseModel):
    """
    Describes one Instance over which the model performs inference.

    The fields below are examples only; please replace them with
    appropriate fields for your model.

    To learn more about declaring pydantic model fields, please see:
    https://pydantic-docs.helpmanual.io/
    """

    papers: Dict[str, Paper]
    cluster_seeds: Optional[Union[str, Dict]] = Field(
        required=False,
        description="Pairs of source paper ids to merge or keep separate. "
        "Defining this means clustering in incremental mode.",
    )


class Prediction(BaseModel):
    """
    Describes the outcome of inference for one Instance

    The fields below are examples only; please replace them with
    appropriate fields for your model.

    To learn more about declaring pydantic model fields, please see:
    https://pydantic-docs.helpmanual.io/
    """

    prediction: Dict[str, List[str]]


class PredictorConfig(BaseSettings):
    """
    Configuration required by the model to do its work.
    Uninitialized fields will be set via Environment variables.

    The fields below are examples only; please replace them with ones
    appropriate for your model. These serve as a record of the ENV
    vars the consuming application needs to set.
    """

    n_jobs: int = Field(default=1, description="number of jobs to use for parallelization", required=False)
    use_default_constraints_as_supervision: bool = Field(
        default=True,
        description="Whether to use the default constraints when constructing the distance matrices. These are high precision and can save a lot of compute/time.",
        required=False,
    )
    dont_merge_cluster_seeds: bool = Field(
        default=True,
        description="Controls whether to use cluster seeds to enforce 'dont merge' as well as 'must merge' constraints",
        required=False,
    )
    eps: float = Field(
        default=None,
        description="epsilon for the clusterer. If None, will use what comes with the model",
        required=False,
    )


class Predictor:
    """
    Interface on to your underlying model.

    This class is instantiated at application startup as a singleton.
    You should initialize your model inside of it, and implement
    prediction methods.

    If you specified an artifacts.tar.gz for your model, it will
    have been extracted to `artifacts_dir`, provided as a constructor
    arg below.
    """

    _config: PredictorConfig
    _artifacts_dir: str

    def __init__(self, config: PredictorConfig, artifacts_dir: str):
        self._config = config
        self._artifacts_dir = artifacts_dir
        self._load_model()

    def _load_model(self) -> None:
        """
        Perform whatever start-up operations are required to get your
        model ready for inference. This operation is performed only once
        during the application life-cycle.
        """
        self.clusterer = load_clusterer(join(self._artifacts_dir, "prod_model.pickle"))
        if self._config.eps is not None:
            self.clusterer.set_params({"eps": self._config.eps})
        self.clusterer.use_default_constraints_as_supervision = self._config.use_default_constraints_as_supervision
        self.clusterer.dont_merge_cluster_seeds = self._config.dont_merge_cluster_seeds
        self.clusterer.n_jobs = self._config.n_jobs
        # The Clusterer scores with s2and's native booster, using n_jobs threads. Converting the
        # model takes a moment, so do it now rather than on the first request.
        self.clusterer._scorer(self.clusterer.classifier)

    def predict_one(self, instance: Instance) -> Prediction:
        """
        Should produce a single Prediction for the provided Instance.
        Leverage your underlying model to perform this inference.
        """
        raw = instance.dict()
        dataset = PDData(
            dict(raw["papers"]),
            cluster_seeds=raw["cluster_seeds"],
            name="test_dataset",
            mode="inference",
            n_jobs=self._config.n_jobs,
        )
        blocks = dataset.get_blocks()
        # Incremental mode extends the clusters that "require" seeds define; without any, it
        # returned no clusters at all. Seeds that only disallow pairs keep the normal path, which
        # applies them as constraints. Multi-block seeded requests are partitioned per block so
        # single-block predict_incremental never merges across block boundaries.
        if any(pid in dataset.papers for pid in dataset.cluster_seeds_require):
            if len(blocks) <= 1:
                out = self.clusterer.predict_incremental(list(dataset.papers), dataset)
            else:
                # Partition by block so intra-block seeds never merge across unrelated blocks;
                # if an explicit require seed connects two blocks, keep those linked blocks together.
                block_parent: Dict[str, str] = {bk: bk for bk in blocks}

                def _bfind(bk: str) -> str:
                    while block_parent[bk] != bk:
                        block_parent[bk] = block_parent[block_parent[bk]]
                        bk = block_parent[bk]
                    return bk

                seed_to_blocks: Dict[int, List[str]] = {}
                for pid, cid in dataset.cluster_seeds_require.items():
                    if pid in dataset.paper_to_block:
                        bk = dataset.paper_to_block[pid]
                        if bk in block_parent:
                            seed_to_blocks.setdefault(cid, []).append(bk)
                for bks in seed_to_blocks.values():
                    r0 = _bfind(bks[0])
                    for other_bk in bks[1:]:
                        r1 = _bfind(other_bk)
                        if r1 != r0:
                            block_parent[r1] = r0

                grouped_blocks: Dict[str, List[str]] = {}
                for bk in blocks:
                    grouped_blocks.setdefault(_bfind(bk), []).append(bk)

                out = {}
                new_clusters: List[List[str]] = []
                require_order = {pid: idx for idx, pid in enumerate(dataset.cluster_seeds_require)}
                disallow_partners = dataset._disallow_partners() if dataset.cluster_seeds_disallow else {}
                altered_order = (
                    {pid: idx for idx, pid in enumerate(dataset.altered_cluster_papers)}
                    if dataset.altered_cluster_papers
                    else None
                )
                unseeded_blocks: Dict[str, List[str]] = {}
                for bks in grouped_blocks.values():
                    group_pids = [pid for bk in bks for pid in blocks[bk]]
                    if not any(pid in dataset.cluster_seeds_require for pid in group_pids):
                        for bk in bks:
                            unseeded_blocks[bk] = blocks[bk]
                        continue
                    # Shallow-slice the already-built dataset so request-wide container PDFs,
                    # poison-DOI filtering, running headers, and file-backed seeds stay intact.
                    group_ds = dataset.subset_for_seeds(
                        group_pids,
                        require_order=require_order,
                        disallow_partners=disallow_partners,
                        altered_order=altered_order,
                    )
                    group_out = self.clusterer.predict_incremental(group_pids, group_ds)
                    # subset_for_seeds numbers seeds locally from zero in each group.
                    # Return the original request-wide IDs, as in single-block predictions.
                    request_ids = {
                        str(local_id): str(dataset.cluster_seeds_require[pid])
                        for pid, local_id in group_ds.cluster_seeds_require.items()
                    }
                    for cid, pids in group_out.items():
                        if cid in request_ids:
                            out[request_ids[cid]] = pids
                        else:
                            new_clusters.append(pids)
                if unseeded_blocks:
                    new_clusters.extend(self.clusterer.predict(unseeded_blocks, dataset)[0].values())
                # Reserve all seed IDs before assigning numbers to new clusters.
                for index, pids in enumerate(new_clusters, start=dataset.max_seed_cluster_id or 0):
                    out[str(index)] = pids
        else:
            out = self.clusterer.predict(blocks, dataset)[0]
        return Prediction(prediction=out)

    def predict_batch(self, instances: List[Instance]) -> List[Prediction]:
        """
        Method called by the client application. One or more Instances will
        be provided, and the caller expects a corresponding Prediction for
        each one.

        If your model gets performance benefits from batching during inference,
        implement that here, explicitly.

        Otherwise, you can leave this method as-is and just implement
        `predict_one()` above. The default implementation here passes
        each Instance into `predict_one()`, one at a time.

        The size of the batches passed into this method is configurable
        via environment variable by the calling application.
        """
        return [self.predict_one(instance) for instance in instances]
