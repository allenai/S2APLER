"""Tests for generalized DOI hygiene and post-clustering conflict safeguards."""

from __future__ import annotations

import os
import time
import warnings
from itertools import combinations

import numpy as np
import pytest
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import LabelEncoder

from s2apler.consts import LARGE_DISTANCE
from s2apler.data import PDData, _work_doi, normalize_doi
from s2apler.featurizer import FeaturizationInfo
from s2apler.model import Clusterer, _cluster_conflict_pairs, _join_clusters_by_ids, load_clusterer
from s2apler.text import is_publisher, source_key


def _paper(
    *,
    title: str | None = "Sample Title",
    authors: list[tuple[str, str]] | None = None,
    year: int | None = 2020,
    doi: str | None = None,
    pmid: str | None = None,
    arxiv_id: str | None = None,
    source: str | None = None,
    source_id: str | None = None,
    pdf_hash: str | None = None,
    abstract: str | None = None,
    source_uris: list[str] | None = None,
    allow_merge_distinct_ids: bool | None = None,
    block: str | None = "b",
) -> dict:
    return {
        "title": title,
        "abstract": abstract,
        "authors": [{"first": first, "last": last} for first, last in (authors or [])],
        "year": year,
        "doi": doi,
        "pmid": pmid,
        "arxiv_id": arxiv_id,
        "source": source,
        "source_id": source_id,
        "pdf_hash": pdf_hash,
        "source_uris": source_uris,
        "allow_merge_distinct_ids": allow_merge_distinct_ids,
        "block": block,
    }


def _cluster_with_dists(dataset: PDData, pairwise: dict[tuple[str, str], float], partial_supervision=None):
    blocks = dataset.get_blocks()
    titled = sorted(pid for pid, p in dataset.papers.items() if p.title)
    n = len(titled)
    dists = np.full(n * (n - 1) // 2, 0.9, dtype=np.float64)
    idx = {pid: i for i, pid in enumerate(titled)}
    for (a, b), d in pairwise.items():
        i, j = sorted((idx[a], idx[b]))
        offset = i * n - i * (i + 1) // 2 + (j - i - 1)
        dists[offset] = d
    clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)
    clusterer.cluster_model.eps = 0.5
    clusters, _ = clusterer.predict(
        blocks,
        dataset,
        dists={"b": dists} if n > 1 else {},
        partial_supervision=partial_supervision or {},
    )
    return {frozenset(g) for g in clusters.values()}


class TestDoiHygiene:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("10.1000/abc", "10.1000/abc"),
            ("https://doi.org/10.1086/201466", "10.1086/201466"),
            ("10.1234.5/sub-reg_1", "10.1234.5/sub-reg_1"),
            ("10.1/legacy-test", "10.1/legacy-test"),
            ("10.13039/100000001", None),  # Crossref Funder Registry
            ("10.26740/jpte.v4n3.p%p", None),  # template placeholder
            ("10.11591/ijeecs.v24.i1.pp%p", None),  # template placeholder
            ("10.1000/{{doi}}", None),  # template placeholder
            ("10.1000/xxxx", None),  # placeholder suffix
            ("10.1000/10.1000/abc", None),  # repeated prefix
            ("10.1000/a 10.1000/b", None),  # multi-DOI list
            ("10.1000/a;10.1000/b", None),  # semicolon-separated multi-DOI
            ("not-a-doi", None),
        ],
    )
    def test_work_doi_filtering(self, raw, expected):
        assert _work_doi(normalize_doi(raw)) == expected

    def test_rejected_multi_doi_keeps_pdf_as_container(self):
        papers = {
            "a": _paper(title="Article A", doi="10.1000/a 10.1000/b", pdf_hash="container_pdf"),
            "b": _paper(title="Article B", pdf_hash="container_pdf"),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert dataset.papers["a"].doi is None
        assert "container_pdf" in dataset.multi_doi_pdf_hashes

    def test_reused_short_journal_doi_dropped_only_across_three_works(self):
        papers = {
            "1": _paper(title="First history study", authors=[("A", "Zapata")], doi="10.15446/hys"),
            "2": _paper(title="Second painting essay", authors=[("B", "Gonzalez")], doi="10.15446/hys"),
            "3": _paper(title="Third architecture review", authors=[("C", "Restrepo")], doi="10.15446/hys"),
            # Short DOI reused on only 2 copies of the same work stays intact.
            "4": _paper(title="Same work copy one", authors=[("D", "Smith")], doi="10.15446/abc"),
            "5": _paper(title="Same work copy two", authors=[("D", "Smith")], doi="10.15446/abc"),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert all(dataset.papers[k].doi is None for k in ("1", "2", "3"))
        assert dataset.papers["4"].doi == "10.15446/abc"
        assert dataset.papers["5"].doi == "10.15446/abc"

    def test_normal_length_poison_doi_dropped_across_three_unrelated_works(self):
        papers = {
            "1": _paper(
                title="Popliteal artery trauma in young patients",
                authors=[("A", "Benali")],
                doi="10.1234/ojsdj.v1i1.6",
            ),
            "2": _paper(
                title="Coronary bypass grafting surgery outcomes",
                authors=[("B", "Khoury")],
                doi="10.1234/ojsdj.v1i1.6",
            ),
            "3": _paper(
                title="Nutritional status among preschool children",
                authors=[("C", "Mekki")],
                doi="10.1234/ojsdj.v1i1.6",
            ),
            # Legitimate single work with minor title variants keeps its DOI.
            "4": _paper(title="Quantum error correction codes", authors=[("D", "Shor")], doi="10.1000/qec.1"),
            "5": _paper(
                title="Quantum error correction codes revisited", authors=[("E", "Steane")], doi="10.1000/qec.1"
            ),
            "6": _paper(title="Quantum error correction codes review", authors=[("F", "Kitaev")], doi="10.1000/qec.1"),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert all(dataset.papers[k].doi is None for k in ("1", "2", "3"))
        assert all(dataset.papers[k].doi == "10.1000/qec.1" for k in ("4", "5", "6"))

    def test_nondoi_container_pdf_detected_across_unrelated_works(self):
        papers = {
            "1": _paper(title="Aquellos cines de verano", authors=[("A", "Lopez")], pdf_hash="mag_pdf"),
            "2": _paper(title="La estela de Pedro Armendariz", authors=[("B", "Garcia")], pdf_hash="mag_pdf"),
            "3": _paper(title="Lekeitiko Euskal Zine Bilera", authors=[("C", "Etxebarria")], pdf_hash="mag_pdf"),
            # Archive documents sharing one prefix tag on long unrelated titles still count as a container PDF.
            "k1": _paper(
                title="[고문서] 정묘년 금양면에 사는 정원의가 작성한 호적단자 문서 기록",
                authors=[("A", "Kim")],
                pdf_hash="archive_pdf",
            ),
            "k2": _paper(
                title="[고문서] 1868년에 김복기가 작성한 밭 매매계약서 토지 양도",
                authors=[("B", "Park")],
                pdf_hash="archive_pdf",
            ),
            "k3": _paper(
                title="[고문서] 1761년에 사장이 보낸 안부 편지 서신 교류",
                authors=[("C", "Lee")],
                pdf_hash="archive_pdf",
            ),
            # Single real paper with 3 copies keeps its pdf_hash.
            "s1": _paper(
                title="Deep Residual Learning for Image Recognition", authors=[("K", "He")], pdf_hash="ok_pdf"
            ),
            "s2": _paper(
                title="Deep Residual Learning for Image Recognition", authors=[("X", "Zhang")], pdf_hash="ok_pdf"
            ),
            "s3": _paper(
                title="Deep Residual Learning for Image Recognition", authors=[("S", "Ren")], pdf_hash="ok_pdf"
            ),
            # One metadata record plus two noisy PDF-extractor parses must not mark a single paper as a container.
            "e1": _paper(
                title="The Rock",
                authors=[("A", "Reardon")],
                source="ACM",
                doi="10.1145/259081.259473",
                pdf_hash="single_pdf",
            ),
            "e2": _paper(
                title="Robotic Faculty Winter Studies Program",
                authors=[("B", "Barnes")],
                source="Grobid",
                pdf_hash="single_pdf",
            ),
            "e3": _paper(
                title="Siggraph 97 Visual Proceedings",
                authors=[("C", "Mooney")],
                source="ScienceParseMerged",
                pdf_hash="single_pdf",
            ),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert "mag_pdf" in dataset.multi_doi_pdf_hashes
        assert "archive_pdf" in dataset.multi_doi_pdf_hashes
        assert "ok_pdf" not in dataset.multi_doi_pdf_hashes
        assert "single_pdf" not in dataset.multi_doi_pdf_hashes


class TestPublisherNormalization:
    def test_case_insensitive_and_dynamic_prefix(self):
        assert source_key("UChicago") == "uchicago"
        assert source_key("Dynamic:UChicago") == "uchicago"
        assert source_key("Dynamic:Sage") == "sage"
        assert is_publisher("UChicago")
        assert is_publisher("uchicago")
        assert is_publisher("Dynamic:UChicago")
        assert is_publisher("Dynamic:SpringerNature")
        assert is_publisher("Dynamic:SCIELO")
        assert not is_publisher("MAG")
        assert not is_publisher("Unpaywall")
        assert not is_publisher("Dynamic:Unpaywall")

    def test_allow_merge_distinct_ids_policy_and_timo_schema(self):
        from s2apler.timo.interface import Instance

        # Custom dynamic publisher not in static list becomes strict when allow_merge_distinct_ids=False.
        papers = {
            "a": _paper(
                title="Annual Report",
                source="Dynamic:NewPress",
                source_id="np-1",
                year=2020,
                allow_merge_distinct_ids=False,
            ),
            "b": _paper(
                title="Annual Report",
                source="Dynamic:NewPress",
                source_id="np-2",
                year=2024,
                allow_merge_distinct_ids=False,
            ),
        }
        # TIMO schema accepts the optional field cleanly and omits errors when absent.
        inst = Instance(
            papers={
                "a": {"sourced_paper_id": "a", **papers["a"]},
                "b": {"sourced_paper_id": "b", "title": "Annual Report"},
            }
        )
        assert inst.papers["a"].allow_merge_distinct_ids is False
        assert inst.papers["b"].allow_merge_distinct_ids is None

        dataset = PDData(papers, name="test", mode="inference")
        assert dataset.has_post_cluster_conflict("a", "b")
        assert _cluster_with_dists(dataset, {("a", "b"): 0.1}) == {frozenset({"a"}), frozenset({"b"})}

        # Explicit allow_merge_distinct_ids=True opts out even for a static publisher.
        opt_out = {
            "a": _paper(title="Collections", source="UChicago", source_id="1", allow_merge_distinct_ids=True),
            "b": _paper(title="Collections", source="UChicago", source_id="2", allow_merge_distinct_ids=True),
        }
        ds_opt_out = PDData(opt_out, name="test", mode="inference")
        assert not ds_opt_out.has_post_cluster_conflict("a", "b")


class TestPostClusterRefinement:
    def test_splits_uchicago_and_dynamic_publishers_without_cross_cluster_merges(self):
        papers = {
            "u1": _paper(title="Collections", source="UChicago", source_id="10.1086/1", doi="10.1086/1", year=1910),
            "u2": _paper(title="Collections", source="UChicago", source_id="10.1086/2", doi="10.1086/2", year=1915),
            "x1": _paper(title="Collections", source="MAG", year=1910),
            "x2": _paper(title="Collections", source="MAG", year=1915),
        }
        dataset = PDData(papers, name="test", mode="inference")
        # Baseline Stage 2 puts u1+u2 together and keeps x1, x2 in separate clusters.
        groups = _cluster_with_dists(
            dataset,
            {
                ("u1", "u2"): 0.1,
                ("u1", "x1"): 0.8,
                ("u2", "x2"): 0.8,
                ("x1", "x2"): 0.8,
            },
        )
        assert groups == {frozenset({"u1"}), frozenset({"u2"}), frozenset({"x1"}), frozenset({"x2"})}

    def test_preserves_sister_journal_same_author_close_year_republication(self):
        papers = {
            "a": _paper(
                title="Fungal monopoly promotes allergy",
                authors=[("Yvonne", "Bordon")],
                year=2014,
                source="SpringerNature",
                source_id="nri3633",
                doi="10.1038/nri3633",
            ),
            "b": _paper(
                title="Fungal monopoly promotes allergy",
                authors=[("Yvonne", "Bordon")],
                year=2014,
                source="SpringerNature",
                source_id="nrmicro3249",
                doi="10.1038/nrmicro3249",
            ),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert not dataset.has_post_cluster_conflict("a", "b")
        groups = _cluster_with_dists(dataset, {("a", "b"): 0.1})
        assert groups == {frozenset({"a", "b"})}

    def test_preserves_preprint_twin_and_identical_long_abstract_pairs(self):
        long_abs = (
            "Camillo Golgi studied the central nervous system during the late nineteenth and early "
            "twentieth centuries in Italy and developed the black reaction staining technique to "
            "visualize brain cells and neurons with remarkable precision and lasting scientific impact."
        )
        papers = {
            "pre": _paper(
                title="Short title",
                authors=[("A", "Smith")],
                year=2018,
                doi="10.1101/123456",
            ),
            "pub": _paper(
                title="Short title",
                authors=[("B", "Jones")],
                year=2023,
                doi="10.1000/published1",
            ),
            "ange": _paper(
                title="Short title",
                authors=[("A", "Mueller")],
                year=2015,
                doi="10.1002/ange.201500001",
            ),
            "anie": _paper(
                title="Short title",
                authors=[("B", "Schmidt")],
                year=2020,
                doi="10.1002/anie.201500001",
            ),
            "rep1": _paper(
                title="Camillo Golgi",
                authors=[("A", "Viets")],
                year=1926,
                doi="10.1000/copy1",
                abstract=long_abs,
            ),
            "rep2": _paper(
                title="Camillo Golgi",
                authors=[("B", "Fano")],
                year=1996,
                doi="10.1000/copy2",
                abstract=long_abs,
            ),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert not dataset.has_post_cluster_conflict("pre", "pub")
        assert not dataset.has_post_cluster_conflict("ange", "anie")
        assert not dataset.has_post_cluster_conflict("rep1", "rep2")

    def test_splits_distinct_published_doi_conflict(self):
        papers = {
            "a": _paper(
                title="Camillo Golgi",
                authors=[("Henry", "Viets")],
                year=1926,
                doi="10.1001/archneurpsyc.1926.02200230089009",
            ),
            "b": _paper(
                title="Camillo Golgi",
                authors=[("Jan", "van Gijn")],
                year=2001,
                doi="10.1007/s004150170171",
            ),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert dataset.has_post_cluster_conflict("a", "b")
        groups = _cluster_with_dists(dataset, {("a", "b"): 0.1})
        assert groups == {frozenset({"a"}), frozenset({"b"})}

    def test_respects_partial_supervision_and_require_seeds(self):
        def make_papers():
            return {
                "a": _paper(title="Collections", source="UChicago", source_id="10.1086/1", doi="10.1086/1", year=1910),
                "b": _paper(title="Collections", source="UChicago", source_id="10.1086/2", doi="10.1086/2", year=1920),
            }

        dataset_sup = PDData(make_papers(), name="test", mode="inference")
        assert _cluster_with_dists(dataset_sup, {("a", "b"): 0.0}, partial_supervision={("a", "b"): 0.0}) == {
            frozenset({"a", "b"})
        }
        dataset_seed = PDData(make_papers(), name="test", mode="inference", cluster_seeds={"a": {"b": "require"}})
        assert _cluster_with_dists(dataset_seed, {("a", "b"): 0.0}) == {frozenset({"a", "b"})}

    def test_keeps_identical_long_abstract_copies_together_when_splitting_conflicting_cluster(self):
        long_abs = (
            "Camillo Golgi studied the central nervous system during the late nineteenth and early "
            "twentieth centuries in Italy and developed the black reaction staining technique to "
            "visualize brain cells and neurons with remarkable precision and lasting scientific impact."
        )
        papers = {
            "d1": _paper(
                title="Camillo Golgi",
                authors=[("Henry", "Viets")],
                year=1926,
                doi="10.1001/archneurpsyc.1926.02200230089009",
            ),
            "d2": _paper(
                title="Camillo Golgi",
                authors=[("Jan", "van Gijn")],
                year=2001,
                doi="10.1007/s004150170171",
            ),
            "c1": _paper(title="Camillo Golgi", year=2017, source="ScienceParseMerged", abstract=long_abs),
            "c2": _paper(title="Camillo Golgi", year=2019, source="ScienceParseMerged", abstract=long_abs),
        }
        dataset = PDData(papers, name="test", mode="inference")
        # Without anchoring identical long abstracts, c1 is closer to d1 and c2 is closer to d2.
        groups = _cluster_with_dists(
            dataset,
            {
                ("d1", "d2"): 0.2,
                ("c1", "d1"): 0.1,
                ("c2", "d2"): 0.1,
                ("c1", "d2"): 0.4,
                ("c2", "d1"): 0.4,
                ("c1", "c2"): 0.25,
            },
        )
        assert any({"c1", "c2"} <= g for g in groups)
        assert not any({"d1", "d2"} <= g for g in groups)

    def test_splits_distinct_pmids_but_preserves_same_doi_dual_pmids(self):
        papers = {
            "p1": _paper(title="Oral Abstracts", authors=[("A", "Aby")], year=2021, pmid="1001"),
            "p2": _paper(title="Oral Abstracts", authors=[("B", "Butow")], year=2021, pmid="1002"),
            # Same DOI bilingual records with two PMIDs must stay together.
            "b1": _paper(
                title="COVID-19 and Smoking",
                authors=[("C", "Jimenez")],
                year=2020,
                doi="10.1000/bilingual",
                pmid="2001",
            ),
            "b2": _paper(
                title="COVID-19 y Tabaquismo",
                authors=[("D", "Ruiz")],
                year=2021,
                doi="10.1000/bilingual",
                pmid="2002",
            ),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert dataset.has_post_cluster_conflict("p1", "p2")
        assert not dataset.has_post_cluster_conflict("b1", "b2")
        groups = _cluster_with_dists(dataset, {("p1", "p2"): 0.1, ("b1", "b2"): 0.1})
        assert {frozenset({"p1"}), frozenset({"p2"}), frozenset({"b1", "b2"})} == groups

    def test_splits_boilerplate_titles_without_dois_across_authors_or_years(self):
        papers = {
            "dtic1": _paper(
                title="APPROVED FOR PUBLIC RELEASE; DISTRIBUTION UNLIMITED",
                authors=[("J", "Wilkins")],
                year=1998,
                pdf_hash="p1",
            ),
            "dtic2": _paper(
                title="APPROVED FOR PUBLIC RELEASE; DISTRIBUTION UNLIMITED",
                authors=[("D", "Manning")],
                year=2004,
                pdf_hash="p2",
            ),
            "fm1": _paper(title="Front Matter", year=2015, pdf_hash="f1"),
            "fm2": _paper(title="Front Matter", year=2020, pdf_hash="f2"),
            # Same boilerplate item (same year, same author, same PDF) stays together.
            "same1": _paper(title="Issue Information", authors=[("E", "Editor")], year=2022, pdf_hash="s1"),
            "same2": _paper(title="Issue Information", authors=[("E", "Editor")], year=2022, pdf_hash="s1"),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert dataset.has_post_cluster_conflict("dtic1", "dtic2")
        assert dataset.has_post_cluster_conflict("fm1", "fm2")
        assert not dataset.has_post_cluster_conflict("same1", "same2")
        groups = _cluster_with_dists(dataset, {("dtic1", "dtic2"): 0.1, ("fm1", "fm2"): 0.1, ("same1", "same2"): 0.1})
        assert groups == {
            frozenset({"dtic1"}),
            frozenset({"dtic2"}),
            frozenset({"fm1"}),
            frozenset({"fm2"}),
            frozenset({"same1", "same2"}),
        }


class TestGuardedIdJoinAndHeaders:
    def test_blocks_pdf_bridge_between_conflicting_publishers_and_reattaches_pdf(self):
        papers = {
            "pub1": _paper(
                title="Treatment of condition X",
                authors=[("B", "Crane")],
                source="Sage",
                source_id="10.1177/1",
                doi="10.1177/1",
                pdf_hash="pdf1",
            ),
            "pdf1": _paper(
                title="Treatment of condition X",
                source="MergedPDFExtraction",
                pdf_hash="pdf1",
            ),
            "pdf2": _paper(
                title="Treatment of condition X",
                source="MergedPDFExtraction",
                pdf_hash="pdf2",
            ),
            "pub2": _paper(
                title="Response to Treatment of condition X",
                authors=[("N", "Gabra")],
                source="Sage",
                source_id="10.1177/2",
                doi="10.1177/2",
                pdf_hash="pdf2",
            ),
        }
        dataset = PDData(papers, name="test", mode="inference")
        # Stage 2 puts pub1 + pdf1 + pdf2 together (label 0) and pub2 separately (label 1).
        joined = _join_clusters_by_ids(
            ["pub1", "pdf1", "pdf2", "pub2"],
            [0, 0, 0, 1],
            dataset,
            first_null_label=2,
            join_titled=True,
        )
        # pub1 and pub2 stay apart, and pdf2 re-attaches to its true owner pub2.
        assert joined[0] == joined[1]
        assert joined[2] == joined[3]
        assert joined[0] != joined[3]

    def test_running_header_splits_pdf_extractions_and_preserves_own_pdf_links(self):
        papers = {
            "acm1": _paper(
                title="Fluid Simulation for Animation",
                authors=[("R", "Bridson")],
                doi="10.1145/1001",
                pdf_hash="h1",
                source="ACM",
            ),
            "sp1": _paper(
                title="Siggraph 97 Visual Proceedings",
                source="ScienceParseMerged",
                pdf_hash="h1",
            ),
            "acm2": _paper(
                title="Real Time Hair Rendering",
                authors=[("S", "Marschner")],
                doi="10.1145/1002",
                pdf_hash="h2",
                source="ACM",
            ),
            "sp2": _paper(
                title="Siggraph 97 Visual Proceedings",
                source="ScienceParseMerged",
                pdf_hash="h2",
            ),
        }
        dataset = PDData(papers, name="test", mode="inference")
        assert dataset.running_headers == {"sp1", "sp2"}
        # Stage 2 merges sp1+sp2 via identical running header, keeps acm1 and acm2 separate.
        groups = _cluster_with_dists(
            dataset,
            {
                ("sp1", "sp2"): 0.1,
                ("acm1", "sp1"): 0.9,
                ("acm2", "sp2"): 0.9,
                ("acm1", "acm2"): LARGE_DISTANCE,
            },
        )
        assert groups == {frozenset({"acm1", "sp1"}), frozenset({"acm2", "sp2"})}

    def test_post_join_refinement_splits_transitive_doi_bridge_and_keeps_pdfs(self):
        # Third-party Unpaywall record for Part 2 lands in Part 1's initial cluster, while
        # UChicago Part 2 sits in another cluster. Direct DOI join bridges both clusters into
        # one conflicting cluster; post-join refinement must split Part 1 from Part 2 and keep
        # each PDF attached to its own part.
        papers = {
            "pub1": _paper(
                title="The Search for Common Ground, Part 1",
                authors=[("Nancy", "Davis")],
                year=1993,
                doi="10.1086/293524",
                source="UChicago",
                source_id="10.1086/293524",
                pdf_hash="pdf1",
            ),
            "unp1": _paper(
                title="The Search for Common Ground, Part 1 Review",
                authors=[("Nancy", "Davis")],
                year=1993,
                doi="10.1086/293524",
                source="Unpaywall",
                source_id="10.1086/293524",
            ),
            "pdf1": _paper(
                title="The Search for Common Ground , Part 1 *",
                authors=[("N", "Davist")],
                year=2010,
                source="MergedPDFExtraction",
                pdf_hash="pdf1",
            ),
            "pub2": _paper(
                title="The Search for Common Ground, Part 2",
                authors=[("Nancy", "Davis")],
                year=1993,
                doi="10.1086/293551",
                source="UChicago",
                source_id="10.1086/293551",
                pdf_hash="pdf2",
            ),
            "unp2": _paper(
                title="The Search for Common Ground, Part 2 Review",
                authors=[("Nancy", "Davis")],
                year=1993,
                doi="10.1086/293551",
                source="Unpaywall",
                source_id="10.1086/293551",
            ),
            "pdf2": _paper(
                title="The Search for Common Ground , Part 2 *",
                authors=[("N", "Davist")],
                year=2010,
                source="MergedPDFExtraction",
                pdf_hash="pdf2",
            ),
        }
        dataset = PDData(papers, name="test", mode="inference")
        # Initial linkage puts {pub1, unp1, unp2} together (dist 0.1), {pub2, pdf2} together
        # (dist 0.0 via pdf2), and leaves pdf1 alone (high distance to unp1).
        groups = _cluster_with_dists(
            dataset,
            {
                ("pub1", "unp1"): 0.0,
                ("pub2", "unp2"): 0.0,
                ("pub1", "pdf1"): 0.0,
                ("pub2", "pdf2"): 0.0,
                ("pub1", "unp2"): 0.1,
                ("unp1", "unp2"): 0.1,
                ("pub1", "pub2"): 0.8,
                ("unp1", "pub2"): 0.8,
                ("unp1", "pdf1"): 0.99,
                ("unp2", "pdf1"): 0.99,
                ("pub2", "pdf1"): 0.99,
                ("pdf1", "pdf2"): 0.99,
                ("pub1", "pdf2"): 0.9,
                ("unp1", "pdf2"): 0.9,
                ("unp2", "pdf2"): 0.6,
            },
        )
        assert groups == {
            frozenset({"pub1", "unp1", "pdf1"}),
            frozenset({"pub2", "unp2", "pdf2"}),
        }


class _ConstantClassifier:
    def __init__(self, distance: float):
        self.distance = distance

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        vals = np.full(len(features), self.distance, dtype=float)
        return np.column_stack((vals, 1.0 - vals))


class TestIncrementalConflictParity:
    def test_incremental_blocks_conflicting_attachment_to_seed_cluster(self):
        papers = {
            "s1": _paper(
                title="Annual Review, Part 1",
                authors=[("Alice", "Smith")],
                year=2020,
                doi="10.1086/1001",
                source="UChicago",
                source_id="10.1086/1001",
            ),
            "s2": _paper(
                title="Annual Review, Part 1",
                authors=[("Alice", "Smith")],
                year=2020,
                doi="10.1086/1001",
                source="Crossref",
            ),
            "u1": _paper(
                title="Annual Review, Part 2",
                authors=[("Alice", "Smith")],
                year=2020,
                doi="10.1086/1002",
                source="UChicago",
                source_id="10.1086/1002",
            ),
        }
        dataset = PDData(
            papers,
            name="inc_conflict",
            mode="inference",
            cluster_seeds={"s1": {"s2": "require"}},
        )
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.05),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        out = clusterer.predict_incremental(["s1", "s2", "u1"], dataset)
        assert {frozenset(g) for g in out.values()} == {frozenset({"s1", "s2"}), frozenset({"u1"})}

    def test_incremental_blocks_mutually_conflicting_unassigned_in_same_seed_cluster(self):
        papers = {
            "s1": _paper(title="Clinical Notes", authors=[("A", "Brown")], year=2015, source="Crossref"),
            "s2": _paper(title="Clinical Notes", authors=[("A", "Brown")], year=2015, source="MAG"),
            "u1": _paper(
                title="Clinical Notes",
                authors=[("A", "Brown")],
                year=2015,
                doi="10.1001/a",
                source="Springer",
                source_id="10.1001/a",
            ),
            "u2": _paper(
                title="Clinical Notes",
                authors=[("B", "Green")],
                year=2021,
                doi="10.1001/b",
                source="Springer",
                source_id="10.1001/b",
            ),
        }
        dataset = PDData(
            papers,
            name="inc_mutual",
            mode="inference",
            cluster_seeds={"s1": {"s2": "require"}},
        )
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.05),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        out = clusterer.predict_incremental(["s1", "s2", "u1", "u2"], dataset)
        groups = {frozenset(g) for g in out.values()}
        assert frozenset({"s1", "s2", "u1"}) in groups
        assert frozenset({"u2"}) in groups

    def test_incremental_blocks_disallow_partner_in_large_seed_cluster(self):
        papers = {f"s{i}": _paper(title="Shared Title", authors=[("A", "Smith")], year=2020) for i in range(5)}
        papers["u1"] = _paper(title="Shared Title", authors=[("A", "Smith")], year=2020)
        dataset = PDData(
            papers,
            name="inc_disallow_large",
            mode="inference",
            cluster_seeds={
                "s0": {"s1": "require", "s2": "require", "s3": "require", "s4": "require"},
                "u1": {"s0": "disallow"},
            },
        )
        # Even with 4 seeds at 0.05 and only 1 disallowed seed (average < eps), u1 must stay out.
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.05),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        out = clusterer.predict_incremental(["s0", "s1", "s2", "s3", "s4", "u1"], dataset)
        assert {frozenset(g) for g in out.values()} == {
            frozenset({"s0", "s1", "s2", "s3", "s4"}),
            frozenset({"u1"}),
        }

    def test_incremental_skips_conflict_guard_when_supervision_disabled(self):
        papers = {
            "s1": _paper(
                title="Annual Review, Part 1",
                authors=[("Alice", "Smith")],
                year=2020,
                doi="10.1086/1001",
                source="UChicago",
                source_id="10.1086/1001",
            ),
            "s2": _paper(
                title="Annual Review, Part 1",
                authors=[("Alice", "Smith")],
                year=2020,
                doi="10.1086/1001",
                source="Crossref",
            ),
            "u1": _paper(
                title="Annual Review, Part 2",
                authors=[("Alice", "Smith")],
                year=2020,
                doi="10.1086/1002",
                source="UChicago",
                source_id="10.1086/1002",
            ),
        }
        dataset = PDData(
            papers,
            name="inc_no_sup",
            mode="inference",
            cluster_seeds={"s1": {"s2": "require"}},
        )
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.05),
            n_jobs=1,
            use_default_constraints_as_supervision=False,
        )
        clusterer.set_params({"eps": 0.5})
        out = clusterer.predict_incremental(["s1", "s2", "u1"], dataset)
        assert {frozenset(g) for g in out.values()} == {frozenset({"s1", "s2", "u1"})}


@pytest.mark.skipif(not os.path.exists("data/prod_model.pickle"), reason="needs the tracked production model")
def test_load_clusterer_silences_legacy_label_encoder_warning_and_refreshes_le():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clusterer = load_clusterer("data/prod_model.pickle")
    inconsistent = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
    assert inconsistent == []
    le = getattr(clusterer.classifier, "_le", None)
    assert isinstance(le, LabelEncoder)
    assert np.array_equal(le.classes_, np.array([0.0, 1.0]))


class TestReviewRegressionFixes:
    def test_poison_doi_filtering_preserves_container_pdf(self):
        # Astra #1 & Fable #4: 3 unrelated papers share poison DOI 10.15446/hys, and one shares
        # an issue PDF with a fourth unrelated paper carrying a different real DOI. Dropping the
        # poison DOI must NOT reactivate the container PDF.
        papers = {
            "p1": _paper(
                title="Quantum Optics in Cold Atoms",
                authors=[("Alice", "Alpha")],
                year=2018,
                doi="10.15446/hys",
                pdf_hash="issue_pdf",
            ),
            "p2": _paper(
                title="Medieval Urban Architecture in Europe",
                authors=[("Bob", "Beta")],
                year=2018,
                doi="10.15446/hys",
            ),
            "p3": _paper(
                title="Marine Phytoplankton Ecology Study",
                authors=[("Carol", "Gamma")],
                year=2018,
                doi="10.15446/hys",
            ),
            "p4": _paper(
                title="Agricultural Trade Policy Reform",
                authors=[("David", "Delta")],
                year=2018,
                doi="10.15446/hys.12345",
                pdf_hash="issue_pdf",
            ),
        }
        dataset = PDData(papers, name="poison_container", mode="inference")
        assert dataset.papers["p1"].doi is None
        assert dataset.papers["p4"].doi == "10.15446/hys.12345"
        assert "issue_pdf" in dataset.multi_doi_pdf_hashes
        assert dataset.get_constraint("p1", "p4") is None

    def test_incremental_altered_cluster_enforces_disallow_against_full_restored_cluster(self):
        # Astra #2: altered cluster {a, b} splits into subclusters during reclustering; u matches
        # a's DOI, while b has an explicit disallow seed against u. u must NOT merge into {a, b}.
        papers = {
            "a": _paper(
                title="Clinical Notes",
                authors=[],
                year=2020,
                doi="10.1086/1001",
                source="Dynamic:UChicago",
                source_id="10.1086/1001",
            ),
            "b": _paper(
                title="Clinical Notes",
                authors=[],
                year=2020,
                doi="10.1086/1002",
                source="Dynamic:UChicago",
                source_id="10.1086/1002",
            ),
            "u": _paper(
                title="Clinical Notes",
                authors=[],
                year=2020,
                doi="10.1086/1001",
                source="Crossref",
            ),
        }
        dataset = PDData(
            papers,
            name="inc_altered_disallow",
            mode="inference",
            cluster_seeds={"a": {"b": "require"}, "b": {"u": "disallow"}},
            altered_cluster_papers=["a"],
        )
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.02),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        out = clusterer.predict_incremental(["a", "b", "u"], dataset)
        assert {frozenset(g) for g in out.values()} == {frozenset({"a", "b"}), frozenset({"u"})}

    def test_incremental_does_not_orphan_paper_sharing_work_id_with_seed_cluster(self):
        # Fable #2: seed cluster {m1 (DOI A), m2 (DOI B, conflicting)} already exists; new paper n
        # carries DOI A and should join its DOI's seed cluster instead of being orphaned.
        papers = {
            "m1": _paper(title="Short Title", authors=[("Alice", "Smith")], year=2010, doi="10.1000/a"),
            "m2": _paper(title="Short Title", authors=[("Bob", "Jones")], year=2022, doi="10.1000/b"),
            "n": _paper(title="Short Title", authors=[("Alice", "Smith")], year=2010, doi="10.1000/a"),
        }
        dataset = PDData(
            papers,
            name="inc_shared_doi_seed",
            mode="inference",
            cluster_seeds={"m1": {"m2": "require"}},
        )
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.3),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        out = clusterer.predict_incremental(["m1", "m2", "n"], dataset)
        assert {frozenset(g) for g in out.values()} == {frozenset({"m1", "m2", "n"})}

    def test_refinement_never_splits_require_seed_pair(self):
        # Fable #1: s1 and s2 share a require seed; conflicting DOIs propagated through a and z
        # must never separate s1 from s2 regardless of paper ID sort order.
        for s1_id, s2_id in [("s1", "s2"), ("z1", "a2")]:
            papers = {
                "a": _paper(title="Short Note", authors=[("Alice", "Smith")], year=2010, doi="10.1000/a"),
                s1_id: _paper(title="Short Note", authors=[("Alice", "Smith")], year=2010, doi="10.1000/a"),
                s2_id: _paper(title="Short Note", authors=[("Bob", "Jones")], year=2022, doi="10.1000/b"),
                "z": _paper(title="Short Note", authors=[("Bob", "Jones")], year=2022, doi="10.1000/b"),
            }
            dataset = PDData(
                papers,
                name="req_seed_intact",
                mode="inference",
                cluster_seeds={s1_id: {s2_id: "require"}},
            )
            groups = _cluster_with_dists(
                dataset,
                {
                    ("a", s1_id): 0.0,
                    (s1_id, s2_id): 0.0,
                    (s2_id, "z"): 0.0,
                    ("a", s2_id): 0.2,
                    ("a", "z"): 0.2,
                    (s1_id, "z"): 0.2,
                },
            )
            assert any({s1_id, s2_id}.issubset(g) for g in groups)

    def test_vectorized_conflict_mask_matches_scalar_has_post_cluster_conflict(self):
        # Exact parity check across all 6 conflict rules + positive work evidence + seeds/supervision.
        abs_shared = " ".join(f"word{k}" for k in range(60))
        abs_near = " ".join(f"word{k}" for k in range(58)) + " extra1 extra2"
        abs_diff = " ".join(f"other{k}" for k in range(60))
        papers = {
            "p0": _paper(
                title="Front Matter",
                authors=[("A", "Smith")],
                year=2010,
                doi="10.1000/1",
                source="UChicago",
                source_id="s1",
                abstract=abs_shared,
                pdf_hash="h1",
            ),
            "p1": _paper(
                title="Front Matter",
                authors=[("B", "Jones")],
                year=2015,
                doi="10.1000/2",
                source="UChicago",
                source_id="s2",
                abstract=abs_diff,
                pdf_hash="h2",
            ),
            "p2": _paper(
                title="Front Matter",
                authors=[("B", "Jones")],
                year=2015,
                doi="10.1000/3",
                source="Crossref",
                abstract=abs_near,
                pdf_hash="h3",
            ),
            "p3": _paper(
                title="Brief Study",
                authors=[("C", "Brown")],
                year=2012,
                pmid="111",
                source="Medline",
                source_id="m1",
                source_uris=["https://example.org/x"],
            ),
            "p4": _paper(
                title="Brief Study",
                authors=[("D", "Green")],
                year=2020,
                pmid="222",
                source="Medline",
                source_id="m2",
                source_uris=["https://example.org/x"],
            ),
            "p5": _paper(
                title="Brief Study",
                authors=[("E", "White")],
                year=2021,
                pmid="333",
                source="Medline",
                source_id="m3",
            ),
            "p6": _paper(
                title="Erratum: Brief Study",
                authors=[("E", "White")],
                year=2021,
                doi="10.1000/err",
                source="Crossref",
            ),
            "p7": _paper(
                title="Siggraph 97 Visual Proceedings",
                source="ScienceParseMerged",
                pdf_hash="rh1",
            ),
            "p8": _paper(
                title="Siggraph 97 Visual Proceedings",
                source="ScienceParseMerged",
                pdf_hash="rh2",
            ),
            "p9": _paper(title="Fluid Dynamics in Graphics", authors=[("X", "One")], pdf_hash="rh1", source="ACM"),
            "p10": _paper(title="Hair Shading Methods", authors=[("Y", "Two")], pdf_hash="rh2", source="ACM"),
        }
        dataset = PDData(papers, name="parity", mode="inference", cluster_seeds={"p3": {"p5": "require"}})
        pids = sorted(papers)
        supervision = {("p0", "p1"): 0.0}
        vec = _cluster_conflict_pairs(pids, dataset, supervision)
        scalar = []
        for i, j in combinations(range(len(pids)), 2):
            a, b = pids[i], pids[j]
            if (a, b) in supervision or (b, a) in supervision:
                continue
            if a in dataset.cluster_seeds_require and dataset.cluster_seeds_require[
                a
            ] == dataset.cluster_seeds_require.get(b):
                continue
            if dataset.has_post_cluster_conflict(a, b):
                scalar.append((i, j))
        assert vec == scalar

    def test_large_boilerplate_cluster_conflict_screening_is_fast(self):
        # Fable #3: 1,600 Front Matter records with distinct DOIs and long abstracts used to take
        # ~43s in Python; vectorized conflict screening + prefix-filtered abstracts stays sub-second.
        def _alpha_tag(num: int) -> str:
            chars = []
            for _ in range(4):
                chars.append(chr(ord("a") + (num % 26)))
                num //= 26
            return "".join(chars)

        n = 1600
        papers = {
            f"p{i:04d}": _paper(
                title="Front Matter",
                authors=[("Author", f"Last{_alpha_tag(i)}")],
                year=2000 + (i % 25),
                doi=f"10.1000/fm.{i}",
                abstract=" ".join(f"tok{_alpha_tag(i)}{_alpha_tag(w)}" for w in range(45)),
                source="Crossref",
            )
            for i in range(n)
        }
        dataset = PDData(papers, name="fast_boiler", mode="inference")
        pids = sorted(papers)
        t0 = time.perf_counter()
        from s2apler.model import _cluster_conflict_mask

        res = _cluster_conflict_mask(pids, dataset, {})
        elapsed = time.perf_counter() - t0
        assert res is not None
        assert int(res.sum()) == n * (n - 1) // 2
        assert elapsed < 2.0, f"conflict screening took {elapsed:.2f}s for {n} boilerplate records"

    def test_refinement_never_splits_zero_distance_partial_supervision_pair(self):
        # Astra round-2 #1: explicit zero-distance partial_supervision must not be split when
        # propagated conflicts separate the rest of the two DOI groups.
        papers = {
            "a": _paper(title="Short Note", authors=[("Alice", "Smith")], year=2010, doi="10.1000/a"),
            "b": _paper(title="Short Note", authors=[("Alice", "Smith")], year=2010, doi="10.1000/a"),
            "c": _paper(title="Short Note", authors=[("Bob", "Jones")], year=2022, doi="10.1000/b"),
            "d": _paper(title="Short Note", authors=[("Bob", "Jones")], year=2022, doi="10.1000/b"),
        }
        dataset = PDData(papers, name="ps_zero_intact", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.2),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        preds, _ = clusterer.predict(
            dataset.get_blocks(),
            dataset,
            partial_supervision={("b", "c"): 0.0},
        )
        groups = {frozenset(g) for g in preds.values()}
        assert any({"b", "c"}.issubset(g) for g in groups)

    def test_templated_long_abstracts_same_and_differing_prefix_stay_fast(self):
        # Astra round-2 #2 (22.3s) & Fable round-2 #1 (16.3s): 1,500 Front Matter records with
        # near-identical templated abstracts (both same-prefix and differing-prefix) stay sub-second.
        def _tag(num: int) -> str:
            chars = []
            for _ in range(4):
                chars.append(chr(ord("a") + (num % 26)))
                num //= 26
            return "".join(chars)

        shared_body = " ".join(f"commonword{_tag(w)}" for w in range(100))
        n = 1500
        from s2apler.model import _cluster_conflict_mask

        # Case A: identical 200-char prefix + distinct trailing token (all pairs share prefix).
        same_prefix_papers = {
            f"p{i:04d}": _paper(
                title="Front Matter",
                authors=[("A", f"Auth{_tag(i)}")],
                year=2000 + (i % 20),
                doi=f"10.1000/sp.{i}",
                pdf_hash=f"pdf_{i}",
                abstract=f"{shared_body} tail{_tag(i)}",
                source="Crossref",
            )
            for i in range(n)
        }
        ds_same = PDData(same_prefix_papers, name="same_prefix_tpl", mode="inference")
        t0 = time.perf_counter()
        res_same = _cluster_conflict_mask(sorted(same_prefix_papers), ds_same, {})
        elapsed_same = time.perf_counter() - t0
        assert res_same is None
        assert elapsed_same < 2.0, f"same-prefix templated screen took {elapsed_same:.2f}s"

        # Case B: differing leading tokens + 100 shared words (Jaccard ~0.98 across all pairs).
        diff_prefix_papers = {
            f"p{i:04d}": _paper(
                title="Front Matter",
                authors=[("A", f"Auth{_tag(i)}")],
                year=2000 + (i % 20),
                doi=f"10.1000/dp.{i}",
                pdf_hash=f"pdf_{i}",
                abstract=f"volume{_tag(i)} issue{_tag(i % 7)} {shared_body}",
                source="Crossref",
            )
            for i in range(n)
        }
        ds_diff = PDData(diff_prefix_papers, name="diff_prefix_tpl", mode="inference")
        t1 = time.perf_counter()
        res_diff = _cluster_conflict_mask(sorted(diff_prefix_papers), ds_diff, {})
        elapsed_diff = time.perf_counter() - t1
        assert res_diff is None
        assert elapsed_diff < 5.0, f"differing-prefix templated screen took {elapsed_diff:.2f}s"

    def test_blocked_pdf_bridge_between_large_clusters_is_memoized_and_fast(self):
        # Fable round-2 #2: two 1,000-paper titled clusters linked by K=40 records sharing a
        # non-container pdf_hash with one publisher conflict used to rescan |A|*|B| K times (>80s).
        n_half = 1000
        k_shared = 40
        papers = {}
        pids = []
        labels = []
        for i in range(n_half):
            pid_a = f"a{i:04d}"
            papers[pid_a] = _paper(
                title="Paper Cluster A",
                authors=[("Alice", "Smith")],
                year=2020,
                source="ACL" if i == 0 else "Crossref",
                source_id="acl_a" if i == 0 else f"cr_a_{i}",
                pdf_hash="shared_bridge_pdf" if i < k_shared // 2 else None,
            )
            pids.append(pid_a)
            labels.append(0)
        for i in range(n_half):
            pid_b = f"b{i:04d}"
            papers[pid_b] = _paper(
                title="Paper Cluster B",
                authors=[("Bob", "Jones")],
                year=2020,
                source="ACL" if i == 0 else "Crossref",
                source_id="acl_b" if i == 0 else f"cr_b_{i}",
                pdf_hash="shared_bridge_pdf" if i < k_shared // 2 else None,
            )
            pids.append(pid_b)
            labels.append(1)

        dataset = PDData(papers, name="large_pdf_bridge", mode="inference")
        t0 = time.perf_counter()
        joined = _join_clusters_by_ids(pids, labels, dataset, first_null_label=2, join_titled=True)
        elapsed = time.perf_counter() - t0
        assert joined[0] != joined[n_half]
        assert elapsed < 2.0, f"blocked PDF bridge on 2x{n_half} took {elapsed:.2f}s"

    def test_pdf_reattachment_preserves_zero_distance_partial_supervision(self):
        # Astra round-3 #1: a and c are distinct Sage records, b is a Grobid extraction sharing c's
        # pdf_hash, with explicit partial_supervision pinning (a, b) together and (a, c) apart.
        # Blocked PDF reattachment must not yank b away from its zero-distance supervised peer a.
        papers = {
            "a": _paper(
                title="Shared Study Title",
                authors=[("Alice", "Smith")],
                year=2020,
                source="Sage",
                source_id="sage_1",
            ),
            "b": _paper(
                title="Shared Study Title",
                authors=[("Alice", "Smith")],
                year=2020,
                source="Grobid",
                pdf_hash="pdf_c",
            ),
            "c": _paper(
                title="Shared Study Title",
                authors=[("Bob", "Jones")],
                year=2020,
                source="Sage",
                source_id="sage_2",
                pdf_hash="pdf_c",
            ),
        }
        dataset = PDData(papers, name="pdf_reattach_ps", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.8),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        preds, _ = clusterer.predict(
            dataset.get_blocks(),
            dataset,
            partial_supervision={("a", "b"): 0.0, ("a", "c"): LARGE_DISTANCE},
        )
        assert {frozenset(g) for g in preds.values()} == {frozenset({"a", "b"}), frozenset({"c"})}

    def test_pdf_join_of_many_singletons_is_linear_not_cubic(self):
        # Astra round-3 #2: 1,200 Front Matter singletons sharing one non-container pdf_hash used
        # to trigger O(N^3) triangle rescans (25.96s); indexed PDF bridge checks stay milliseconds.
        n = 1200
        papers = {
            f"p{i:04d}": _paper(
                title="Front Matter",
                authors=[],
                year=2020,
                source="Crossref",
                pdf_hash="one_shared_pdf",
            )
            for i in range(n)
        }
        dataset = PDData(papers, name="linear_pdf_join", mode="inference")
        pids = sorted(papers)
        t0 = time.perf_counter()
        joined = _join_clusters_by_ids(pids, list(range(n)), dataset, first_null_label=n, join_titled=True)
        elapsed = time.perf_counter() - t0
        assert len(set(joined)) == 1
        assert elapsed < 1.0, f"PDF join of {n} singletons took {elapsed:.2f}s"

    def test_incremental_two_seeds_many_unassigned_is_linear_not_quadratic(self):
        # Astra round-3 #3: 2,000 Grobid records sharing one pdf_hash with 2 seeds used to scan
        # growing subcluster lists twice per paper (4.78s); indexed screening stays linear.
        n = 2000
        papers = {
            str(i): _paper(
                title="Clinical Notes",
                authors=[],
                year=2020,
                source="Grobid",
                pdf_hash="shared_grobid_pdf",
            )
            for i in range(n)
        }
        dataset = PDData(
            papers,
            name="linear_inc",
            mode="inference",
            cluster_seeds={"0": {"1": "require"}},
        )
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.05),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        t0 = time.perf_counter()
        out = clusterer.predict_incremental([str(i) for i in range(n)], dataset)
        elapsed = time.perf_counter() - t0
        assert len(out) == 1
        assert len(next(iter(out.values()))) == n
        assert elapsed < 1.0, f"predict_incremental on {n} records took {elapsed:.2f}s"

    def test_pdf_reattachment_respects_explicit_partial_supervision_separation(self):
        # Astra round-4 #1: partial_supervision keeps (a, b) together and separates b from c/d;
        # blocked PDF reattachment must not move b into c's cluster.
        papers = {
            "a": _paper(title="Shared Title", authors=[], year=2020),
            "b": _paper(title="Shared Title", authors=[], year=2020, source="Grobid", pdf_hash="h"),
            "c": _paper(
                title="Shared Title",
                authors=[("Alice", "Smith")],
                year=2020,
                source="Sage",
                pmid="101",
                pdf_hash="h",
            ),
            "d": _paper(
                title="Shared Title",
                authors=[("Bob", "Jones")],
                year=2020,
                source="Grobid",
                pmid="102",
                pdf_hash="h",
            ),
        }
        dataset = PDData(
            papers,
            name="pdf_reattach_sep",
            mode="inference",
            cluster_seeds={"a": {"c": "disallow", "d": "disallow"}},
        )
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.8),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        preds, _ = clusterer.predict(
            dataset.get_blocks(),
            dataset,
            partial_supervision={
                ("a", "b"): 0.1,
                ("b", "c"): LARGE_DISTANCE,
                ("b", "d"): LARGE_DISTANCE,
                ("c", "d"): 0.9,
            },
        )
        groups = {frozenset(g) for g in preds.values()}
        assert frozenset({"a", "b"}) in groups
        assert not any({"b", "c"}.issubset(g) for g in groups)

    def test_fragmented_publisher_singletons_sharing_pdf_do_not_blow_up_time_or_memory(self):
        # Astra round-4 #2: 1,200 Sage singletons titled "Conference Abstracts" with distinct
        # source_ids and one shared pdf_hash used to take 15.36s / 116.7 MB in pdf_conflict_cache.
        n = 1200
        papers = {
            f"p{i:04d}": _paper(
                title="Conference Abstracts",
                authors=[],
                year=2020,
                source="Sage",
                source_id=f"sage_{i}",
                pdf_hash="shared_conf_pdf",
            )
            for i in range(n)
        }
        dataset = PDData(papers, name="frag_pub_pdf", mode="inference")
        pids = sorted(papers)
        t0 = time.perf_counter()
        joined = _join_clusters_by_ids(pids, list(range(n)), dataset, first_null_label=n, join_titled=True)
        elapsed = time.perf_counter() - t0
        assert len(set(joined)) == n
        assert elapsed < 2.0, f"fragmented publisher PDF join took {elapsed:.2f}s for {n} records"

    def test_overlapping_require_seeds_form_connected_component(self):
        # Repo audit #1: {"a":{"b":"require"}, "b":{"c":"require"}} must keep a, b, c in one seed cluster.
        papers = {k: _paper(title="Identical Title", authors=[("A", "Smith")], year=2020) for k in ("a", "b", "c")}
        dataset = PDData(
            papers,
            name="overlap_req",
            mode="inference",
            cluster_seeds={"a": {"b": "require"}, "b": {"c": "require"}},
        )
        assert dataset.cluster_seeds_require["a"] == dataset.cluster_seeds_require["b"]
        assert dataset.cluster_seeds_require["b"] == dataset.cluster_seeds_require["c"]
        assert dataset.max_seed_cluster_id == 1

    def test_null_authors_in_timo_instance_does_not_crash(self):
        # Repo audit #3: TIMO Paper allows authors=None; PDData must accept it without TypeError.
        from s2apler.timo.interface import Instance

        inst = Instance(papers={"a": {"sourced_paper_id": "a", "title": "Example", "authors": None}})
        dataset = PDData(dict(inst.dict()["papers"]), name="null_authors", mode="inference")
        assert dataset.papers["a"].authors == []

    @pytest.mark.skipif(not os.path.exists("data/prod_model.pickle"), reason="needs the tracked production model")
    def test_timo_incremental_mode_respects_block_boundaries(self):
        # Repo audit #2: adding an intra-block require seed in block x must not merge block y into x.
        from s2apler.timo.interface import Instance, Predictor, PredictorConfig

        predictor = Predictor(PredictorConfig(n_jobs=1), "data")
        base_paper = {
            "title": "Deep learning for image restoration",
            "authors": [{"author_info_first": "John", "author_info_last": "Smith"}],
            "year": 2021,
        }
        inst = Instance(
            papers={
                "a": {"sourced_paper_id": "a", "block": "x", **base_paper},
                "b": {"sourced_paper_id": "b", "block": "x", **base_paper},
                "c": {"sourced_paper_id": "c", "block": "y", **base_paper},
            },
            cluster_seeds={"a": {"b": "require"}},
        )
        out = predictor.predict_one(inst).prediction
        assert {frozenset(g) for g in out.values()} == {frozenset({"a", "b"}), frozenset({"c"})}

    def test_concurrent_python_featurization_is_thread_safe(self):
        # Repo audit #4: concurrent backend="python" calls with colliding paper IDs must not race
        # on module global_dataset.
        import threading
        from s2apler.featurizer import many_pairs_featurize

        ds_a = PDData(
            {
                "a": _paper(title="Paper One", authors=[("A", "Smith")], year=2020),
                "b": _paper(title="Paper One", authors=[("A", "Smith")], year=2020),
            },
            name="ds_a",
            mode="inference",
        )
        ds_b = PDData(
            {
                "a": _paper(title="Paper One", authors=[("A", "Smith")], year=2020),
                "b": _paper(title="Paper One", authors=[("A", "Smith")], year=2025),
            },
            name="ds_b",
            mode="inference",
        )
        fi = FeaturizationInfo(features_to_use=["year_diff"])
        results: dict[str, float] = {}
        barrier = threading.Barrier(2)

        def _worker(tag: str, ds: PDData):
            barrier.wait()
            for _ in range(20):
                feats, _ = many_pairs_featurize([("a", "b", 0)], ds, fi, n_jobs=1, backend="python")
                results[tag] = float(feats[0, 0])

        t1 = threading.Thread(target=_worker, args=("a", ds_a))
        t2 = threading.Thread(target=_worker, args=("b", ds_b))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert results["a"] == 0.0
        assert results["b"] == 5.0

    def test_batched_pdf_join_above_8_roots_still_merges_compatible_roots(self):
        # Astra round-5 #3: when >8 titled roots share a pdf_hash with no post-cluster conflict
        # and titled_roots[0] is disallowed from all others, b..i must still merge with each other.
        pids = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]
        papers = {
            pid: _paper(title=f"Unique Title {pid}", authors=[("A", "Smith")], year=2020, pdf_hash="shared_pdf")
            for pid in pids
        }
        seeds = {"a": {other: "disallow" for other in pids[1:]}}
        dataset = PDData(papers, cluster_seeds=seeds, name="batched_pdf_disallow", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        pred, _ = clusterer.predict({"b": pids}, dataset)
        assert {frozenset(g) for g in pred.values()} == {frozenset({"a"}), frozenset(pids[1:])}

    def test_null_title_attachment_respects_hard_partial_supervision(self):
        # Astra round-5 #4: null-title ID attachment must forward partial_supervision so
        # LARGE_DISTANCE prevents a null-title record from joining a same-DOI titled cluster.
        papers = {
            "a": _paper(title="Valid Title", doi="10.1234/x"),
            "b": _paper(title=None, doi="10.1234/x"),
        }
        dataset = PDData(papers, name="null_title_supervision", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.1),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        pred, _ = clusterer.predict({"b": ["a", "b"]}, dataset, partial_supervision={("a", "b"): LARGE_DISTANCE})
        assert {frozenset(g) for g in pred.values()} == {frozenset({"a"}), frozenset({"b"})}

    def test_predict_does_not_collide_none_and_string_none_blocks(self):
        # Distinct block keys None and "None" must neither overwrite nor merge in Clusterer.predict.
        papers = {
            "a": _paper(title="Alpha Paper", block=None),
            "b": _paper(title="Beta Paper", block="None"),
        }
        dataset = PDData(papers, name="none_block_collision", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        pred, _ = clusterer.predict(dataset.get_blocks(), dataset)
        assert {frozenset(g) for g in pred.values()} == {frozenset({"a"}), frozenset({"b"})}

    def test_timo_multiblock_seeded_preserves_container_pdf(self):
        # Astra round-5 #1: multi-block seeded TIMO must preserve request-wide multi_doi_pdf_hashes
        # rather than rebuilding a per-block PDData that loses cross-block DOIs.
        from s2apler.timo.interface import Instance, Predictor, PredictorConfig

        predictor = Predictor.__new__(Predictor)
        predictor._config = PredictorConfig(n_jobs=1)
        predictor.clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        predictor.clusterer.set_params({"eps": 0.5})
        inst = Instance(
            papers={
                "a": {"sourced_paper_id": "a", "block": "A", "title": "First", "doi": "10.1234/a", "pdf_hash": "h"},
                "b": {"sourced_paper_id": "b", "block": "A", "title": "First", "doi": "10.1234/a", "pdf_hash": "h"},
                "c": {"sourced_paper_id": "c", "block": "A", "title": "Unrelated", "pdf_hash": "h"},
                "d": {"sourced_paper_id": "d", "block": "B", "title": "Other", "doi": "10.1234/d", "pdf_hash": "h"},
            },
            cluster_seeds={"a": {"b": "require"}},
        )
        out = predictor.predict_one(inst).prediction
        assert {frozenset(g) for g in out.values()} == {frozenset({"a", "b"}), frozenset({"c"}), frozenset({"d"})}

    def test_timo_multiblock_seeded_does_not_drop_papers_on_none_block_collision(self):
        # Astra round-5 #2: block=None (seeded) and block="None" (unseeded) must not collide on "None_0".
        from s2apler.timo.interface import Instance, Predictor, PredictorConfig

        predictor = Predictor.__new__(Predictor)
        predictor._config = PredictorConfig(n_jobs=1)
        predictor.clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        predictor.clusterer.set_params({"eps": 0.5})
        inst = Instance(
            papers={
                "a": {"sourced_paper_id": "a", "block": None, "title": "Alpha"},
                "b": {"sourced_paper_id": "b", "block": None, "title": "Alpha"},
                "c": {"sourced_paper_id": "c", "block": "None", "title": "Beta"},
            },
            cluster_seeds={"a": {"b": "require"}},
        )
        out = predictor.predict_one(inst).prediction
        assert {frozenset(g) for g in out.values()} == {frozenset({"a", "b"}), frozenset({"c"})}

    def test_timo_multiblock_seeded_accepts_file_backed_cluster_seeds(self, tmp_path):
        # Astra round-5 #5: Instance.cluster_seeds allows a JSON file path; multi-block TIMO must not crash.
        import json
        from s2apler.timo.interface import Instance, Predictor, PredictorConfig

        seed_file = tmp_path / "seeds.json"
        seed_file.write_text(json.dumps({"a": {"b": "require"}}), encoding="utf-8")

        predictor = Predictor.__new__(Predictor)
        predictor._config = PredictorConfig(n_jobs=1)
        predictor.clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        predictor.clusterer.set_params({"eps": 0.5})
        inst = Instance(
            papers={
                "a": {"sourced_paper_id": "a", "block": "x", "title": "Alpha"},
                "b": {"sourced_paper_id": "b", "block": "x", "title": "Alpha"},
                "c": {"sourced_paper_id": "c", "block": "y", "title": "Alpha"},
            },
            cluster_seeds=str(seed_file),
        )
        out = predictor.predict_one(inst).prediction
        assert {frozenset(g) for g in out.values()} == {frozenset({"a", "b"}), frozenset({"c"})}

    def test_two_large_conflicting_clusters_sharing_many_pdfs_are_not_cubic(self):
        # Astra round-6 #1: two large conflicting Sage clusters sharing 400 distinct pdf_hashes
        # used to rebuild the quadratic conflict mask 400 times (~14.5s).
        n_hashes = 400
        papers = {}
        pids = []
        labels = []
        for i in range(n_hashes):
            papers[f"a{i}"] = _paper(title="Study", source="Sage", source_id=f"sa_{i}", pdf_hash=f"h_{i}")
            papers[f"b{i}"] = _paper(title="Study", source="Sage", source_id=f"sb_{i}", pdf_hash=f"h_{i}")
            pids.extend([f"a{i}", f"b{i}"])
            labels.extend([0, 1])
        dataset = PDData(papers, name="cubic_pdf_clusters", mode="inference")
        t0 = time.perf_counter()
        joined = _join_clusters_by_ids(pids, labels, dataset, first_null_label=2, join_titled=True)
        elapsed = time.perf_counter() - t0
        assert len(set(joined)) == 2
        assert elapsed < 1.0, f"multi-PDF join between 2 large clusters took {elapsed:.2f}s"

    def test_null_title_pdf_attachment_enforces_publisher_conflict_safeguard(self):
        # Astra round-6 #2: null-title Sage record with distinct source_id sharing a pdf_hash
        # with a titled Sage record must not bypass publisher conflict safeguards; a non-conflicting
        # Grobid null-title record sharing the same pdf_hash still attaches.
        papers = {
            "a": _paper(title="Study", source="Sage", source_id="a", pdf_hash="h"),
            "b": _paper(title=None, source="Sage", source_id="b", pdf_hash="h"),
            "c": _paper(title=None, source="Grobid", pdf_hash="h"),
        }
        dataset = PDData(papers, name="null_title_pub_conflict", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        pred, _ = clusterer.predict({"b": ["a", "b", "c"]}, dataset)
        assert {frozenset(g) for g in pred.values()} == {frozenset({"a", "c"}), frozenset({"b"})}

    def test_fragmented_null_title_publisher_singletons_sharing_pdf_stay_fast(self):
        # Ensure null-title conflict checks on 600 fragmented Sage singletons use the batched path.
        n = 600
        papers = {
            f"n{i:04d}": _paper(title=None, source="Sage", source_id=f"sage_{i}", pdf_hash="shared_null_pdf")
            for i in range(n)
        }
        dataset = PDData(papers, name="null_frag_pub_pdf", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        t0 = time.perf_counter()
        pred, _ = clusterer.predict({"b": sorted(papers)}, dataset)
        elapsed = time.perf_counter() - t0
        assert len(pred) == n
        assert elapsed < 2.0, f"fragmented null-title PDF join took {elapsed:.2f}s for {n} records"

    def test_blocked_pdf_reattachment_does_not_undo_publisher_or_running_header_conflicts(self):
        # Astra round-7 #1: blocked-PDF reattachment must not reunite PDF records that have
        # allow_merge_distinct_ids=False conflicts or conflicting running headers on different PDFs.
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.1),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})

        papers_pub = {
            "a": _paper(source="Grobid", source_id="g1", allow_merge_distinct_ids=False, pdf_hash="h"),
            "b": _paper(source="Grobid", source_id="g2", allow_merge_distinct_ids=False, pdf_hash="h"),
            "c": _paper(source="Sage", source_id="s1", pdf_hash="h"),
        }
        ds_pub = PDData(papers_pub, name="reattach_strict_pdf", mode="inference")
        pred_pub, _ = clusterer.predict({"b": ["a", "b", "c"]}, ds_pub)
        assert not any({"a", "b"}.issubset(g) for g in pred_pub.values())

        papers_hdr = {
            "a1": _paper(
                title="First Completely Different Article",
                authors=[("Alice", "Smith")],
                doi="10.1234/shared",
                source="Sage",
                source_id="s1",
                pdf_hash="p1",
            ),
            "a2": _paper(
                title="Second Unrelated Manuscript Title",
                authors=[("Bob", "Jones")],
                doi="10.1234/shared",
                source="Crossref",
                source_id="c2",
                pdf_hash="p2",
            ),
            "h1": _paper(title="Proceedings Running Header", authors=[], source="Grobid", pdf_hash="p1"),
            "h2": _paper(title="Proceedings Running Header", authors=[], source="Grobid", pdf_hash="p2"),
        }
        ds_hdr = PDData(papers_hdr, name="reattach_running_headers", mode="inference")
        assert ds_hdr.has_post_cluster_conflict("h1", "h2")
        pred_hdr, _ = clusterer.predict({"b": ["a1", "a2", "h1", "h2"]}, ds_hdr)
        assert not any({"h1", "h2"}.issubset(g) for g in pred_hdr.values())

    def test_big_root_merging_compatible_small_pmid_roots_is_not_cubic(self):
        # Astra round-7 #2: 18*k null-title Grobid records (16*k sharing PMID 1, remaining k pairs
        # with distinct PMIDs) sharing one pdf_hash used to rebuild quadratic masks on every merge.
        k = 80
        papers = {}
        for i in range(16 * k):
            papers[f"big_{i}"] = _paper(title=None, source="Grobid", year=2020, pmid="1", pdf_hash="h")
        for i in range(k):
            papers[f"sm_{i}_0"] = _paper(title=None, source="Grobid", year=2020, pmid=f"pm_{i}", pdf_hash="h")
            papers[f"sm_{i}_1"] = _paper(title=None, source="Grobid", year=2020, pmid=f"pm_{i}", pdf_hash="h")
        dataset = PDData(papers, name="big_root_pmid_pdf", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        t0 = time.perf_counter()
        pred, _ = clusterer.predict({"b": list(papers)}, dataset)
        elapsed = time.perf_counter() - t0
        assert len(pred) == 1
        assert elapsed < 1.0, f"big-root PDF join took {elapsed:.2f}s for {18 * k} records"

    def test_null_title_uncorroborated_pmid_pdf_batch_uses_linear_memory(self):
        # Astra round-7 #3: 2,000 null-title Grobid records with identical year and distinct PMIDs
        # sharing one pdf_hash must not allocate a quadratic triangular conflict matrix (~78 MiB).
        import tracemalloc

        n = 2000
        papers = {
            f"p{i}": _paper(title=None, source="Grobid", year=2020, pmid=f"pm_{i}", pdf_hash="h") for i in range(n)
        }
        dataset = PDData(papers, name="null_pmid_linear_mem", mode="inference")
        pids = list(papers)
        tracemalloc.start()
        try:
            joined = _join_clusters_by_ids(pids, list(range(n)), dataset, first_null_label=0, join_titled=False)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(set(joined)) == 1
        assert peak < 15 * 1024 * 1024, f"null-title PDF join peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_null_title_pdf_attachment_does_not_split_explicit_must_links(self):
        # Astra round-8 #1: resolving must-links before optional pdf_hash joins prevents greedy
        # PDF attachment from pairing record 1 with Springer 0 and splitting must-linked (1, 2).
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.1),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        for mode in ("require", "ps0"):
            for n in (3, 9):
                papers = {
                    "0": _paper(title=None, source="Springer", source_id="s0", pdf_hash="h"),
                    "1": _paper(title=None, source="Grobid", pdf_hash="h"),
                    "2": _paper(title=None, source="Springer", source_id="s2", pdf_hash="h"),
                }
                for i in range(3, n):
                    papers[str(i)] = _paper(title=None, source="Grobid", pdf_hash="h")
                seeds = {"1": {"2": "require"}} if mode == "require" else None
                psup = {("1", "2"): 0.0} if mode == "ps0" else {}
                ds = PDData(papers, cluster_seeds=seeds, name=f"null_ml_{mode}_{n}", mode="inference")
                pred, _ = clusterer.predict({"b": list(papers)}, ds, partial_supervision=psup)
                groups = [set(g) for g in pred.values()]
                assert any({"1", "2"}.issubset(g) for g in groups)
                assert not any({"0", "2"}.issubset(g) for g in groups)

    def test_refinement_must_link_repair_does_not_restore_publisher_conflict(self):
        # Astra round-8 #2: propagating conflicts across must-link components ensures (1, 2)
        # must-link splits cleanly into {0} and {1, 2} instead of restoring prohibited {0, 1, 2}.
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.1),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        for mode in ("require", "ps0"):
            papers = {
                "0": _paper(title="Sample", source="Springer", source_id="s0", pdf_hash="h"),
                "1": _paper(title="Sample", source="Grobid", pdf_hash="h"),
                "2": _paper(title="Sample", source="Springer", source_id="s2", pdf_hash="h"),
            }
            seeds = {"1": {"2": "require"}} if mode == "require" else None
            psup = {("1", "2"): 0.0} if mode == "ps0" else {}
            ds = PDData(papers, cluster_seeds=seeds, name=f"ref_ml_{mode}", mode="inference")
            pred, _ = clusterer.predict({"b": ["0", "1", "2"]}, ds, partial_supervision=psup)
            assert {frozenset(g) for g in pred.values()} == {frozenset({"0"}), frozenset({"1", "2"})}

    def test_null_title_pdf_join_with_two_publishers_and_many_grobids_uses_linear_memory(self):
        # Astra round-8 #3: 2 conflicting Springer + 1,998 inert Grobid null-title records sharing
        # one PDF must not materialize a full 2,000x2,000 triangular conflict matrix (~78 MiB).
        import tracemalloc

        n = 2000
        papers = {
            "0": _paper(title=None, source="Springer", source_id="s0", pdf_hash="h"),
            "1": _paper(title=None, source="Springer", source_id="s1", pdf_hash="h"),
        }
        for i in range(2, n):
            papers[str(i)] = _paper(title=None, source="Grobid", pdf_hash="h")
        ds = PDData(papers, name="null_sparse_pub_mem", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        tracemalloc.start()
        try:
            pred, _ = clusterer.predict({"b": list(papers)}, ds)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(pred) == 2
        assert peak < 5 * 1024 * 1024, f"sparse-publisher null-title join peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_batched_pdf_join_attaches_compatible_active_nulls_to_inert_titled_anchor(self):
        # Astra round-9 #1: 1 inert titled Grobid + 8 URI-linked null-title Springer sharing a PDF
        # must merge into 1 cluster, while 9 conflicting Springers must not bridge through the anchor.
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})

        papers_compat = {
            "t": _paper(title="Alpha Study", source="Grobid", pdf_hash="h", source_uris=["https://x.org/1"])
        }
        for i in range(8):
            papers_compat[f"s{i}"] = _paper(
                title=None, source="Springer", source_id=f"id_{i}", pdf_hash="h", source_uris=["https://x.org/1"]
            )
        ds_compat = PDData(papers_compat, name="inert_titled_compat", mode="inference")
        pred_compat, _ = clusterer.predict({"b": list(papers_compat)}, ds_compat)
        assert len(pred_compat) == 1

        papers_conflict = {"t": _paper(title="Alpha Study", source="Grobid", pdf_hash="h")}
        for i in range(9):
            papers_conflict[f"s{i}"] = _paper(title=None, source="Springer", source_id=f"id_{i}", pdf_hash="h")
        ds_conflict = PDData(papers_conflict, name="inert_titled_conflict", mode="inference")
        pred_conflict, _ = clusterer.predict({"b": list(papers_conflict)}, ds_conflict)
        assert len(pred_conflict) == 9

    def test_streaming_pdf_join_with_shared_long_abstracts_uses_linear_memory(self):
        # Astra round-9 #2: 2,000 null-title Springer papers with distinct source IDs and 30-word
        # overlapping abstracts must not materialize a quadratic ~108 MiB abstract match matrix.
        import tracemalloc

        common = " ".join(f"commonword{w:02d}" for w in range(30))
        n = 2000
        papers = {
            f"s{i}": _paper(
                title=None,
                source="Springer",
                source_id=f"id_{i}",
                pdf_hash="h",
                abstract=f"unique{i:04d} {common}",
            )
            for i in range(n)
        }
        ds = PDData(papers, name="streaming_abs_mem", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        tracemalloc.start()
        try:
            pred, _ = clusterer.predict({"b": list(papers)}, ds)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(pred) == 1
        assert peak < 25 * 1024 * 1024, f"streaming shared-abstract join peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_explicit_must_link_takes_precedence_over_pdf_join_with_disallow(self):
        # Astra round-9 #3: a-b share PDF, b-c must-linked, a-c disallowed -> {a}, {b, c} for both
        # titled and untitled c, via cluster_seeds or partial_supervision.
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        for c_title in ("Charlie", None):
            for mode in ("seeds", "ps"):
                papers = {
                    "a": _paper(title="Alpha", pdf_hash="h"),
                    "b": _paper(title="Beta", pdf_hash="h"),
                    "c": _paper(title=c_title, pdf_hash=None),
                }
                seeds = {"b": {"c": "require"}, "a": {"c": "disallow"}} if mode == "seeds" else None
                psup: dict[tuple[str, str], int | float] = (
                    {("b", "c"): 0.0, ("a", "c"): LARGE_DISTANCE} if mode == "ps" else {}
                )
                ds = PDData(papers, cluster_seeds=seeds, name=f"ml_vs_pdf_{c_title}_{mode}", mode="inference")
                pred, _ = clusterer.predict({"b": ["a", "b", "c"]}, ds, partial_supervision=psup)
                assert {frozenset(g) for g in pred.values()} == {frozenset({"a"}), frozenset({"b", "c"})}

    def test_titleless_paper_preserves_transitive_must_links_between_titled_papers(self):
        # Astra round-10 #1: a(titled) - b(titleless) - c(titled) with explicit must-links must
        # merge all three even during the null-title attachment pass.
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        for mode in ("both_ps0", "req_and_ps0"):
            papers = {"a": _paper(title="Alpha"), "b": _paper(title=None), "c": _paper(title="Charlie")}
            seeds = {"a": {"b": "require"}} if mode == "req_and_ps0" else None
            psup: dict[tuple[str, str], int | float] = (
                {("a", "b"): 0.0, ("b", "c"): 0.0} if mode == "both_ps0" else {("b", "c"): 0.0}
            )
            ds = PDData(papers, cluster_seeds=seeds, name=f"trans_ml_{mode}", mode="inference")
            pred, _ = clusterer.predict({"b": ["a", "b", "c"]}, ds, partial_supervision=psup)
            assert {frozenset(g) for g in pred.values()} == {frozenset({"a", "b", "c"})}

    def test_cannot_link_propagation_between_large_require_components_uses_linear_memory(self):
        # Astra round-10 #2: two 512-paper titleless require components with 1 disallow edge must
        # stay compact at component granularity instead of materializing 262k paper pairs (~50 MiB).
        import tracemalloc

        total = 1024
        half = total // 2
        papers = {f"p{i}": _paper(title=None) for i in range(total)}
        seeds = {
            "p0": {f"p{i}": "require" for i in range(1, half)} | {f"p{half}": "disallow"},
            f"p{half}": {f"p{i}": "require" for i in range(half + 1, total)},
        }
        ds = PDData(papers, cluster_seeds=seeds, name="compact_cannot_comp", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        tracemalloc.start()
        try:
            pred, _ = clusterer.predict({"b": list(papers)}, ds)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(pred) == 2
        assert peak < 5 * 1024 * 1024, f"component cannot-link propagation peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_skewed_large_pmid_root_plus_singletons_on_shared_pdf_uses_linear_memory(self):
        # Astra round-10 #3: 1,024 titleless Sage records sharing one PMID plus 128 singletons on
        # one PDF must not expand the 1,024-paper intra-root triangle (~27 MiB).
        import tracemalloc

        big_n, small_n = 1024, 128
        papers = {}
        for i in range(big_n):
            papers[f"b{i}"] = _paper(title=None, source="Sage", source_id=f"sb_{i}", pmid="1", pdf_hash="h")
        for i in range(small_n):
            papers[f"s{i}"] = _paper(title=None, source="Sage", source_id=f"ss_{i}", pdf_hash="h")
        ds = PDData(papers, name="skewed_pmid_pdf_mem", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        tracemalloc.start()
        try:
            pred, _ = clusterer.predict({"b": list(papers)}, ds)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(pred) == 1 + small_n
        assert peak < 6 * 1024 * 1024, f"skewed PDF join peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_titleless_must_link_does_not_restore_prohibited_publisher_conflict(self):
        # Astra round-11 #1: titled Springer a + titled Grobid b sharing PDF h + titleless Springer c
        # must-linked to b must separate into {a} and {b, c} rather than merging {a, b, c}.
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        for mode in ("require", "ps0"):
            papers = {
                "a": _paper(source="Springer", source_id="A", pdf_hash="h"),
                "b": _paper(source="Grobid", pdf_hash="h"),
                "c": _paper(title=None, source="Springer", source_id="C", pdf_hash=None),
            }
            seeds = {"b": {"c": "require"}} if mode == "require" else None
            psup: dict[tuple[str, str], int | float] = {("b", "c"): 0.0} if mode == "ps0" else {}
            ds = PDData(papers, cluster_seeds=seeds, name=f"null_ml_pub_{mode}", mode="inference")
            assert ds.has_post_cluster_conflict("a", "c")
            pred, _ = clusterer.predict({"b": ["a", "b", "c"]}, ds, partial_supervision=psup)
            assert {frozenset(g) for g in pred.values()} == {frozenset({"a"}), frozenset({"b", "c"})}

    def test_many_titleless_require_groups_with_one_ps0_pair_uses_linear_memory(self):
        # Astra round-11 #2: 1,024 independent titleless require groups plus 1 zero-distance
        # supervision pair must not enumerate O(N^2) pairs between require groups (~80 MiB).
        import tracemalloc

        n_groups = 1024
        papers = {}
        seeds = {}
        for i in range(n_groups):
            papers[f"g{i}_0"] = _paper(title=None)
            papers[f"g{i}_1"] = _paper(title=None)
            seeds[f"g{i}_0"] = {f"g{i}_1": "require"}
        papers["x0"] = _paper(title=None)
        papers["x1"] = _paper(title=None)
        ds = PDData(papers, cluster_seeds=seeds, name="many_req_one_ps0", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        tracemalloc.start()
        try:
            pred, _ = clusterer.predict({"b": list(papers)}, ds, partial_supervision={("x0", "x1"): 0.0})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(pred) == n_groups + 1
        assert peak < 4 * 1024 * 1024, f"many-require-group prediction peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_unrelated_titleless_paper_does_not_reenable_disabled_require_seeds(self):
        # Astra round-11 #3: when use_default_constraints_as_supervision=False, adding an unrelated
        # titleless paper must not cause the null-title pass to apply disabled require seeds.
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=False,
        )
        clusterer.set_params({"eps": 0.5})
        for with_null in (False, True):
            papers = {"a": _paper(title="Alpha"), "b": _paper(title="Beta"), "c": _paper(title="Charlie")}
            if with_null:
                papers["x"] = _paper(title=None)
            ds = PDData(
                papers, cluster_seeds={"a": {"b": "require"}}, name=f"disabled_req_{with_null}", mode="inference"
            )
            pred, _ = clusterer.predict({"b": list(papers)}, ds)
            assert {frozenset(g) for g in pred.values()} == {frozenset({k}) for k in papers}

    def test_zero_distance_supervision_respects_singleton_and_cross_block_require_seeds(self):
        # Astra round-12 #1: a titled paper inheriting a require seed via ps=0 must stay separate
        # from a titled paper carrying a singleton or cross-block require seed on the same PDF.
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})

        papers_single = {
            "a": _paper(source="Grobid", pdf_hash="h"),
            "b": _paper(source="Grobid", pdf_hash="h"),
            "x": _paper(title=None),
            "y": _paper(title=None),
        }
        ds_single = PDData(
            papers_single,
            cluster_seeds={"x": {"y": "require"}, "b": {"b": "require"}},
            name="singleton_req_ps0",
            mode="inference",
        )
        pred_single, _ = clusterer.predict(
            {"blk": ["a", "b", "x", "y"]}, ds_single, partial_supervision={("a", "x"): 0.0}
        )
        assert {frozenset(g) for g in pred_single.values()} == {frozenset({"a", "x", "y"}), frozenset({"b"})}

        papers_cross = {
            "a": _paper(source="Grobid", pdf_hash="h"),
            "b": _paper(source="Grobid", pdf_hash="h"),
            "x": _paper(title=None),
            "y": _paper(title=None),
            "c": _paper(title="Other Block", source="Grobid"),
        }
        ds_cross = PDData(
            papers_cross,
            cluster_seeds={"x": {"y": "require"}, "b": {"c": "require"}},
            name="cross_block_req_ps0",
            mode="inference",
        )
        pred_cross, _ = clusterer.predict(
            {"blk1": ["a", "b", "x", "y"], "blk2": ["c"]}, ds_cross, partial_supervision={("a", "x"): 0.0}
        )
        assert {frozenset(g) for g in pred_cross.values()} == {
            frozenset({"a", "x", "y"}),
            frozenset({"b"}),
            frozenset({"c"}),
        }

    def test_conflicting_titleless_members_of_separate_must_link_components_stay_apart(self):
        # Astra round-12 #2: two titled Grobid records sharing PDF h (or low model distance), each
        # must-linked to a conflicting titleless Springer record, must stay {a, x} and {b, y}.
        for mode in ("ps0_pdf", "req_dont_merge_false", "ps0_classifier", "multi_titled_mixed"):
            clusterer = Clusterer(
                FeaturizationInfo(),
                _ConstantClassifier(0.1 if mode == "ps0_classifier" else 0.9),
                n_jobs=1,
                use_default_constraints_as_supervision=True,
                dont_merge_cluster_seeds=(mode != "req_dont_merge_false"),
            )
            clusterer.set_params({"eps": 0.5})
            pdf = None if mode == "ps0_classifier" else "h"
            papers = {
                "a": _paper(source="Grobid", pdf_hash=pdf),
                "b": _paper(source="Grobid", pdf_hash=pdf),
                "x": _paper(title=None, source="Springer", source_id="X"),
                "y": _paper(title=None, source="Springer", source_id="Y"),
            }
            seeds = None
            psup: dict[tuple[str, str], int | float] = {("a", "x"): 0.0, ("b", "y"): 0.0}
            expected = {frozenset({"a", "x"}), frozenset({"b", "y"})}
            if mode == "req_dont_merge_false":
                seeds = {"a": {"x": "require"}, "b": {"y": "require"}}
                psup = {}
            elif mode == "multi_titled_mixed":
                papers["c"] = _paper(source="Grobid", pdf_hash="h")
                papers["d"] = _paper(source="Grobid", pdf_hash="h")
                psup = {("a", "x"): 0.0, ("c", "x"): 0.0, ("b", "y"): 0.0, ("d", "y"): 0.0}
                expected = {frozenset({"a", "c", "x"}), frozenset({"b", "d", "y"})}
            ds = PDData(papers, cluster_seeds=seeds, name=f"mixed_null_conflict_{mode}", mode="inference")
            assert ds.has_post_cluster_conflict("x", "y")
            pred, _ = clusterer.predict({"blk": list(papers)}, ds, partial_supervision=psup)
            assert {frozenset(g) for g in pred.values()} == expected

    def test_many_mixed_title_springer_require_groups_avoid_quadratic_conflict_sets(self):
        # Astra round-12 #3: 1,280 mixed titled+titleless Springer require pairs must not materialize
        # O(N^2) component conflict adjacency sets (~160 MiB / ~13s).
        import time
        import tracemalloc

        n = 1280
        a = [f"a{i}" for i in range(n)]
        b = [f"b{i}" for i in range(n)]
        papers = {
            pid: _paper(title="Editorial" if pid.startswith("a") else None, source="Springer", source_id=pid)
            for pid in a + b
        }
        seeds = {x: {y: "require"} for x, y in zip(a, b)}
        ds = PDData(papers, cluster_seeds=seeds, name="many_mixed_springer_req", mode="inference")
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        clusterer.set_params({"eps": 0.5})
        blocks = ds.get_blocks()
        bkey = next(k for k in blocks if k is not None)
        dists = {bkey: np.full(n * (n - 1) // 2, 10000.0, dtype=np.float16)}

        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            pred, _ = clusterer.predict(blocks, ds, dists=dists)
            dt = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert {frozenset(g) for g in pred.values()} == {frozenset({x, y}) for x, y in zip(a, b)}
        assert peak < 25 * 1024 * 1024, f"mixed require groups peaked at {peak / (1024 * 1024):.1f} MiB"
        assert dt < 5.0, f"mixed require groups took {dt:.2f}s"

    def test_large_average_linkage_groups_do_not_dilute_distinct_require_or_disallow_seeds(self):
        # Astra round-13 #1: a single LARGE_DISTANCE=10000 pair between two 160-paper cohesive groups
        # dilutes below eps=0.5 under average linkage (10000 / 25600 = 0.39); refinement must enforce
        # hard seed separation and preserve required titleless attachments.
        n = 160
        papers_req = {f"{k}{i}": _paper(doi="10.1000/" + k) for k in "ab" for i in range(n)}
        papers_req.update(x=_paper(title=None), y=_paper(title=None))
        ds_req = PDData(
            papers_req,
            name="diluted_require",
            mode="inference",
            cluster_seeds={"a0": {"x": "require"}, "b0": {"y": "require"}},
        )
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        pred_req, _ = clusterer.predict(ds_req.get_blocks(), ds_req)
        assert sorted(len(g) for g in pred_req.values()) == [n + 1, n + 1]

        papers_dis = {f"{k}{i}": _paper(doi="10.1000/" + k) for k in "ab" for i in range(n)}
        ds_dis = PDData(
            papers_dis,
            name="diluted_disallow",
            mode="inference",
            cluster_seeds={"a0": {"b0": "disallow"}},
        )
        pred_dis, _ = clusterer.predict(ds_dis.get_blocks(), ds_dis)
        assert sorted(len(g) for g in pred_dis.values()) == [n, n]

    def test_single_multi_titled_component_keeps_conflict_projection_vectorized(self):
        # Astra round-13 #2: adding one multi-titled component must not degrade 800 single-titled
        # mixed components from vectorized projection (~0.5s) to per-pair Python loops (~5s).
        import time

        n = 800
        papers = {f"a{i}": _paper(source="Grobid", pdf_hash="h") for i in range(n)}
        papers.update({f"x{i}": _paper(title=None, source="Springer", source_id=str(i)) for i in range(n)})
        papers["z"] = _paper(source="Grobid", pdf_hash="h")
        seeds = {f"a{i}": {f"x{i}": "require"} for i in range(n)}
        seeds["a0"]["z"] = "require"
        ds = PDData(papers, cluster_seeds=seeds, name="multi_titled_proj_perf", mode="inference")
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1, dont_merge_cluster_seeds=False)
        clusterer.set_params({"eps": 0.5})
        t0 = time.perf_counter()
        pred, _ = clusterer.predict(ds.get_blocks(), ds)
        dt = time.perf_counter() - t0
        assert len(pred) == n
        assert dt < 3.0, f"multi-titled conflict projection took {dt:.2f}s"

    def test_titled_conflict_screening_uses_bounded_memory_on_large_shared_pdf_cluster(self):
        # Astra round-13 #3: screening a 2,048-paper cluster with 2 Springer records and 2,046 Grobid
        # records sharing long abstracts must stay bounded (~7 MiB) instead of materializing full
        # triangle indices and abstract arrays (~229 MiB).
        import tracemalloc

        n = 2048
        papers = {
            str(i): _paper(
                title="Editorial",
                source="Springer" if i < 2 else "Grobid",
                source_id=str(i),
                abstract=f"token{i} " + " ".join(f"word{j}" for j in range(40)) + f" token{i}",
                pdf_hash="h",
            )
            for i in range(n)
        }
        ds = PDData(papers, name="titled_screen_bounded_mem", mode="inference")
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        tracemalloc.start()
        try:
            pred, _ = clusterer.predict(ds.get_blocks(), ds)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(pred) == 1
        assert peak < 20 * 1024 * 1024, f"titled conflict screening peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_dense_work_id_conflict_propagation_chunks_offsets_without_spike(self):
        # Astra round-14 #1: a dense conflicting cluster with two records sharing a PMID must chunk
        # group-conflict construction rather than expanding all O(n^2) offsets in one allocation.
        import tracemalloc

        n = 1500
        papers = {
            str(i): _paper(source="Springer", source_id=str(i), pdf_hash="h", pmid="123" if i < 2 else None)
            for i in range(n)
        }
        ds = PDData(papers, name="dense_workid_prop_mem", mode="inference")
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        tracemalloc.start()
        try:
            pred, _ = clusterer.predict(ds.get_blocks(), ds)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(pred) == n - 1
        assert peak < 40 * 1024 * 1024, f"dense work-ID conflict propagation peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_disallowed_bystanders_do_not_defeat_explicit_must_links(self):
        # Astra round-14 #2: disallow(a, d) between DOI bystanders must not defeat require(b, c)
        # or an explicit zero-distance titleless bridge b - x - c.
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})

        papers_req = {
            k: _paper(doi="10.1000/one" if k < "c" else "10.1000/two", source="Springer", source_id=k) for k in "abcd"
        }
        ds_req = PDData(
            papers_req,
            name="bystander_require",
            mode="inference",
            cluster_seeds={"b": {"c": "require"}, "a": {"d": "disallow"}},
        )
        pred_req = {frozenset(g) for g in clusterer.predict(ds_req.get_blocks(), ds_req)[0].values()}
        assert any({"b", "c"}.issubset(g) for g in pred_req)
        assert not any({"a", "d"}.issubset(g) for g in pred_req)

        papers_null = {
            k: _paper(doi="10.1000/one" if k < "c" else "10.1000/two", source="Springer", source_id=k) for k in "abcd"
        }
        papers_null["x"] = _paper(title=None)
        ds_null = PDData(
            papers_null,
            name="bystander_null_bridge",
            mode="inference",
            cluster_seeds={"a": {"d": "disallow"}},
        )
        pred_null = {
            frozenset(g)
            for g in clusterer.predict(
                ds_null.get_blocks(), ds_null, partial_supervision={("b", "x"): 0.0, ("x", "c"): 0.0}
            )[0].values()
        }
        assert any({"b", "x", "c"}.issubset(g) for g in pred_null)
        assert not any({"a", "d"}.issubset(g) for g in pred_null)

    def test_single_linkage_refinement_respects_hard_disallow_seed(self):
        # Astra round-14 #3: single linkage chains through a shared-DOI intermediate record even at
        # arbitrary pairwise separation; conflict refinement must enforce disallow(a, c).
        ds = PDData(
            {k: _paper(doi="10.1000/test") for k in "abc"},
            name="single_linkage_disallow",
            mode="inference",
            cluster_seeds={"a": {"c": "disallow"}},
        )
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        clusterer.cluster_model.linkage = "single"
        pred = {frozenset(g) for g in clusterer.predict(ds.get_blocks(), ds)[0].values()}
        assert len(pred) == 2
        assert not any({"a", "c"}.issubset(g) for g in pred)

    def test_bidirectional_partial_supervision_respects_block_order_precedence(self):
        # Astra round-15 #1: when both (a, b) and (b, a) appear in partial_supervision, block-order
        # precedence (matching _supervision_by_block / test_distance_matrices) must win in post-processing too.
        ds = PDData({k: _paper(title="Sample Title") for k in "ab"}, name="bidir_ps_prec", mode="inference")
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})

        pred_same, _ = clusterer.predict(
            ds.get_blocks(), ds, partial_supervision={("a", "b"): 0.0, ("b", "a"): 10000.0}
        )
        assert {frozenset(g) for g in pred_same.values()} == {frozenset({"a", "b"})}

        pred_diff, _ = clusterer.predict(ds.get_blocks(), ds, partial_supervision={("a", "b"): 0.9, ("b", "a"): 0.0})
        assert {frozenset(g) for g in pred_diff.values()} == {frozenset({"a"}), frozenset({"b"})}

    def test_large_shared_abstract_prefix_bucket_in_refinement_chunks_offsets(self):
        # Astra round-15 #2: a 1,500-paper shared-abstract bucket inside a conflicting cluster must
        # chunk offset construction rather than allocating unchunked triu_indices (~134 MiB at 2048).
        import tracemalloc

        n = 1500
        shared_abs = " ".join(f"word{j}" for j in range(50))
        papers = {
            str(i): _paper(
                title="Editorial",
                source="Springer",
                source_id=str(i),
                pdf_hash="h",
                abstract=shared_abs if i else None,
            )
            for i in range(n)
        }
        ds = PDData(papers, name="abs_bucket_chunked_mem", mode="inference")
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        tracemalloc.start()
        try:
            pred, _ = clusterer.predict(ds.get_blocks(), ds)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(pred) == 2
        assert peak < 30 * 1024 * 1024, f"shared-abstract refinement peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_weighted_linkage_refinement_respects_hard_disallow_seed(self):
        # Astra round-15 #3: weighted linkage repeatedly halves pairwise penalties on sequential merges
        # (2^30 dilution); refinement must fall back to non-dilutable average linkage.
        from itertools import combinations
        from s2apler.model import FastCluster

        ids = [f"{i:02d}" for i in range(32)]
        ds = PDData(
            {pid: _paper(title="Sample Title") for pid in ids},
            name="weighted_linkage_disallow",
            mode="inference",
            cluster_seeds={"00": {"31": "disallow"}},
        )
        psup: dict[tuple[str, str], int | float] = {
            (a, b): int(b) / 100.0 for a, b in combinations(ids, 2) if (a, b) != ("00", "31")
        }
        clusterer = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.9),
            cluster_model=FastCluster(linkage="weighted"),
            n_jobs=1,
        )
        clusterer.set_params({"eps": 0.5})
        pred, _ = clusterer.predict(ds.get_blocks(), ds, partial_supervision=psup)
        assert sorted(len(g) for g in pred.values()) == [1, 31]
        assert not any({"00", "31"}.issubset(g) for g in pred.values())

    def test_predict_incremental_ignores_missing_seed_endpoint_when_building_conflict_index(self):
        # Astra round-16 #1 & round-17 #3: a single-block TIMO / predict_incremental call with a
        # require seed referencing an absent paper ID must not crash (with or without unassigned
        # papers) and must not emit the absent ID in predictions.
        from s2apler.timo.interface import Instance, Predictor, PredictorConfig

        pr = object.__new__(Predictor)
        pr._config = PredictorConfig()
        pr.clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)

        res_single = pr.predict_one(
            Instance(
                papers={"a": {"sourced_paper_id": "a", "block": "a", "title": "Title"}},
                cluster_seeds={"a": {"missing": "require"}},
            )
        )
        assert {frozenset(m) for m in res_single.prediction.values()} == {frozenset({"a"})}

        res_unassigned = pr.predict_one(
            Instance(
                papers={
                    k: {"sourced_paper_id": k, "block": "b", "title": "Title", "doi": "10.1234/test"} for k in "ab"
                },
                cluster_seeds={"a": {"missing": "require"}},
            )
        )
        assert {frozenset(m) for m in res_unassigned.prediction.values()} == {frozenset({"a", "b"})}

        res_all_missing = pr.predict_one(
            Instance(
                papers={
                    k: {"sourced_paper_id": k, "block": "b", "title": "Title", "doi": "10.1234/test"} for k in "ab"
                },
                cluster_seeds={"missing1": {"missing2": "require"}},
            )
        )
        assert {frozenset(m) for m in res_all_missing.prediction.values()} == {frozenset({"a", "b"})}

    def test_titled_cannot_link_cartesian_propagation_chunks_offsets(self):
        # Astra round-16 #2: two large titled require components separated by a disallow edge must
        # chunk Cartesian-product offset writes rather than tripling peak memory (60 MiB at n=2048).
        import tracemalloc
        from s2apler.consts import LARGE_DISTANCE

        n = 2048
        ids = [f"p{i:04d}" for i in range(n)]
        a, b = ids[: n // 2], ids[n // 2 :]
        seeds = {
            a[0]: dict.fromkeys(a[1:], "require") | {b[0]: "disallow"},
            b[0]: dict.fromkeys(b[1:], "require"),
        }
        ds = PDData(
            {pid: _paper(title="Sample Title") for pid in ids},
            cluster_seeds=seeds,
            name="chunked_cross_cannot_mem",
            mode="inference",
        )
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        x, y = np.triu_indices(n, 1)
        dists = ((x < n // 2) != (y < n // 2)).astype(np.float16)
        del x, y
        dists[n // 2 - 1] = LARGE_DISTANCE
        tracemalloc.start()
        try:
            pred, _ = clusterer.predict({"b": ids}, ds, dists={"b": dists})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(pred) == 2
        assert peak < 35 * 1024 * 1024, f"titled cannot-link propagation peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_string_and_malformed_years_do_not_crash_conflict_screening(self):
        # Astra round-16 #3 & round-17 #2: direct PDData callers may supply numeric string,
        # non-finite float, or malformed year values.
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        for raw_year in ("2020", " 2020 ", 2020.0, float("inf"), float("-inf"), float("nan"), "unknown", True, None):
            ds = PDData(
                {k: dict(title="Sample Title", authors=[], block="b", year=raw_year, doi="10.1234/test") for k in "ab"},
                name="raw_year_variants",
                mode="inference",
            )
            pred, _ = clusterer.predict(ds.get_blocks(), ds)
            assert {frozenset(g) for g in pred.values()} == {frozenset({"a", "b"})}

    def test_incremental_publisher_screening_stays_linear_with_shared_uri_evidence(self):
        # Astra round-17 #1: 2,000 publisher records sharing a source_uri in predict_incremental
        # must short-circuit via common evidence in O(N) instead of O(N^2) conflict scans (~4.4s).
        import time

        n = 2000
        for with_grobid_seed in (False, True):
            papers: dict[str, dict] = {}
            if with_grobid_seed:
                papers["seed"] = _paper(title="Editorial", source="Grobid", pdf_hash="h")
                seeds = {"seed": {"0": "require"}}
                count = n - 1
            else:
                seeds = {"0": {"1": "require"}}
                count = n
            for i in range(count):
                papers[str(i)] = _paper(
                    title="Editorial",
                    source="UChicago",
                    source_id=str(i),
                    source_uris=["https://journal.org/editorial"],
                    pdf_hash="h" if with_grobid_seed else None,
                )
            ds = PDData(papers, name=f"inc_uri_linear_{with_grobid_seed}", mode="inference", cluster_seeds=seeds)
            clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
            clusterer.set_params({"eps": 0.5})
            t0 = time.perf_counter()
            out = clusterer.predict_incremental(list(ds.papers), ds)
            dt = time.perf_counter() - t0
            assert len(out) == 1 and len(next(iter(out.values()))) == n
            assert dt < 1.0, f"incremental shared-URI screening took {dt:.2f}s (grobid_seed={with_grobid_seed})"

    def test_incremental_publisher_screening_stays_linear_for_adjacent_reprints_and_shared_abstracts(self):
        # Astra round-18 #1: short-title reprints with alternating adjacent years (gap < 3) and
        # differing-prefix long shared abstracts must stay O(N) via _PubReprintSummary / _AbsWordsSummary,
        # while a year gap >= 3 still separates.
        import time

        n = 1500
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})

        papers_rep = {
            str(i): _paper(
                title="Editorial",
                authors=[("A", "Smith")],
                source="UChicago",
                source_id=str(i),
                pdf_hash="h",
                year=2020 + (i % 2),
            )
            for i in range(n)
        }
        ds_rep = PDData(papers_rep, name="inc_reprint_adj", mode="inference", cluster_seeds={"0": {"1": "require"}})
        t0 = time.perf_counter()
        out_rep = clusterer.predict_incremental(list(ds_rep.papers), ds_rep)
        dt_rep = time.perf_counter() - t0
        assert len(out_rep) == 1 and len(next(iter(out_rep.values()))) == n
        assert dt_rep < 1.0, f"incremental adjacent-year reprint screening took {dt_rep:.2f}s"

        papers_gap3 = {
            "0": _paper(
                title="Editorial", authors=[("A", "Smith")], source="UChicago", source_id="0", pdf_hash="h", year=2020
            ),
            "1": _paper(
                title="Editorial", authors=[("A", "Smith")], source="UChicago", source_id="1", pdf_hash="h", year=2021
            ),
            "2": _paper(
                title="Editorial", authors=[("A", "Smith")], source="UChicago", source_id="2", pdf_hash="h", year=2023
            ),
        }
        ds_gap3 = PDData(papers_gap3, name="inc_reprint_gap3", mode="inference", cluster_seeds={"0": {"1": "require"}})
        out_gap3 = clusterer.predict_incremental(list(ds_gap3.papers), ds_gap3)
        assert {frozenset(v) for v in out_gap3.values()} == {frozenset({"0", "1"}), frozenset({"2"})}

        shared_body = " ".join(f"word{j}" for j in range(50))
        papers_abs = {
            str(i): _paper(
                title="Editorial",
                source="UChicago",
                source_id=str(i),
                pdf_hash="h",
                abstract=f"issue{i} {shared_body}",
            )
            for i in range(1000)
        }
        ds_abs = PDData(papers_abs, name="inc_diff_prefix_abs", mode="inference", cluster_seeds={"0": {"1": "require"}})
        t1 = time.perf_counter()
        out_abs = clusterer.predict_incremental(list(ds_abs.papers), ds_abs)
        dt_abs = time.perf_counter() - t1
        assert len(out_abs) == 1 and len(next(iter(out_abs.values()))) == 1000
        assert dt_abs < 1.0, f"incremental differing-prefix abstract screening took {dt_abs:.2f}s"

    def test_incremental_bucket_evidence_survives_evidence_less_grobid_seed(self):
        # Astra round-19 #1: a Grobid seed lacking an abstract or URI must not disable per-bucket
        # abstract/URI exemption for publisher records in predict_incremental (would regress to O(N^2)).
        import time
        from unittest.mock import patch

        shared_body = " ".join(f"word{j}" for j in range(50))
        papers = {
            "seed": _paper(title="Editorial", source="Grobid", pdf_hash="h"),
            **{
                f"u{i}": _paper(
                    title="Editorial",
                    source="UChicago",
                    source_id=str(i),
                    pdf_hash="h",
                    abstract=f"issue{i} {shared_body}",
                )
                for i in range(999)
            },
        }
        ds = PDData(
            papers,
            name="inc_grobid_seed_bucket_ev",
            mode="inference",
            cluster_seeds={"seed": {"u0": "require"}},
        )
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})

        orig_conflict = ds.has_post_cluster_conflict
        calls = 0

        def counting_conflict(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_conflict(*args, **kwargs)

        t0 = time.perf_counter()
        with patch.object(ds, "has_post_cluster_conflict", side_effect=counting_conflict):
            out = clusterer.predict_incremental(list(ds.papers), ds)
        dt = time.perf_counter() - t0
        assert len(out) == 1 and len(next(iter(out.values()))) == 1000
        assert calls == 0, f"expected 0 scalar conflict calls with per-bucket abstract evidence, got {calls}"
        assert dt < 1.0, f"incremental screening with Grobid seed took {dt:.2f}s"

        papers_split = {
            "seed": _paper(title="Editorial", source="Grobid", pdf_hash="h"),
            "u0": _paper(
                title="Editorial",
                source="UChicago",
                source_id="0",
                pdf_hash="h",
                abstract=f"alpha {shared_body}",
            ),
            "u1": _paper(
                title="Editorial",
                source="UChicago",
                source_id="1",
                pdf_hash="h",
                abstract=" ".join(f"other{j}" for j in range(50)),
            ),
        }
        ds_split = PDData(
            papers_split,
            name="inc_grobid_seed_disjoint_abs",
            mode="inference",
            cluster_seeds={"seed": {"u0": "require"}},
        )
        out_split = clusterer.predict_incremental(list(ds_split.papers), ds_split)
        assert {frozenset(v) for v in out_split.values()} == {frozenset({"seed", "u0"}), frozenset({"u1"})}

    def test_default_constraints_disabled_and_partial_supervision_override_in_must_link_context(self):
        # Astra round-19 #2: use_default_constraints_as_supervision=False must ignore cluster seeds in
        # _build_must_link_context, and explicit partial_supervision < LARGE_DISTANCE must override
        # cluster_seeds_disallow consistently across clustering, refinement, and ID joins.
        def _three_papers():
            return {
                k: _paper(title="Quantum Field Theory", authors=[("Alice", "Smith")], year=2020, source="Grobid")
                for k in ("a", "b", "c")
            }

        ps = {("a", "b"): 0.0, ("a", "c"): 0.05, ("b", "c"): 0.05}
        c_false = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.05),
            n_jobs=1,
            use_default_constraints_as_supervision=False,
        )
        c_false.set_params({"eps": 0.5})

        ds_dis = PDData(_three_papers(), name="no_def_dis", mode="inference", cluster_seeds={"a": {"c": "disallow"}})
        out_dis, _ = c_false.predict({"b": ["a", "b", "c"]}, ds_dis, partial_supervision=ps)
        assert {frozenset(v) for v in out_dis.values()} == {frozenset({"a", "b", "c"})}

        ds_req = PDData(
            _three_papers(),
            name="no_def_req",
            mode="inference",
            cluster_seeds={"a": {"a": "require"}, "c": {"c": "require"}},
        )
        out_req, _ = c_false.predict({"b": ["a", "b", "c"]}, ds_req, partial_supervision=ps)
        assert {frozenset(v) for v in out_req.values()} == {frozenset({"a", "b", "c"})}

        c_true = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.05),
            n_jobs=1,
            use_default_constraints_as_supervision=True,
        )
        c_true.set_params({"eps": 0.5})

        ds_ovr = PDData(_three_papers(), name="ps_ovr_dis", mode="inference", cluster_seeds={"a": {"c": "disallow"}})
        out_ovr, _ = c_true.predict({"b": ["a", "b", "c"]}, ds_ovr, partial_supervision=ps)
        assert {frozenset(v) for v in out_ovr.values()} == {frozenset({"a", "b", "c"})}

        ds_keep = PDData(_three_papers(), name="ps_keep_dis", mode="inference", cluster_seeds={"a": {"c": "disallow"}})
        out_keep, _ = c_true.predict(
            {"b": ["a", "b", "c"]}, ds_keep, partial_supervision={("a", "b"): 0.0, ("b", "c"): 0.05}
        )
        assert {frozenset(v) for v in out_keep.values()} == {frozenset({"a", "b"}), frozenset({"c"})}

        papers_null = {
            "a": _paper(title="Quantum Field Theory", doi="10.1234/qft"),
            "n": _paper(title=None, doi="10.1234/qft"),
        }
        ds_null = PDData(papers_null, name="ps_ovr_null_dis", mode="inference", cluster_seeds={"a": {"n": "disallow"}})
        out_null, _ = c_true.predict({"b": ["a", "n"]}, ds_null, partial_supervision={("a", "n"): 0.0})
        assert {frozenset(v) for v in out_null.values()} == {frozenset({"a", "n"})}

    def test_disabled_default_constraints_enforces_explicit_must_links_and_hard_cannot_links(self):
        # Astra round-20 #1 & #2: when use_default_constraints_as_supervision=False, explicit
        # partial_supervision must-links must not depend on an unrelated titleless paper, disabled
        # singleton require seeds must not veto ps=0 titled/null joins, and explicit LARGE_DISTANCE
        # cannot-links must still be enforced under single linkage.
        from s2apler.consts import LARGE_DISTANCE
        from s2apler.model import FastCluster

        c_off = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.95),
            n_jobs=1,
            use_default_constraints_as_supervision=False,
        )
        c_off.set_params({"eps": 0.5})
        ps_chain = {("a", "b"): 0.0, ("b", "c"): 0.0, ("c", "d"): 0.0}
        for with_z in (False, True):
            papers = {k: _paper(title=f"Title {k}") for k in ("a", "b", "c", "d")}
            if with_z:
                papers["z"] = _paper(title=None)
            ds = PDData(papers, name=f"no_def_chain_{with_z}", mode="inference")
            out, _ = c_off.predict({"b": list(papers)}, ds, partial_supervision=ps_chain)
            expected = (
                {frozenset({"a", "b", "c", "d"}), frozenset({"z"})} if with_z else {frozenset({"a", "b", "c", "d"})}
            )
            assert {frozenset(v) for v in out.values()} == expected

        papers_null_seed = {"a": _paper(title="Alpha"), "z": _paper(title=None)}
        ds_null_seed = PDData(
            papers_null_seed,
            name="no_def_singleton_req_null",
            mode="inference",
            cluster_seeds={"a": {"a": "require"}, "z": {"z": "require"}},
        )
        out_null_seed, _ = c_off.predict({"b": ["a", "z"]}, ds_null_seed, partial_supervision={("a", "z"): 0.0})
        assert {frozenset(v) for v in out_null_seed.values()} == {frozenset({"a", "z"})}

        c_single = Clusterer(
            FeaturizationInfo(),
            _ConstantClassifier(0.05),
            cluster_model=FastCluster(linkage="single", eps=0.5),
            n_jobs=1,
            use_default_constraints_as_supervision=False,
        )
        ds_single = PDData(
            {k: _paper(title=f"Title {k}") for k in ("a", "b", "c")}, name="no_def_single", mode="inference"
        )
        out_single, _ = c_single.predict(
            {"b": ["a", "b", "c"]},
            ds_single,
            partial_supervision={("a", "b"): LARGE_DISTANCE, ("a", "c"): 0.05, ("b", "c"): 0.05},
        )
        assert {frozenset(v) for v in out_single.values()} == {frozenset({"a", "c"}), frozenset({"b"})}

    def test_dense_partial_supervision_refinement_scales_linearly_with_pairs(self):
        # Astra round-20 #3: partitioning partial_supervision by predicted cluster once per block
        # avoids O(num_clusters * |partial_supervision|) = O(N^3) blowup (~6s in refinement at n=640).
        import time

        n = 640
        ids = [f"p{i:04d}" for i in range(n)]
        ds = PDData({pid: _paper(title="Same Title") for pid in ids}, name="dense_ps_640", mode="inference")
        ps = {
            (ids[i], ids[j]): (0.05 if (i % 2 == 0 and j == i + 1) else 0.9) for i in range(n) for j in range(i + 1, n)
        }
        x, y = np.triu_indices(n, 1)
        dists = np.where((x % 2 == 0) & (y == x + 1), 0.05, 0.9).astype(np.float16)
        del x, y
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.9), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        t0 = time.perf_counter()
        out, _ = clusterer.predict({"b": ids}, ds, dists={"b": dists}, partial_supervision=ps)
        dt = time.perf_counter() - t0
        assert len(out) == n // 2
        assert dt < 4.5, f"dense partial_supervision refinement for n={n} took {dt:.2f}s"

    def test_dense_null_companion_supervision_uses_linear_memory(self):
        # Astra round-21 #1: null-to-null partial_supervision pairs in a must-link component spanning
        # many titled clusters must not be duplicated per label in _refine_conflicting_clusters
        # (~93 MiB at n=160 before fix).
        import tracemalloc

        n = 160
        papers = {f"t{i}": _paper(title=f"Unique Title {i}") for i in range(n)}
        for i in range(n):
            papers[f"n{i}"] = _paper(title=None)
        ps = {(f"t{i}", "n0"): 0.0 for i in range(n)}
        for i in range(n):
            for j in range(i + 1, n):
                ps[(f"n{i}", f"n{j}")] = 0.0
        ds = PDData(papers, name="dense_null_comp_mem", mode="inference")
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.95), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        tracemalloc.start()
        try:
            out, _ = clusterer.predict({"b": list(papers)}, ds, partial_supervision=ps)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(out) == 1
        assert peak < 15 * 1024 * 1024, f"dense null-companion supervision peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_incremental_boilerplate_distinct_pdfs_same_surname_stays_linear(self):
        # Astra round-21 #2: boilerplate titles with matching surnames, years, and distinct PDF hashes
        # must short-circuit via boiler_all in O(1) per paper instead of scanning every PDF bucket (~1.8s).
        import time

        n = 2000
        papers = {
            str(i): _paper(title="Book Reviews", authors=[("A", "Smith")], year=2020, pdf_hash=f"pdf_{i}")
            for i in range(n)
        }
        ds = PDData(papers, name="inc_boiler_distinct_pdfs", mode="inference", cluster_seeds={"0": {"1": "require"}})
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        t0 = time.perf_counter()
        out = clusterer.predict_incremental(list(ds.papers), ds)
        dt = time.perf_counter() - t0
        assert len(out) == 1 and len(next(iter(out.values()))) == n
        assert dt < 1.0, f"incremental boilerplate distinct-PDF screening took {dt:.2f}s"

        papers_split = {
            "0": _paper(title="Book Reviews", authors=[("A", "Smith")], year=2020, pdf_hash="pdf_0"),
            "1": _paper(title="Book Reviews", authors=[("A", "Smith")], year=2020, pdf_hash="pdf_1"),
            "2": _paper(title="Book Reviews", authors=[("B", "Jones")], year=2020, pdf_hash="pdf_2"),
        }
        ds_split = PDData(
            papers_split, name="inc_boiler_split", mode="inference", cluster_seeds={"0": {"1": "require"}}
        )
        out_split = clusterer.predict_incremental(["0", "1", "2"], ds_split)
        assert {frozenset(v) for v in out_split.values()} == {frozenset({"0", "1"}), frozenset({"2"})}

    def test_soft_partial_supervision_does_not_erase_projected_null_companion_conflict(self):
        # Astra round-22 #1: non-zero partial_supervision on (a, b) must not clear a projected
        # publisher conflict between a's required null-title companion n and b.
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        for label, n_title, ps in (
            ("no_ps", None, {}),
            ("soft_ps_null_n", None, {("a", "b"): 0.1}),
            ("soft_ps_titled_n", "Some Title", {("a", "b"): 0.1}),
        ):
            papers = {
                "a": _paper(title="Some Title", source="Grobid"),
                "n": _paper(title=n_title, source="Springer", source_id="s1"),
                "b": _paper(title="Some Title", source="Springer", source_id="s2"),
            }
            ds = PDData(papers, name=f"proj_soft_ps_{label}", mode="inference", cluster_seeds={"a": {"n": "require"}})
            out, _ = clusterer.predict({"b": ["a", "n", "b"]}, ds, partial_supervision=ps)
            assert {frozenset(v) for v in out.values()} == {frozenset({"a", "n"}), frozenset({"b"})}

    def test_incomplete_boilerplate_seed_without_pdf_keeps_incremental_screening_linear(self):
        # Astra round-22 #2: a boilerplate seed without authors or PDF must not set pdf_missing_surname
        # and defeat boiler_all's O(1) distinct-PDF exemption (~7.3s at n=4,000 before fix).
        import time

        n = 4000
        papers = {"0": _paper(title="Book Reviews", authors=[])}
        for i in range(1, n):
            papers[str(i)] = _paper(title="Book Reviews", authors=[("A", "Smith")], year=2020, pdf_hash=f"pdf_{i}")
        ds = PDData(papers, name="inc_boiler_incomplete_seed", mode="inference", cluster_seeds={"0": {"1": "require"}})
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        t0 = time.perf_counter()
        out = clusterer.predict_incremental(list(ds.papers), ds)
        dt = time.perf_counter() - t0
        assert len(out) == 1 and len(next(iter(out.values()))) == n
        assert dt < 1.5, f"incremental boilerplate screening with incomplete seed took {dt:.2f}s"

        papers_with_pdf = {
            "0": _paper(title="Book Reviews", authors=[], pdf_hash="pdf_0"),
            "1": _paper(title="Book Reviews", authors=[("A", "Smith")], year=2020, pdf_hash="pdf_1"),
            "2": _paper(title="Book Reviews", authors=[("A", "Smith")], year=2020, pdf_hash="pdf_2"),
        }
        ds_pdf = PDData(
            papers_with_pdf, name="inc_boiler_pdf_no_author", mode="inference", cluster_seeds={"0": {"1": "require"}}
        )
        out_pdf = clusterer.predict_incremental(["0", "1", "2"], ds_pdf)
        assert {frozenset(v) for v in out_pdf.values()} == {frozenset({"0", "1"}), frozenset({"2"})}

    def test_direct_soft_supervision_overrides_heuristic_conflict_with_or_without_null_companion(self):
        # Astra round-23 #1: _cluster_conflict_mask must clear direct non-zero partial_supervision
        # pairs consistently with _augmented_cluster_conflict_mask (regardless of an empty null companion).
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        for with_null in (False, True):
            papers = {
                "a": _paper(title="Same Title", source="Springer", source_id="s1"),
                "b": _paper(title="Same Title", source="Springer", source_id="s2"),
            }
            seeds = None
            if with_null:
                papers["n"] = _paper(title=None)
                seeds = {"a": {"n": "require"}}
            ds = PDData(papers, name=f"direct_soft_ps_{with_null}", mode="inference", cluster_seeds=seeds)
            out, _ = clusterer.predict({"b": list(papers)}, ds, partial_supervision={("a", "b"): 0.1})
            expected = {frozenset({"a", "b", "n"})} if with_null else {frozenset({"a", "b"})}
            assert {frozenset(v) for v in out.values()} == expected

    def test_incremental_pmid_screening_stays_linear_for_identical_surname_with_large_year_gap(self):
        # Astra round-23 #2: short-title records with identical known surnames and distinct PMIDs
        # spanning >=5 years must not trigger quadratic PMID bucket scans (~5.9s at n=2,000 before fix).
        import time

        n = 2000
        papers = {
            str(i): _paper(
                title="Short",
                authors=[("A", "Smith")],
                year=2000 if (i % 2 == 0) else 2010,
                pmid=f"pm_{i}",
            )
            for i in range(n)
        }
        ds = PDData(papers, name="inc_pmid_same_surname_gap", mode="inference", cluster_seeds={"0": {"1": "require"}})
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        t0 = time.perf_counter()
        out = clusterer.predict_incremental(list(ds.papers), ds)
        dt = time.perf_counter() - t0
        assert len(out) == 1 and len(next(iter(out.values()))) == n
        assert dt < 1.0, f"incremental PMID same-surname screening took {dt:.2f}s"

        papers_missing = {
            "0": _paper(title="Short", authors=[("A", "Smith")], year=2000, pmid="pm_0"),
            "1": _paper(title="Short", authors=[("A", "Smith")], year=2000, pmid="pm_1"),
            "2": _paper(title="Short", authors=[], year=2010, pmid="pm_2"),
        }
        ds_m = PDData(
            papers_missing, name="inc_pmid_missing_surname", mode="inference", cluster_seeds={"0": {"1": "require"}}
        )
        out_m = clusterer.predict_incremental(["0", "1", "2"], ds_m)
        assert {frozenset(v) for v in out_m.values()} == {frozenset({"0", "1"}), frozenset({"2"})}

        # Astra round-24: one missing-surname seed at midpoint year 2004 with alternating 2000/2008
        # known-surname records must stay O(N) via short_nosur_min/max_year (~5.3s at n=2,000 before fix),
        # while a year gap >= 5 from the missing-surname seed (2009) still splits.
        papers_mid = {"0": _paper(title="Short", authors=[], year=2004, pmid="pm_0")}
        for i in range(1, n):
            papers_mid[str(i)] = _paper(
                title="Short",
                authors=[("A", "Smith")],
                year=2000 if (i % 2 == 0) else 2008,
                pmid=f"pm_{i}",
            )
        ds_mid = PDData(
            papers_mid, name="inc_pmid_nosur_midpoint", mode="inference", cluster_seeds={"0": {"1": "require"}}
        )
        t1 = time.perf_counter()
        out_mid = clusterer.predict_incremental(list(ds_mid.papers), ds_mid)
        dt_mid = time.perf_counter() - t1
        assert len(out_mid) == 1 and len(next(iter(out_mid.values()))) == n
        assert dt_mid < 1.0, f"incremental PMID missing-surname midpoint screening took {dt_mid:.2f}s"

        papers_mid_split = {
            "0": _paper(title="Short", authors=[], year=2004, pmid="pm_0"),
            "1": _paper(title="Short", authors=[("A", "Smith")], year=2000, pmid="pm_1"),
            "2": _paper(title="Short", authors=[("A", "Smith")], year=2009, pmid="pm_2"),
        }
        ds_ms = PDData(
            papers_mid_split, name="inc_pmid_nosur_gap5", mode="inference", cluster_seeds={"0": {"1": "require"}}
        )
        out_ms = clusterer.predict_incremental(["0", "1", "2"], ds_ms)
        assert {frozenset(v) for v in out_ms.values()} == {frozenset({"0", "1"}), frozenset({"2"})}

    def test_allow_merge_distinct_ids_true_opts_out_of_static_publisher_constraint(self):
        # Astra round-23 #3: allow_merge_distinct_ids=True must also opt out of the static
        # PUBLISHER_SOURCES disallow constraint in get_constraint and _BlockConstraints.
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        for src, a1, a2, should_merge in (
            ("Springer", True, True, True),
            ("springer", True, True, True),
            ("Springer", True, None, True),
            ("Springer", None, True, True),
            ("Springer", None, None, False),
        ):
            papers = {
                "a": _paper(title="Collections", source=src, source_id="id1", allow_merge_distinct_ids=a1),
                "b": _paper(title="Collections", source=src, source_id="id2", allow_merge_distinct_ids=a2),
            }
            ds = PDData(papers, name=f"opt_out_{src}_{a1}_{a2}", mode="inference")
            out, _ = clusterer.predict({"b": ["a", "b"]}, ds)
            if should_merge:
                assert ds.get_constraint("a", "b") is None
                assert {frozenset(v) for v in out.values()} == {frozenset({"a", "b"})}
            else:
                assert ds.get_constraint("a", "b") is not None
                assert {frozenset(v) for v in out.values()} == {frozenset({"a"}), frozenset({"b"})}

    def test_uint8_precomputed_distances_with_partial_supervision_do_not_overflow(self):
        # Astra round-25 #1: small-integer precomputed distance arrays (e.g. uint8) must not
        # raise OverflowError when must_link_ctx is non-empty (with or without cannot-links).
        from s2apler.consts import LARGE_DISTANCE

        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        ds1 = PDData({k: _paper(title=f"Title {k}") for k in ("a", "b", "c")}, name="uint8_no_cannot", mode="inference")
        out1, _ = clusterer.predict(
            {"b": ["a", "b", "c"]},
            ds1,
            dists={"b": np.array([0, 1, 1], dtype=np.uint8)},
            partial_supervision={("a", "b"): 0},
        )
        assert {frozenset(v) for v in out1.values()} == {frozenset({"a", "b"}), frozenset({"c"})}

        ds2 = PDData({k: _paper(title=f"Title {k}") for k in ("a", "b", "c")}, name="uint8_cannot", mode="inference")
        out2, _ = clusterer.predict(
            {"b": ["a", "b", "c"]},
            ds2,
            dists={"b": np.array([0, 0, 0], dtype=np.uint8)},
            partial_supervision={("a", "b"): 0, ("b", "c"): LARGE_DISTANCE},
        )
        assert {frozenset(v) for v in out2.values()} == {frozenset({"a", "b"}), frozenset({"c"})}

    def test_incremental_pmid_screening_stays_linear_with_different_surname_midpoint_year(self):
        # Astra round-25 #2: top-2 surname-keyed year extrema in _IdCorroborationMeta ensure a
        # Jones (2002) seed with Smith (2000/2004) distinct PMIDs stays O(N) (~5.5s at n=2,000 before fix).
        import time

        n = 2000
        title = "Six Word Title About Complex Systems"
        papers = {"0": _paper(title=title, authors=[("B", "Jones")], year=2002, pmid="pm_0")}
        for i in range(1, n):
            papers[str(i)] = _paper(
                title=title,
                authors=[("A", "Smith")],
                year=2000 if (i % 2 == 0) else 2004,
                pmid=f"pm_{i}",
            )
        ds = PDData(papers, name="inc_pmid_jones_midpoint", mode="inference", cluster_seeds={"0": {"1": "require"}})
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        t0 = time.perf_counter()
        out = clusterer.predict_incremental(list(ds.papers), ds)
        dt = time.perf_counter() - t0
        assert len(out) == 1 and len(next(iter(out.values()))) == n
        assert dt < 1.0, f"incremental PMID Jones-midpoint screening took {dt:.2f}s"

        papers_split = {
            "0": _paper(title=title, authors=[("B", "Jones")], year=2002, pmid="pm_0"),
            "1": _paper(title=title, authors=[("A", "Smith")], year=2000, pmid="pm_1"),
            "2": _paper(title=title, authors=[("A", "Smith")], year=2005, pmid="pm_2"),
        }
        ds_s = PDData(papers_split, name="inc_pmid_jones_gap3", mode="inference", cluster_seeds={"0": {"1": "require"}})
        out_s = clusterer.predict_incremental(["0", "1", "2"], ds_s)
        assert {frozenset(v) for v in out_s.values()} == {frozenset({"0", "1"}), frozenset({"2"})}

    def test_augmented_conflict_projection_deduplicates_multi_titled_component_pairs_across_chunks(self):
        # Astra round-25 #3: _project_hits must deduplicate multi-titled component pairs across chunks
        # so two k-titled + k-null require components project O(k^2) offsets once instead of O(k^4).
        from unittest.mock import patch
        import s2apler.model as m

        k = 300
        papers = {}
        seeds: dict[str, dict[str, str]] = {"t0_0000": {}, "t1_0000": {}}
        for comp in (0, 1):
            for i in range(k):
                tid = f"t{comp}_{i:04d}"
                nid = f"n{comp}_{i:04d}"
                papers[tid] = _paper(title="Common Title", source="Springer", source_id=f"ts_{comp}_{i}")
                papers[nid] = _paper(title=None, source="Springer", source_id=f"ns_{comp}_{i}")
                if i > 0:
                    seeds[f"t{comp}_0000"][tid] = "require"
                seeds[f"t{comp}_0000"][nid] = "require"
        ds = PDData(papers, name="aug_proj_dedup", mode="inference", cluster_seeds=seeds)
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1, dont_merge_cluster_seeds=False)
        clusterer.set_params({"eps": 0.5})
        dists = np.zeros((2 * k) * (2 * k - 1) // 2, dtype=np.float16)

        orig_cross = m._cross_condensed_offset_chunks
        projected = 0

        def counting_cross(*args, **kwargs):
            nonlocal projected
            for chunk in orig_cross(*args, **kwargs):
                projected += len(chunk)
                yield chunk

        with patch.object(m, "_cross_condensed_offset_chunks", side_effect=counting_cross):
            out, _ = clusterer.predict({"b": sorted(papers)}, ds, dists={"b": dists})
        assert len(out) >= 2
        assert projected == k * k, f"expected {k * k} projected offsets (once), got {projected}"

    def test_incremental_publisher_screening_buckets_by_source_id_with_per_sid_evidence(self):
        # Astra round-26 #1: seed 0 with sid=A lacking a URI + seed 1 with sid=B carrying URI u +
        # 2,000 incoming sid=A records carrying URI u must run in O(N) with 0 scalar conflict calls
        # (~3.6s and 499k calls before per-source_id bucketing).
        import time
        from unittest.mock import patch

        n = 2000
        papers = {
            "0": _paper(title="Editorial", source="UChicago", source_id="A"),
            "1": _paper(title="Editorial", source="UChicago", source_id="B", source_uris=["https://x.org/u"]),
        }
        for i in range(2, n):
            papers[str(i)] = _paper(
                title="Editorial", source="UChicago", source_id="A", source_uris=["https://x.org/u"]
            )
        ds = PDData(papers, name="inc_pub_per_sid_ev", mode="inference", cluster_seeds={"0": {"1": "require"}})
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})

        orig = ds.has_post_cluster_conflict
        calls = 0

        def counting(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        t0 = time.perf_counter()
        with patch.object(ds, "has_post_cluster_conflict", side_effect=counting):
            out = clusterer.predict_incremental(list(ds.papers), ds)
        dt = time.perf_counter() - t0
        assert len(out) == 1 and len(next(iter(out.values()))) == n
        assert calls <= n, f"expected O(N) scalar conflict calls, got {calls}"
        assert dt < 1.0, f"incremental per-sid publisher screening took {dt:.2f}s"

    def test_augmented_conflict_projection_bitmap_avoids_quadratic_python_set_memory(self):
        # Astra round-26 #2: 800 conflicting 2-titled+1-null components must deduplicate projections
        # with a compact numpy bitmap instead of a 64 MB Python set of 320k tuples.
        import tracemalloc
        from s2apler.model import _augmented_cluster_conflict_mask, _build_must_link_context

        k = 800
        papers = {}
        ps = {}
        titled: list[str] = []
        nulls: list[str] = []
        for i in range(k):
            t0, t1, n0 = f"a{i:04d}", f"b{i:04d}", f"n{i:04d}"
            papers[t0] = _paper(title="Common Title", source="Grobid")
            papers[t1] = _paper(title="Common Title", source="Grobid")
            papers[n0] = _paper(title=None, source="Springer", source_id=f"sp_{i}")
            titled.extend([t0, t1])
            nulls.append(n0)
            ps[(t0, n0)] = 0.0
            ps[(t1, n0)] = 0.0
        titled.sort()
        ds = PDData(papers, name="aug_bitmap_mem_800", mode="inference")
        ctx = _build_must_link_context(titled, nulls, ds, ps)
        assert ctx is not None
        tracemalloc.start()
        try:
            mask = _augmented_cluster_conflict_mask(titled, ctx, ds, {})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert mask is not None and int(mask.sum()) == 4 * k * (k - 1) // 2
        assert peak < 25 * 1024 * 1024, f"augmented projection peaked at {peak / (1024 * 1024):.1f} MiB"

    def test_incremental_publisher_evidence_cover_avoids_cliff_at_many_source_ids(self):
        # Astra round-27 #1: two required seeds with disjoint URIs x and y followed by 4,000 records
        # carrying both URIs across 33+ source IDs must short-circuit via pub_ev_cover in O(N)
        # (~18.2s and 7.7M calls at 33 source IDs before fix).
        import time
        from unittest.mock import patch

        n = 4000
        papers = {
            "0": _paper(title="Editorial", source="UChicago", source_id="s0", source_uris=["https://x.org/x"]),
            "1": _paper(title="Editorial", source="UChicago", source_id="s1", source_uris=["https://x.org/y"]),
        }
        for i in range(2, n):
            papers[str(i)] = _paper(
                title="Editorial",
                source="UChicago",
                source_id=f"s{i % 33}",
                source_uris=["https://x.org/x", "https://x.org/y"],
            )
        ds = PDData(papers, name="inc_pub_ev_cover_33", mode="inference", cluster_seeds={"0": {"1": "require"}})
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})

        orig = ds.has_post_cluster_conflict
        calls = 0

        def counting(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        t0 = time.perf_counter()
        with patch.object(ds, "has_post_cluster_conflict", side_effect=counting):
            out = clusterer.predict_incremental(list(ds.papers), ds)
        dt = time.perf_counter() - t0
        assert len(out) == 1 and len(next(iter(out.values()))) == n
        assert calls == 0, f"expected 0 scalar conflict calls via pub_ev_cover, got {calls}"
        assert dt < 1.0, f"incremental 33-sid pub_ev_cover screening took {dt:.2f}s"

        papers_conflict = {
            "0": _paper(title="Editorial", source="UChicago", source_id="s0", source_uris=["https://x.org/x"]),
            "1": _paper(title="Editorial", source="UChicago", source_id="s1", source_uris=["https://x.org/y"]),
            "2": _paper(title="Editorial", source="UChicago", source_id="s2", source_uris=["https://x.org/x"]),
        }
        ds_c = PDData(
            papers_conflict, name="inc_pub_ev_cover_split", mode="inference", cluster_seeds={"0": {"1": "require"}}
        )
        out_c = clusterer.predict_incremental(["0", "1", "2"], ds_c)
        assert {frozenset(v) for v in out_c.values()} == {frozenset({"0", "1"}), frozenset({"2"})}

    def test_uneven_mixed_must_link_components_skip_intra_component_null_pairs(self):
        # Astra round-27 #2: two mixed require components with N-1 vs 1 null-title records must
        # evaluate only O(N) cross-component null pairs instead of O(N^2) intra-component pairs.
        from unittest.mock import patch
        from s2apler.model import _PreparedConflictArrays

        n_null = 4000
        papers = {
            "t0": _paper(title="Common Title", source="Grobid"),
            "t1": _paper(title="Common Title", source="Grobid"),
            "n1_0": _paper(title=None, source="Springer", source_id="sp1_0"),
        }
        seeds: dict[str, dict[str, str]] = {"t0": {}, "t1": {"n1_0": "require"}}
        for i in range(n_null - 1):
            nid = f"n0_{i:04d}"
            papers[nid] = _paper(title=None, source="Springer", source_id=f"sp0_{i}")
            seeds["t0"][nid] = "require"
        ds = PDData(papers, name="uneven_null_comp", mode="inference", cluster_seeds=seeds)
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1, dont_merge_cluster_seeds=False)
        clusterer.set_params({"eps": 0.5})

        orig_eval = _PreparedConflictArrays.eval_pairs
        eval_cnt = 0

        def counting_eval(self, i_arr, j_arr, uri_ev=None):
            nonlocal eval_cnt
            eval_cnt += len(i_arr)
            return orig_eval(self, i_arr, j_arr, uri_ev)

        with patch.object(_PreparedConflictArrays, "eval_pairs", counting_eval):
            out, _ = clusterer.predict({"b": sorted(papers)}, ds, dists={"b": np.array([0.0], dtype=np.float16)})
        assert len(out) == 2
        assert eval_cnt <= 3 * n_null + 10, f"expected O(N) evaluated pairs (~12k), got {eval_cnt}"

    def test_incremental_pub_exempt_cover_handles_complementary_reprint_and_uri(self):
        # Astra round-28 #1: two required seeds with complementary reprint (surname) and URI
        # exemptions followed by 2,000 records carrying both must short-circuit via pub_exempt
        # in O(N) (~5.3s and 2M scalar calls before fix), while still splitting genuine conflicts.
        import time
        from unittest.mock import patch

        n = 2000
        papers = {
            "0": _paper(
                title="Clinical Notes", authors=[("Alice", "Smith")], source="Dynamic:UChicago", source_id="s0"
            ),
            "1": _paper(
                title="Clinical Notes",
                authors=[("Bob", "Jones")],
                source="Dynamic:UChicago",
                source_id="s1",
                source_uris=["https://example.org/u"],
            ),
        }
        for i in range(2, n):
            papers[str(i)] = _paper(
                title="Clinical Notes",
                authors=[("Alice", "Smith")],
                source="Dynamic:UChicago",
                source_id=f"s{i}",
                source_uris=["https://example.org/u"],
            )
        ds = PDData(papers, name="inc_pub_exempt_comp", mode="inference", cluster_seeds={"0": {"1": "require"}})
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        clusterer.set_params({"eps": 0.5})

        orig = ds.has_post_cluster_conflict
        calls = 0

        def counting(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        t0 = time.perf_counter()
        with patch.object(ds, "has_post_cluster_conflict", side_effect=counting):
            out = clusterer.predict_incremental(list(ds.papers), ds)
        dt = time.perf_counter() - t0
        assert len(out) == 1 and len(next(iter(out.values()))) == n
        assert calls == 0, f"expected 0 scalar conflict calls via pub_exempt, got {calls}"
        assert dt < 1.0, f"incremental complementary pub_exempt took {dt:.2f}s"

        papers_conflict = {
            "0": _paper(
                title="Clinical Notes", authors=[("Alice", "Smith")], source="Dynamic:UChicago", source_id="s0"
            ),
            "1": _paper(
                title="Clinical Notes",
                authors=[("Bob", "Jones")],
                source="Dynamic:UChicago",
                source_id="s1",
                source_uris=["https://example.org/u"],
            ),
            "bad1": _paper(
                title="Clinical Notes",
                authors=[("Carol", "Lee")],
                source="Dynamic:UChicago",
                source_id="s_bad1",
                source_uris=["https://example.org/u"],
            ),
            "bad2": _paper(
                title="Clinical Notes",
                authors=[("Alice", "Smith")],
                source="Dynamic:UChicago",
                source_id="s_bad2",
            ),
        }
        ds_c = PDData(
            papers_conflict, name="inc_pub_exempt_comp_split", mode="inference", cluster_seeds={"0": {"1": "require"}}
        )
        out_c = clusterer.predict_incremental(["0", "1", "bad1", "bad2"], ds_c)
        assert {frozenset(v) for v in out_c.values()} == {
            frozenset({"0", "1"}),
            frozenset({"bad1"}),
            frozenset({"bad2"}),
        }

    def test_running_headers_deduplicates_pdf_hashes_and_scales_on_dense_pdfs(self):
        # Astra round-28 #2: duplicate extraction records on a single PDF plus dense multi-title
        # PDFs must not trigger quadratic title scans in _running_headers (~4.3s before fix).
        import time

        papers_single = {}
        for i in range(4000):
            papers_single[f"g{i}"] = _paper(
                title="Header", authors=[("Alice", "Smith")], source="Grobid", pdf_hash="h1"
            )
            papers_single[f"m{i}"] = _paper(title=f"Article {i}", authors=[], source="Publisher", pdf_hash="h1")
        t0 = time.perf_counter()
        ds_single = PDData(papers_single, name="rh_single_pdf_8k", mode="inference")
        dt_single = time.perf_counter() - t0
        assert ds_single.running_headers == set()
        assert dt_single < 2.0, f"single-PDF _running_headers took {dt_single:.2f}s"

        papers_two = {}
        for i in range(1000):
            papers_two[f"a1_{i}"] = _paper(title=f"alpha x{i}", authors=[], source="Publisher", pdf_hash="h1")
            papers_two[f"b1_{i}"] = _paper(title=f"beta y{i}", authors=[], source="Publisher", pdf_hash="h1")
            papers_two[f"a2_{i}"] = _paper(title=f"alpha x{i}", authors=[], source="Publisher", pdf_hash="h2")
            papers_two[f"b2_{i}"] = _paper(title=f"beta y{i}", authors=[], source="Publisher", pdf_hash="h2")
            papers_two[f"g1_{i}"] = _paper(title=f"alpha beta q{i}", authors=[], source="Grobid", pdf_hash="h1")
            papers_two[f"g2_{i}"] = _paper(title=f"alpha beta q{i}", authors=[], source="Grobid", pdf_hash="h2")
        t0 = time.perf_counter()
        ds_two = PDData(papers_two, name="rh_two_pdfs_dense", mode="inference")
        dt_two = time.perf_counter() - t0
        assert ds_two.running_headers == set()
        assert dt_two < 2.0, f"dense two-PDF _running_headers took {dt_two:.2f}s"

        # Genuine running headers across 2 PDFs with >=2 distinct contradicting titles still detected.
        papers_real = {
            "g1": _paper(title="Running Header", authors=[("Alice", "Smith")], source="Grobid", pdf_hash="h1"),
            "m1": _paper(title="Real Paper One", authors=[], source="Publisher", pdf_hash="h1"),
            "g2": _paper(title="Running Header", authors=[("Bob", "Jones")], source="Grobid", pdf_hash="h2"),
            "m2": _paper(title="Real Paper Two", authors=[], source="Publisher", pdf_hash="h2"),
        }
        ds_real = PDData(papers_real, name="rh_genuine", mode="inference")
        assert ds_real.running_headers == {"g1", "g2"}

    def test_incremental_pub_exempt_preserves_reprint_and_only_sid_with_authorless_seed(self):
        # Astra round-29 #1: an authorless seed sharing a URI with same-author reprints must not
        # strip reprint exemption from the cover or trigger quadratic per-sid scans (~2.0s / 640k
        # calls at 1,601 records before fix), even when the other records have distinct source_ids.
        import time
        from unittest.mock import patch

        n = 800
        papers = {
            str(i): _paper(
                title="Alpha beta gamma delta epsilon",
                source="X",
                allow_merge_distinct_ids=False,
                source_id="A" if i == 0 or i > n else f"B{i}",
                authors=[] if i == 0 else [("", "Jones")],
                source_uris=["https://example.org/u"] if i <= n else [],
                pdf_hash="h",
            )
            for i in range(2 * n + 1)
        }
        ds = PDData(papers, name="inc_pub_only_sid", mode="inference", cluster_seeds={"0": {"1": "require"}})
        clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)

        orig = ds.has_post_cluster_conflict
        calls = 0

        def counting(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        t0 = time.perf_counter()
        with patch.object(ds, "has_post_cluster_conflict", side_effect=counting):
            out = clusterer.predict_incremental(list(ds.papers), ds)
        dt = time.perf_counter() - t0
        assert len(out) == 1 and len(next(iter(out.values()))) == 2 * n + 1
        assert calls == 0, f"expected 0 scalar conflict calls via only_sid + reprint cover, got {calls}"
        assert dt < 1.0, f"incremental authorless-seed publisher cover took {dt:.2f}s"

        # A distinct source_id ('C') without the URI still conflicts with authorless seed '0' ('A').
        papers_c = {
            "0": _paper(
                title="Alpha beta gamma delta epsilon",
                source="X",
                allow_merge_distinct_ids=False,
                source_id="A",
                authors=[],
                source_uris=["https://example.org/u"],
                pdf_hash="h",
            ),
            "1": _paper(
                title="Alpha beta gamma delta epsilon",
                source="X",
                allow_merge_distinct_ids=False,
                source_id="B",
                authors=[("", "Jones")],
                source_uris=["https://example.org/u"],
                pdf_hash="h",
            ),
            "2": _paper(
                title="Alpha beta gamma delta epsilon",
                source="X",
                allow_merge_distinct_ids=False,
                source_id="C",
                authors=[("", "Jones")],
                source_uris=[],
                pdf_hash="h",
            ),
        }
        ds_c = PDData(papers_c, name="inc_pub_only_sid_split", mode="inference", cluster_seeds={"0": {"1": "require"}})
        out_c = clusterer.predict_incremental(["0", "1", "2"], ds_c)
        assert {frozenset(v) for v in out_c.values()} == {frozenset({"0", "1"}), frozenset({"2"})}

    def test_timo_subset_for_seeds_scales_linearly_across_many_seeded_blocks(self):
        # Astra round-29 #2: TIMO predict_one across B independent seeded blocks must scope seeds
        # in O(|block|) per block instead of scanning all B seeds per block (O(B^2)).
        import time
        from s2apler.timo.interface import Instance, Predictor, PredictorConfig

        pr = Predictor.__new__(Predictor)
        pr._config = PredictorConfig(n_jobs=1)
        pr.clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        pr.clusterer.set_params({"eps": 0.5})

        n_blocks = 2000
        papers = {}
        seeds = {}
        for b in range(n_blocks):
            p0, p1, p2 = str(3 * b), str(3 * b + 1), str(3 * b + 2)
            papers[p0] = {"sourced_paper_id": p0, "title": "alpha", "block": str(b)}
            papers[p1] = {"sourced_paper_id": p1, "title": "alpha", "block": str(b)}
            papers[p2] = {"sourced_paper_id": p2, "title": "alpha", "block": str(b)}
            seeds[p0] = {p1: "require", p2: "disallow"}
        inst = Instance(papers=papers, cluster_seeds=seeds)
        t0 = time.perf_counter()
        out = pr.predict_one(inst).prediction
        dt = time.perf_counter() - t0
        assert len(out) == 2 * n_blocks
        assert sum(len(v) for v in out.values()) == 3 * n_blocks
        assert dt < 4.0, f"TIMO predict_one across {n_blocks} seeded blocks took {dt:.2f}s"

    def test_incremental_pub_cover_handles_alternating_pairwise_intersecting_uri_sets(self):
        # Astra round-30 #1: alternating {a,b}, {b,c}, {c,a} URI sets (even with extra per-record
        # URIs) must not collapse {a,b} and {b,c} into {b} and trigger quadratic scalar scans
        # (~2.6s / 960k calls at 2,400 records before fix).
        import time
        from unittest.mock import patch

        for noisy in (False, True):
            n = 2400
            papers = {
                str(i): _paper(
                    title="Sample title",
                    source="Springer",
                    source_id=str(i),
                    source_uris=list(("ab", "bc", "ca")[i % 3]) + ([f"u{i}"] if noisy else []),
                )
                for i in range(n)
            }
            ds = PDData(papers, name=f"inc_tri_uris_{noisy}", mode="inference", cluster_seeds={"0": {"1": "require"}})
            clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)

            orig = ds.has_post_cluster_conflict
            calls = 0

            def counting(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig(*args, **kwargs)

            t0 = time.perf_counter()
            with patch.object(ds, "has_post_cluster_conflict", side_effect=counting):
                out = clusterer.predict_incremental(list(ds.papers), ds)
            dt = time.perf_counter() - t0
            assert len(out) == 1 and len(out["0"]) == n
            assert calls == 0, f"expected 0 scalar conflict calls (noisy={noisy}), got {calls}"
            assert dt < 2.5, f"alternating URI cover (noisy={noisy}) took {dt:.2f}s"

    def test_timo_unrelated_block_preserves_seed_tiebreak_order(self):
        # Astra round-30 #2: subset_for_seeds must preserve cluster_seeds_require insertion order
        # so adding an unrelated block does not flip equal-distance tie-breaking in predict_incremental.
        from s2apler.timo.interface import Instance, Predictor, PredictorConfig

        pr = Predictor.__new__(Predictor)
        pr._config = PredictorConfig(n_jobs=1)
        pr.clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        pr.clusterer.set_params({"eps": 0.5})

        for ids in ("cdabu", "cdabuz", "abcduz"):
            papers = {
                i: {
                    "sourced_paper_id": i,
                    "block": "y" if i == "z" else "x",
                    "title": "Analysis of stellar formation" if i != "z" else "Dental surgery",
                    "year": 2020,
                    "authors": [{"author_info_first": "John", "author_info_last": "Smith"}],
                }
                for i in ids
            }
            inst = Instance(papers=papers, cluster_seeds={"a": {"b": "require"}, "c": {"d": "require"}})
            pred = pr.predict_one(inst).prediction
            u_cluster = next(frozenset(v) for v in pred.values() if "u" in v)
            assert u_cluster == frozenset({"a", "b", "u"}), f"ids={ids} assigned u to {sorted(u_cluster)}"

    def test_key_cover_index_keeps_noisy_publisher_and_boilerplate_uri_families_linear(self):
        # Astra round-31 #1 & #2: 8+ consecutive noisy {a,b,u_i} variants on publisher records and
        # alternating {a,b}/{b,c}/{c,a} URI sets on "Front Matter" boilerplate records must screen
        # in O(N) via _KeyCoverIndex (~4.6s and ~6.7s at 2,400 records before fix).
        import time
        from unittest.mock import patch

        for pub in (True, False):
            n = 2400
            papers = {
                str(i): (
                    _paper(
                        source="Springer",
                        source_id=str(i),
                        source_uris=list(("ab", "bc", "ca")[(i // 8) % 3]) + [f"u{i}"],
                    )
                    if pub
                    else _paper(
                        title="Front Matter",
                        year=2010 + 10 * (i % 2),
                        source_uris=list(("ab", "bc", "ca")[i % 3]),
                    )
                )
                for i in range(n)
            }
            ds = PDData(papers, name=f"kc_linear_{pub}", mode="inference", cluster_seeds={"0": {"1": "require"}})
            clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)

            orig = ds.has_post_cluster_conflict
            calls = 0

            def counting(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig(*args, **kwargs)

            t0 = time.perf_counter()
            with patch.object(ds, "has_post_cluster_conflict", side_effect=counting):
                out = clusterer.predict_incremental(list(ds.papers), ds)
            dt = time.perf_counter() - t0
            assert len(out) == 1 and len(out["0"]) == n
            assert calls == 0, f"expected 0 scalar conflict calls (pub={pub}), got {calls}"
            assert dt < 2.5, f"key_cover incremental screening (pub={pub}) took {dt:.2f}s"

    def test_predict_singleton_blocks_avoid_global_disallow_scans(self):
        # Astra round-31 #3: one unrelated require seed must not cause per-block scans of
        # dataset.cluster_seeds_disallow across singleton blocks (O(B^2) visits before fix).
        class CountingSet(set):
            visits = 0

            def __iter__(self):
                for pair in super().__iter__():
                    self.visits += 1
                    yield pair

        n = 1000
        papers = {str(i): _paper(block=str(i)) for i in range(n)}
        seeds = {str(i): {str(i + 1): "disallow"} for i in range(2, n, 2)}
        seeds["0"] = {"1": "require"}
        ds = PDData(papers, name="singleton_disallow", mode="inference", cluster_seeds=seeds)
        ds.cluster_seeds_disallow = CountingSet(ds.cluster_seeds_disallow)
        clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)
        blocks = {str(i): [str(i)] for i in range(2, n)}
        out, _ = clusterer.predict(blocks, ds, dists={})
        assert len(out) == n - 2
        assert ds.cluster_seeds_disallow.visits == 0

    def test_subset_for_seeds_handles_in_place_same_size_seed_replacement(self):
        # Astra round-31 #4: mutating cluster_seeds_require in place without changing length
        # must not raise KeyError from a stale order cache in subset_for_seeds.
        papers = {str(i): _paper() for i in range(11)}
        ds = PDData(
            papers,
            name="mutable_seeds",
            mode="inference",
            cluster_seeds={str(i): {str(i + 1): "require"} for i in range(0, 10, 2)},
        )
        assert ds.subset_for_seeds(["0", "1"]).cluster_seeds_require == {"0": 0, "1": 0}
        ds.cluster_seeds_require["10"] = ds.cluster_seeds_require.pop("0")
        assert ds.subset_for_seeds(["10", "1"]).cluster_seeds_require == {"1": 0, "10": 0}

    def test_pub_only_sid_boiler_sig_ev_and_key_cover_noise_stay_linear(self):
        # Astra round-32 #1, #2, #3:
        # 1) shared source_id with complementary {a}/{b} URIs alongside distinct source_ids with {a,b}
        # 2) boilerplate records correlating year (2010 vs 2020) with URI sets ({a}/{b} vs {a,b})
        # 3) frequency-2 noise URIs u_{i//2} alongside alternating {a,b}/{b,c}/{c,a} must not exhaust _KeyCoverIndex
        import time
        from unittest.mock import patch

        n = 2400
        for case in ("publisher", "year", "cap"):

            def _make_p(i: int, _case: str = case) -> dict:
                k = 2 if i < 2 else i % 3
                u = list(("a", "b", "ab")[k])
                if _case == "publisher":
                    return _paper(source="Springer", source_id=str(i) if k == 2 else "shared", source_uris=u)
                y = 2020 if k == 2 else 2010
                if _case == "cap":
                    u = list(("ab", "bc", "ca")[i % 3]) + [f"u{i // 2}"]
                    y = 2010 + 10 * (i % 2)
                return _paper(title="Front Matter", year=y, source_uris=u)

            ds = PDData(
                {str(i): _make_p(i) for i in range(n)},
                name=f"r32_{case}",
                mode="inference",
                cluster_seeds={"0": {"1": "require"}},
            )
            clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)
            orig = ds.has_post_cluster_conflict
            calls = 0

            def counting(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig(*args, **kwargs)

            t0 = time.perf_counter()
            with patch.object(ds, "has_post_cluster_conflict", side_effect=counting):
                out = clusterer.predict_incremental(list(ds.papers), ds)
            dt = time.perf_counter() - t0
            assert out == {"0": list(ds.papers)}
            assert calls == 0, f"expected 0 scalar conflict calls for {case}, got {calls}"
            assert dt < 2.5, f"incremental screening for {case} took {dt:.2f}s"

        # Genuine cross-year boilerplate conflict lacking shared evidence must still split.
        ds_split = PDData(
            {
                "0": _paper(title="Front Matter", year=2020, source_uris=["a", "b"]),
                "1": _paper(title="Front Matter", year=2010, source_uris=["a"]),
                "2": _paper(title="Front Matter", year=2010, source_uris=["b"]),
                "3": _paper(title="Front Matter", year=2020, source_uris=["c"]),
            },
            name="r32_year_split",
            mode="inference",
            cluster_seeds={"0": {"1": "require"}},
        )
        c_split = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        c_split.set_params({"eps": 0.5})
        out_split = c_split.predict_incremental(["0", "1", "2", "3"], ds_split)
        assert {frozenset(v) for v in out_split.values()} == {frozenset({"0", "1", "2"}), frozenset({"3"})}

    def test_exact_bitset_indexes_avoid_boiler_signature_overflow_and_publisher_eviction(self):
        # Astra round-33 #1 & #2:
        # 1) boilerplate with >16 distinct PMIDs alongside a pmid-less record carrying {'a'}
        #    must not overflow a signature cap (~5.9s / 1.28M calls at 1,600 records before fix)
        # 2) publisher with an older repeated source_id ('shared') returning after >8 distinct sids
        #    must not lose its source_id exemption (~8.6s / 2.56M calls at 3,200 records before fix)
        import time
        from unittest.mock import patch

        for case, n in (("boiler", 1600), ("publisher", 3200)):
            papers = {}
            for i in range(n):
                if case == "boiler":
                    papers[str(i)] = _paper(
                        title="Front Matter",
                        year=2020,
                        pmid=str(100000 + i) if i > 2 else None,
                        source_uris=list("ab" if i < 2 else "a" if i == 2 else "b"),
                    )
                else:
                    papers[str(i)] = _paper(
                        title="Sample Title",
                        year=2020,
                        source="Springer",
                        source_id="shared" if i == 2 or i >= n // 2 else str(i),
                        source_uris=["a"] if i == 2 else ["b"] if i >= n // 2 else ["a", "b", str(i)],
                    )
            ds = PDData(papers, name=f"r33_{case}", mode="inference", cluster_seeds={"0": {"1": "require"}})
            clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)
            orig = ds.has_post_cluster_conflict
            calls = 0

            def counting(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig(*args, **kwargs)

            t0 = time.perf_counter()
            with patch.object(ds, "has_post_cluster_conflict", side_effect=counting):
                out = clusterer.predict_incremental(list(ds.papers), ds)
            dt = time.perf_counter() - t0
            assert out == {"0": list(ds.papers)}
            assert calls == 0, f"expected 0 scalar conflict calls for {case}, got {calls}"
            assert dt < 2.0, f"exact bitset index for {case} took {dt:.2f}s"

    def test_near_identical_25_word_abstracts_stay_linear_in_incremental_screening(self):
        # Astra round-34: 25-word abstracts sharing 24 words (Jaccard 24/26 ~= 0.923 >= 0.85) must
        # not drop _AbsWordsSummary or fall back to quadratic scalar checks (~1.4s / 159k calls at
        # 800 papers before fix), including when combined with missing or disjoint seed abstracts.
        import time
        from unittest.mock import patch

        base24 = " ".join(f"researchword{j}" for j in range(24))
        abs_x = " ".join(f"totallydifferent{j}" for j in range(30))
        n = 800
        for variant in ("exact", "seed_none_unique_noise", "seed_disjoint_abs"):
            papers = {}
            for i in range(n):
                if variant == "exact":
                    ab = ("beta" if i % 2 else "alpha") + " " + base24
                elif variant == "seed_none_unique_noise":
                    ab = None if i == 0 else (f"noiseword{i} " + base24)
                else:
                    ab = abs_x if i == 0 else (("beta" if i % 2 else "alpha") + " " + base24)
                papers[str(i)] = _paper(
                    source="Springer",
                    source_id=str(i),
                    source_uris=["a", "b"] if i < 2 else ["ab"[i % 2]],
                    abstract=ab,
                )
            ds = PDData(papers, name=f"r34_{variant}", mode="inference", cluster_seeds={"0": {"1": "require"}})
            clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)
            orig = ds.has_post_cluster_conflict
            calls = 0

            def counting(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig(*args, **kwargs)

            t0 = time.perf_counter()
            with patch.object(ds, "has_post_cluster_conflict", side_effect=counting):
                out = clusterer.predict_incremental(list(ds.papers), ds)
            dt = time.perf_counter() - t0
            assert out == {"0": list(ds.papers)}
            assert calls == 0, f"expected 0 scalar calls for {variant}, got {calls}"
            assert dt < 1.5, f"25-word abstract screening ({variant}) took {dt:.2f}s"

        # 25-word abstract with only 20 shared words (Jaccard 20/30 < 0.85) must still split.
        base20 = " ".join(f"researchword{j}" for j in range(20))
        abs_low = " ".join(f"otherword{j}" for j in range(5)) + " " + base20
        ds_split = PDData(
            {
                "0": _paper(source="Springer", source_id="s0", source_uris=["a"], abstract="alpha " + base24),
                "1": _paper(source="Springer", source_id="s1", source_uris=["b"], abstract="beta " + base24),
                "2": _paper(source="Springer", source_id="s2", source_uris=[], abstract=abs_low),
            },
            name="r34_split",
            mode="inference",
            cluster_seeds={"0": {"1": "require"}},
        )
        c_split = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.1), n_jobs=1)
        c_split.set_params({"eps": 0.5})
        out_split = c_split.predict_incremental(["0", "1", "2"], ds_split)
        assert {frozenset(v) for v in out_split.values()} == {frozenset({"0", "1"}), frozenset({"2"})}
