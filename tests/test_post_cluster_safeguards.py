"""Tests for generalized DOI hygiene and post-clustering conflict safeguards."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import LabelEncoder

from s2apler.consts import LARGE_DISTANCE
from s2apler.data import PDData, _work_doi, normalize_doi
from s2apler.featurizer import FeaturizationInfo
from s2apler.model import Clusterer, _join_clusters_by_ids, load_clusterer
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
    block: str = "b",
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


class TestRealLifeEdgeCases:
    def test_poison_doi_dropped_on_pdf_does_not_reactivate_container_pdf(self):
        papers = {
            "p1": _paper(title="Quantum Gravity Overview", authors=[("A", "Alpha")], doi="10.15446/hys", pdf_hash="h1"),
            "p2": _paper(title="Medieval Ceramic Pottery", authors=[("B", "Beta")], doi="10.15446/hys", pdf_hash="h1"),
            "p3": _paper(
                title="Tropical Rain Forest Ants", authors=[("C", "Gamma")], doi="10.15446/hys", pdf_hash="h1"
            ),
            "p4": _paper(title="Solar Panel Efficiency", authors=[("D", "Delta")], doi="10.1000/real", pdf_hash="h1"),
        }
        dataset = PDData(papers, name="poison_pdf", mode="inference")
        assert "h1" in dataset.multi_doi_pdf_hashes

    def test_nondoi_container_pdf_ignores_noisy_pdf_extractors(self):
        papers = {
            "e1": _paper(
                title="Quantum Gravity Overview", authors=[("A", "Alpha")], source="Grobid", pdf_hash="single_paper"
            ),
            "e2": _paper(
                title="Medieval Ceramic Pottery",
                authors=[("B", "Beta")],
                source="ScienceParseMerged",
                pdf_hash="single_paper",
            ),
            "e3": _paper(
                title="Tropical Rain Forest Ants",
                authors=[("C", "Gamma")],
                source="MergedPDFExtraction",
                pdf_hash="single_paper",
            ),
        }
        dataset = PDData(papers, name="noisy_pdf", mode="inference")
        assert "single_paper" not in dataset.multi_doi_pdf_hashes

    def test_allow_merge_distinct_ids_true_opts_out_in_constraints(self):
        from s2apler.data import _BlockConstraints

        papers = {
            "a": _paper(title="Same Work", source="Wiley", source_id="w1", allow_merge_distinct_ids=True),
            "b": _paper(title="Same Work", source="Wiley", source_id="w2", allow_merge_distinct_ids=True),
        }
        dataset = PDData(papers, name="opt_out", mode="inference")
        assert dataset.get_constraint("a", "b") is None
        bc = _BlockConstraints(dataset, ["a", "b"])
        assert np.isnan(bc.values(np.array([0]), np.array([1]), True)[0])

    def test_raw_string_and_nonfinite_years_handled_safely(self):
        from s2apler.data import _year

        papers = {
            "a": _paper(title="Short", authors=[("A", "Alpha")], year=2010, doi="10.1000/a"),
            "b": _paper(title="Short", authors=[("B", "Beta")], year=2020, doi="10.1000/b"),
        }
        dataset = PDData(papers, name="years", mode="inference")
        assert _year(dataset.papers["a"]._replace(year="2015")) == 2015
        assert _year(dataset.papers["a"]._replace(year=True)) == 0
        assert _year(dataset.papers["a"]._replace(year=float("nan"))) == 0
        assert _year(dataset.papers["a"]._replace(year=float("inf"))) == 0

    def test_integer_precomputed_dists_do_not_overflow_during_refinement(self):
        papers = {
            "a": _paper(title="Collections", source="UChicago", source_id="1", doi="10.1086/1", year=1910),
            "b": _paper(title="Collections", source="UChicago", source_id="2", doi="10.1086/2", year=1920),
        }
        dataset = PDData(papers, name="int_dists", mode="inference")
        clusterer = Clusterer(FeaturizationInfo(), None, n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        clusters, _ = clusterer.predict({"b": ["a", "b"]}, dataset, dists={"b": np.array([0], dtype=np.uint8)})
        assert {frozenset(g) for g in clusters.values()} == {frozenset({"a"}), frozenset({"b"})}

    def test_incremental_ignores_absent_seed_ids_and_respects_multi_block_timo(self):
        from s2apler.timo.interface import Instance, Predictor, PredictorConfig

        papers = {
            "a1": _paper(title="Block A Paper", authors=[("A", "Alpha")], block="ba", source="Crossref"),
            "a2": _paper(title="Block A Paper", authors=[("A", "Alpha")], block="ba", source="MAG"),
            "b1": _paper(title="Block B Paper", authors=[("B", "Beta")], block="bb", source="Crossref"),
            "b2": _paper(title="Block B Paper", authors=[("B", "Beta")], block="bb", source="MAG"),
        }
        dataset = PDData(
            {k: dict(v) for k, v in papers.items()},
            name="absent_seed",
            mode="inference",
            cluster_seeds={"a1": {"a2": "require", "missing_id": "require"}},
        )
        clusterer = Clusterer(FeaturizationInfo(), _ConstantClassifier(0.05), n_jobs=1)
        clusterer.set_params({"eps": 0.5})
        out = clusterer.predict_incremental(["a1", "a2"], dataset)
        assert {frozenset(g) for g in out.values()} == {frozenset({"a1", "a2"})}

        # Multi-block TIMO incremental request must never merge unrelated blocks.
        predictor = object.__new__(Predictor)
        predictor._config = PredictorConfig(n_jobs=1)
        predictor.clusterer = clusterer
        inst = Instance(
            papers={k: {"sourced_paper_id": k, **v} for k, v in papers.items()},
            cluster_seeds={"a1": {"a2": "require"}},
        )
        pred = predictor.predict_one(inst).prediction
        groups = {frozenset(g) for g in pred.values()}
        assert frozenset({"a1", "a2"}) in groups
        assert frozenset({"b1", "b2"}) in groups

    def test_python_featurizer_avoids_shared_global_dataset_mutation(self):
        from s2apler.featurizer import many_pairs_featurize

        ds1 = PDData(
            {"1": _paper(title="First Paper"), "2": _paper(title="First Paper")},
            name="ds1",
            mode="inference",
        )
        ds2 = PDData(
            {"3": _paper(title="Second Paper"), "4": _paper(title="Second Paper")},
            name="ds2",
            mode="inference",
        )
        f1, _ = many_pairs_featurize([("1", "2", 0)], ds1, FeaturizationInfo(), n_jobs=1, backend="python")
        f2, _ = many_pairs_featurize([("3", "4", 0)], ds2, FeaturizationInfo(), n_jobs=1, backend="python")
        assert f1.shape[0] == 1 and f2.shape[0] == 1
