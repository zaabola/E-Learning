from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from app.models.schemas import (
    ConceptNode,
    EducationalKnowledgeGraph,
    FusedKnowledgeCluster,
    PrerequisiteEdge,
    ProvenancePointer,
)
from app.services.llm_client import qwen_client

logger = logging.getLogger(__name__)


def _slugify(name: str, fallback_idx: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return f"c_{slug[:28]}_{fallback_idx}" if slug else f"c_concept_{fallback_idx}"


def _is_substantive_cluster(cl: FusedKnowledgeCluster) -> bool:
    """
    Filters out tiny running page headers/footers (e.g. 'Page 2') and raw
    bibliography URL lists so substantive pedagogical sections dominate Stage 3.
    """
    txt = cl.synthesized_text.strip()
    if cl.token_count < 16 or len(txt) < 60:
        return False
    url_count = len(re.findall(r"https?://", txt))
    if url_count >= 2:
        return False
    if re.match(r"^références\b|^bibliographie\b|^references\b", txt, flags=re.IGNORECASE):
        return False
    return True


def _extract_heading_and_sentences(text: str, fallback_idx: int) -> Tuple[str, str, List[str]]:
    cleaned = re.sub(r"Groupe\s+Deepthinkers[^\n]*?Page\s+\d+\s*", "", text, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\[Complementary Source Details\]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Detect numbered section heading e.g. "1. Comprendre le phénomène 1.1 Définition" or first short title clause
    m = re.match(r"^((?:\d+(?:\.\d+)*\s+)?[A-ZÀ-ÖØ-Ý][^.!?:]{3,65})(?:[:.—-]\s*|\s+)(.+)$", cleaned)
    if m:
        title = m.group(1).strip()
        body = m.group(2).strip()
    else:
        words = cleaned.split()
        title = " ".join(words[:7]).strip(" .,;:•") or f"Section {fallback_idx}"
        body = cleaned

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if len(s.strip()) > 15]
    definition = " ".join(sents[:2]) if sents else body[:280]
    examples = sents[2:4] if len(sents) > 2 else []
    return title[:75], definition[:360], [ex[:220] for ex in examples]


def _build_deterministic_concepts_from_clusters(
    ranked_clusters: List[FusedKnowledgeCluster],
    max_concepts: int = 6,
) -> Tuple[List[ConceptNode], List[PrerequisiteEdge]]:
    """
    Guarantees that even if a small local 3B LLM truncates JSON or omits concepts,
    every substantive cluster from the uploaded document is converted into a rich,
    citation-locked ConceptNode with sequential prerequisite scaffolding.
    """
    selected = ranked_clusters[:max_concepts]
    # Order by earliest page/timestamp progression so chapters follow the document's natural structure
    selected.sort(
        key=lambda c: (
            c.provenance_pointers[0].page_number or 0,
            c.provenance_pointers[0].timestamp_start or 0.0,
        )
    )

    concepts: List[ConceptNode] = []
    edges: List[PrerequisiteEdge] = []

    for idx, cl in enumerate(selected):
        title, definition, examples = _extract_heading_and_sentences(cl.synthesized_text, idx + 1)
        cid = _slugify(title, idx + 1)
        diff = min(5, 1 + (idx * 4) // max(len(selected), 1))
        contra_notes = [
            f"Discrepancy between {cf.source_a} and {cf.source_b} (NLI={cf.contradiction_score:.2f})"
            for cf in cl.contradictions
        ]
        concepts.append(
            ConceptNode(
                concept_id=cid,
                name=title,
                formal_definition=definition,
                formulas_latex=[],
                concrete_examples=examples,
                difficulty_level=diff,
                importance_score=cl.importance_score,
                source_cluster_ids=[cl.cluster_id],
                citations=list(cl.provenance_pointers),
                contradiction_notes=contra_notes,
            )
        )
        if idx > 0:
            edges.append(
                PrerequisiteEdge(
                    source_concept_id=concepts[idx - 1].concept_id,
                    target_concept_id=cid,
                    weight=0.9,
                    rationale="Sequential pedagogical progression in source document",
                )
            )

    return concepts, edges


def build_dag_topological_order(
    concepts: List[ConceptNode],
    edges: List[PrerequisiteEdge],
) -> Tuple[List[PrerequisiteEdge], List[str], int]:
    """
    Original Algorithmic DAG Builder:
    1. Builds directed prerequisite graph (prerequisite -> dependent concept).
    2. Detects any cycles via NetworkX and deterministically breaks each cycle
       by removing its lowest-weight edge.
    3. Computes difficulty- and importance-aware lexicographical topological sort
       so foundational concepts always precede advanced ones.
    """
    concept_map = {c.concept_id: c for c in concepts}
    g = nx.DiGraph()
    for c in concepts:
        g.add_node(c.concept_id)

    valid_edges: List[PrerequisiteEdge] = []
    for e in edges:
        if (
            e.source_concept_id in concept_map
            and e.target_concept_id in concept_map
            and e.source_concept_id != e.target_concept_id
        ):
            if not g.has_edge(e.source_concept_id, e.target_concept_id):
                g.add_edge(
                    e.source_concept_id,
                    e.target_concept_id,
                    weight=e.weight,
                    rationale=e.rationale,
                )
                valid_edges.append(e)

    cycles_broken = 0
    while not nx.is_directed_acyclic_graph(g):
        try:
            cycle = nx.find_cycle(g, orientation="original")
        except nx.NetworkXNoCycle:
            break
        weakest = min(
            cycle,
            key=lambda edge_tuple: float(g[edge_tuple[0]][edge_tuple[1]].get("weight", 1.0)),
        )
        g.remove_edge(weakest[0], weakest[1])
        valid_edges = [
            e
            for e in valid_edges
            if not (e.source_concept_id == weakest[0] and e.target_concept_id == weakest[1])
        ]
        cycles_broken += 1

    for c in concepts:
        c.prerequisites = sorted(list(g.predecessors(c.concept_id)))

    topo_order = list(
        nx.lexicographical_topological_sort(
            g,
            key=lambda cid: (
                concept_map[cid].difficulty_level,
                -concept_map[cid].importance_score,
                cid,
            ),
        )
    )
    return valid_edges, topo_order, cycles_broken


async def build_knowledge_graph(
    course_id: str,
    course_title: str,
    clusters: List[FusedKnowledgeCluster],
    focus_prompt: Optional[str] = None,
) -> EducationalKnowledgeGraph:
    """
    Stage 3: Transforms Stage 2 FusedKnowledgeClusters into a structured
    Educational Knowledge Graph (DAG). Filters out page headers/bibliography noise,
    queries Qwen LLM within a compact context budget, and deterministically anchors
    all concepts to the actual uploaded document clusters.
    """
    if not clusters:
        return EducationalKnowledgeGraph(
            course_id=course_id,
            title=course_title,
            concepts=[],
            edges=[],
            topological_order=[],
            cycles_broken=0,
        )

    substantive = [c for c in clusters if _is_substantive_cluster(c)]
    pool = substantive if len(substantive) >= 3 else clusters

    # Sort pool in document order and uniformly stride-sample up to 10 clusters spanning the ENTIRE document
    pool_ordered = sorted(
        pool,
        key=lambda c: (
            c.provenance_pointers[0].page_number or 0,
            c.provenance_pointers[0].timestamp_start or 0.0,
        ),
    )
    if len(pool_ordered) <= 10:
        ranked = pool_ordered
    else:
        step = (len(pool_ordered) - 1) / 9.0
        idxs = sorted({int(round(i * step)) for i in range(10)})
        ranked = [pool_ordered[i] for i in idxs]

    cluster_by_id = {c.cluster_id: c for c in clusters}

    formatted_clusters = []
    for cl in ranked:
        page_hint = cl.provenance_pointers[0].page_number
        loc = f"page={page_hint}" if page_hint else f"modality={cl.modalities[0].value}"
        clean_excerpt = re.sub(
            r"Groupe\s+Deepthinkers[^\n]*?Page\s+\d+\s*", "", cl.synthesized_text, flags=re.IGNORECASE
        ).strip()
        formatted_clusters.append(
            f"[CLUSTER_ID: {cl.cluster_id} | {loc}]\n{clean_excerpt[:380]}"
        )

    system_prompt = (
        "You are an educational knowledge architect. Extract 4 to 6 key concepts STRICTLY from the "
        "provided document clusters below. Do NOT use the course title if it differs from the clusters.\n"
        "Use the same language as the clusters.\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "concepts": [\n'
        "    {\n"
        '      "concept_id": "c_1",\n'
        '      "name": "Specific Section or Topic Name from Text",\n'
        '      "formal_definition": "2-sentence summary of facts strictly from the cluster",\n'
        '      "formulas_latex": [],\n'
        '      "concrete_examples": ["Real case, law, or statistic from the cluster"],\n'
        '      "difficulty_level": 1,\n'
        '      "source_cluster_ids": ["cl_..."]\n'
        "    }\n"
        "  ],\n"
        '  "edges": [\n'
        '    {"source_concept_id": "c_1", "target_concept_id": "c_2", "weight": 0.9, "rationale": "builds on"}\n'
        "  ]\n"
        "}"
    )

    user_prompt = "Document Clusters:\n\n" + "\n\n---\n\n".join(formatted_clusters)
    if focus_prompt:
        user_prompt = f"Focus Prompt: {focus_prompt}\n\n" + user_prompt

    raw_concepts: List[Dict[str, Any]] = []
    raw_edges: List[Dict[str, Any]] = []
    try:
        data = await qwen_client.chat_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=1000,
        )
        for key in ("concepts", "Concepts", "nodes", "topics", "items"):
            val = data.get(key)
            if isinstance(val, list) and len(val) > 0:
                raw_concepts = val
                break
        for ekey in ("edges", "Edges", "prerequisites", "links"):
            eval_list = data.get(ekey)
            if isinstance(eval_list, list):
                raw_edges = eval_list
                break
    except Exception as exc:
        logger.warning("LLM KG JSON extraction fallback triggered: %s", exc)

    concepts: List[ConceptNode] = []
    seen_ids: Dict[str, str] = {}

    for idx, rc in enumerate(raw_concepts):
        if not isinstance(rc, dict):
            continue
        name = str(rc.get("name") or rc.get("title") or "").strip()
        defn = str(rc.get("formal_definition") or rc.get("definition") or rc.get("description") or "").strip()
        if not name or not defn:
            continue

        raw_cid = str(rc.get("concept_id") or rc.get("id") or "").strip()
        cid = _slugify(raw_cid or name, idx + 1)
        if raw_cid:
            seen_ids[raw_cid] = cid
        seen_ids[cid] = cid

        src_cids = [c for c in rc.get("source_cluster_ids", []) if c in cluster_by_id]
        if not src_cids:
            src_cids = [ranked[min(idx, len(ranked) - 1)].cluster_id]

        citations: List[ProvenancePointer] = []
        seen_prov = set()
        contra_notes: List[str] = []
        imp_scores: List[float] = []

        for scid in src_cids:
            cl = cluster_by_id[scid]
            imp_scores.append(cl.importance_score)
            for p in cl.provenance_pointers:
                key = (p.source_id, p.page_number, p.slide_number, p.timestamp_start)
                if key not in seen_prov:
                    citations.append(p)
                    seen_prov.add(key)
            for cf in cl.contradictions:
                contra_notes.append(
                    f"Discrepancy between {cf.source_a} and {cf.source_b} (NLI={cf.contradiction_score:.2f})"
                )

        diff = min(max(int(rc.get("difficulty_level", idx + 1)), 1), 5)
        concepts.append(
            ConceptNode(
                concept_id=cid,
                name=name,
                formal_definition=defn,
                formulas_latex=[str(f) for f in rc.get("formulas_latex", []) if str(f).strip()],
                concrete_examples=[str(ex) for ex in rc.get("concrete_examples", []) if str(ex).strip()],
                difficulty_level=diff,
                importance_score=round(sum(imp_scores) / max(len(imp_scores), 1), 4),
                source_cluster_ids=src_cids,
                citations=citations,
                contradiction_notes=list(dict.fromkeys(contra_notes)),
            )
        )

    edges: List[PrerequisiteEdge] = []
    for re_item in raw_edges:
        if not isinstance(re_item, dict):
            continue
        s_id = seen_ids.get(str(re_item.get("source_concept_id", "")).strip())
        t_id = seen_ids.get(str(re_item.get("target_concept_id", "")).strip())
        if s_id and t_id and s_id != t_id:
            edges.append(
                PrerequisiteEdge(
                    source_concept_id=s_id,
                    target_concept_id=t_id,
                    weight=float(re_item.get("weight", 0.85)),
                    rationale=str(re_item.get("rationale", "")),
                )
            )

    # Guarantee broad coverage across the whole document (up to 8 concepts, preserving LLM nodes + filling gaps)
    if len(concepts) < 3:
        logger.info("Supplementing KG with deterministic document cluster concepts (got %d from LLM)", len(concepts))
        concepts, edges = _build_deterministic_concepts_from_clusters(ranked, max_concepts=min(8, len(ranked)))
    else:
        covered_cluster_ids = {cid for c in concepts for cid in c.source_cluster_ids}
        uncovered = [cl for cl in ranked if cl.cluster_id not in covered_cluster_ids]
        if len(concepts) < 4 and uncovered:
            extra_concepts, _ = _build_deterministic_concepts_from_clusters(
                uncovered, max_concepts=min(8 - len(concepts), len(uncovered))
            )
            existing_cids = {c.concept_id for c in concepts}
            for ec in extra_concepts:
                if ec.concept_id in existing_cids:
                    ec.concept_id = f"{ec.concept_id}_{len(concepts) + 1}"
                existing_cids.add(ec.concept_id)
                concepts.append(ec)
        if not edges and len(concepts) >= 2:
            for i in range(1, len(concepts)):
                edges.append(
                    PrerequisiteEdge(
                        source_concept_id=concepts[i - 1].concept_id,
                        target_concept_id=concepts[i].concept_id,
                        weight=0.85,
                        rationale="Sequential progression",
                    )
                )

    valid_edges, topo_order, cycles_broken = build_dag_topological_order(concepts, edges)

    # Derive true document title from first concept if course_title was a generic placeholder
    effective_title = course_title
    if "demo course" in course_title.lower() and concepts:
        effective_title = concepts[0].name

    return EducationalKnowledgeGraph(
        course_id=course_id,
        title=effective_title,
        concepts=concepts,
        edges=valid_edges,
        topological_order=topo_order,
        cycles_broken=cycles_broken,
    )
