from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.models.schemas import (
    ConceptNode,
    EducationalKnowledgeGraph,
    EmotionTag,
    ExtractedUnit,
    LanguageCode,
    Modality,
    PrerequisiteEdge,
    ProvenancePointer,
    SpeakerRole,
    VerifiedDialogueTurn,
)
from app.pipeline.stage1_perception.documents import extract_pdf, extract_text_file
from app.pipeline.stage1_perception.visual_ocr import run_ocr
from app.pipeline.stage2_fusion.engine import run_naive_concatenation_baseline, run_stage2_fusion
from app.pipeline.stage3_knowledge.graph_builder import build_dag_topological_order
from app.pipeline.stage4_agents.critic import (
    compute_dag_prerequisite_violation_rate,
    score_turn_groundedness,
)
from app.pipeline.stage5_tts.synthesizer import synthesize_episode_turns


def _create_sample_pdf(path: Path) -> Path:
    c = canvas.Canvas(str(path), pagesize=letter)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(72, 740, "Neural Networks & Gradient Descent")
    c.setFont("Helvetica", 11)
    c.drawString(
        72,
        705,
        "Gradient descent updates model weights iteratively: theta = theta - alpha * grad(L).",
    )
    c.drawString(
        72,
        685,
        "Important takeaway: the learning rate alpha controls convergence stability.",
    )
    c.showPage()
    c.setFont("Helvetica-Bold", 16)
    c.drawString(72, 740, "Backpropagation Algorithm")
    c.setFont("Helvetica", 11)
    c.drawString(
        72,
        705,
        "Backpropagation applies the chain rule of calculus to compute exact gradients across layers.",
    )
    c.save()
    return path


def _create_sample_diagram_image(path: Path) -> Path:
    img = Image.new("RGB", (640, 220), color=(250, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 620, 200], outline=(24, 24, 40), width=3)
    draw.text((40, 50), "Gradient Descent Update Rule", fill=(20, 20, 40))
    draw.text((40, 100), "theta = theta - alpha * grad(L)", fill=(30, 60, 140))
    draw.text((40, 145), "Learning rate alpha = 0.01", fill=(40, 40, 40))
    img.save(path)
    return path


def test_stage1_pdf_and_ocr_real_extraction(tmp_path: Path) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "lecture.pdf")
    units = extract_pdf("crs_test", "src_pdf", pdf_path, "lecture.pdf")
    assert len(units) >= 2
    assert any(u.provenance.page_number == 1 for u in units)
    assert any(u.provenance.page_number == 2 for u in units)
    assert any(u.has_formula for u in units)

    img_path = _create_sample_diagram_image(tmp_path / "formula.png")
    ocr_text, bbox, conf = run_ocr(img_path)
    assert "gradient" in ocr_text.lower() or "theta" in ocr_text.lower()
    assert bbox is not None and len(bbox) == 4
    assert conf is not None and conf > 0.3


def test_stage2_fusion_dedup_alignment_and_contradiction(tmp_path: Path) -> None:
    note_a = tmp_path / "notes_a.txt"
    note_a.write_text(
        "# Gradient Descent\n\n"
        "Gradient descent updates parameters using theta = theta - alpha * grad(L). "
        "It is important to choose a moderate learning rate alpha such as 0.01 so loss converges smoothly.\n\n"
        "Backpropagation uses the chain rule to compute gradients from the output layer back to input weights.",
        encoding="utf-8",
    )
    note_b = tmp_path / "notes_b.txt"
    note_b.write_text(
        "Gradient descent updates parameters using theta = theta - alpha * grad(L). "
        "Choosing a moderate learning rate alpha such as 0.01 ensures smooth convergence.\n\n"
        "Backpropagation never uses the chain rule and only guesses random weight changes.",
        encoding="utf-8",
    )

    units_a = extract_text_file("crs_fuse", "src_a", note_a, "notes_a.txt")
    units_b = extract_text_file("crs_fuse", "src_b", note_b, "notes_b.txt")
    # Add a simulated speech unit aligned to the Gradient Descent visual/slide
    speech_unit = ExtractedUnit(
        unit_id="u_speech_1",
        course_id="crs_fuse",
        text="In today's lecture we derive the gradient descent update theta = theta - alpha * grad(L) with learning rate 0.01.",
        modality=Modality.AUDIO,
        provenance=ProvenancePointer(
            source_id="src_aud",
            source_file="lecture.mp3",
            modality=Modality.AUDIO,
            timestamp_start=10.0,
            timestamp_end=24.0,
        ),
        normalized_position=0.05,
        token_count=22,
        has_formula=True,
    )
    pdf_path = _create_sample_pdf(tmp_path / "slides.pdf")
    pdf_units = extract_pdf("crs_fuse", "src_pdf", pdf_path, "slides.pdf")

    all_units = units_a + units_b + pdf_units + [speech_unit]
    clusters, centroids, metrics = run_stage2_fusion("crs_fuse", all_units, detect_contradictions=True)
    _, naive_metrics = run_naive_concatenation_baseline("crs_fuse", all_units)

    assert len(clusters) < len(all_units), "Semantic fusion must deduplicate overlapping units"
    assert metrics.compression_ratio > 0.0
    assert metrics.compression_ratio > naive_metrics.compression_ratio
    assert metrics.cross_modal_alignments >= 1, "Speech segment must align to PDF slide"
    assert metrics.contradictions_flagged >= 1, "Conflicting backpropagation claim must be flagged by NLI"
    assert centroids.shape[0] == len(clusters)


def test_stage3_dag_cycle_breaking_and_topo_order() -> None:
    concepts = [
        ConceptNode(concept_id="c_calc", name="Chain Rule", formal_definition="Derivative of composition", difficulty_level=1, importance_score=0.9),
        ConceptNode(concept_id="c_gd", name="Gradient Descent", formal_definition="Iterative optimization", difficulty_level=2, importance_score=0.85),
        ConceptNode(concept_id="c_bp", name="Backpropagation", formal_definition="Gradient computation", difficulty_level=3, importance_score=0.95),
    ]
    edges = [
        PrerequisiteEdge(source_concept_id="c_calc", target_concept_id="c_bp", weight=0.95),
        PrerequisiteEdge(source_concept_id="c_gd", target_concept_id="c_bp", weight=0.90),
        # Deliberate weaker cycle edge to verify deterministic cycle breaking
        PrerequisiteEdge(source_concept_id="c_bp", target_concept_id="c_calc", weight=0.20),
    ]
    valid_edges, topo, cycles = build_dag_topological_order(concepts, edges)
    assert cycles == 1
    assert len(valid_edges) == 2
    assert topo.index("c_calc") < topo.index("c_bp")
    assert topo.index("c_gd") < topo.index("c_bp")


def test_stage4_critic_grounded_vs_hallucinated_turn() -> None:
    kg = EducationalKnowledgeGraph(
        course_id="crs_eval",
        title="Optimization",
        concepts=[
            ConceptNode(
                concept_id="c_gd",
                name="Gradient Descent",
                formal_definition="Gradient descent iteratively updates weights using theta = theta - alpha * grad(L).",
                formulas_latex=["\\theta = \\theta - \\alpha \\nabla L"],
                concrete_examples=["Using alpha = 0.01 reduces loss steadily."],
                difficulty_level=1,
            )
        ],
        edges=[],
        topological_order=["c_gd"],
    )
    evidence = [
        "Gradient descent iteratively updates model weights using theta = theta - alpha * grad(L). "
        "Using a learning rate alpha = 0.01 reduces loss steadily."
    ]
    grounded_turn = VerifiedDialogueTurn(
        turn_id="t1",
        chapter="Foundations",
        speaker=SpeakerRole.TEACHER,
        emotion=EmotionTag.EXPLAINING,
        text="Gradient descent iteratively updates model weights by subtracting alpha times the gradient of the loss, and an alpha of 0.01 helps loss converge steadily.",
        concept_ids=["c_gd"],
    )
    hallucinated_turn = VerifiedDialogueTurn(
        turn_id="t2",
        chapter="Foundations",
        speaker=SpeakerRole.TEACHER,
        emotion=EmotionTag.EXPLAINING,
        text="Gradient descent was invented in 1998 for quantum teleportation and always requires a learning rate of 4200.",
        concept_ids=["c_gd"],
    )

    g_good, contra_good, _ = score_turn_groundedness(grounded_turn, evidence, kg)
    g_bad, contra_bad, _ = score_turn_groundedness(hallucinated_turn, evidence, kg)

    assert g_good > g_bad + 0.25, f"Expected grounded ({g_good}) >> hallucinated ({g_bad})"
    assert contra_good < 0.5, f"Grounded turn had unexpected contradiction={contra_good}"
    assert contra_bad > contra_good, f"Expected hallucinated contra ({contra_bad}) > grounded ({contra_good})"
    assert compute_dag_prerequisite_violation_rate([grounded_turn], kg) == 0.0


def test_stage5_multilingual_tts_real_synthesis() -> None:
    turn = VerifiedDialogueTurn(
        turn_id="tts_smoke",
        chapter="Intro",
        speaker=SpeakerRole.TEACHER,
        emotion=EmotionTag.EXPLAINING,
        text="Welcome to EduCast AI! Today we explore gradient descent.",
    )
    out = asyncio.run(synthesize_episode_turns("ep_pytest_smoke", [turn], LanguageCode.EN))
    assert len(out) == 1
    _, url, dur = out[0]
    assert url.startswith("/media/audio/ep_pytest_smoke/")
    assert dur > 1.0
