"""
Reproducible Evaluation & Ablation CLI Harness for EduCast AI.
Runs:
  - Ablation 1: Naive Concatenation vs. Stage 2 Cross-Modal Semantic Fusion
  - Ablation 2: Without Critic vs. With Stage 4 Verification/Critic Agent (when LLM configured)
  - Ablation 3: Unordered vs. Stage 3 DAG Prerequisite Planner (when LLM configured)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.api.evaluation import run_course_ablations  # noqa: E402
from app.models.schemas import AblationRunRequest, LanguageCode  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run EduCast AI experimental ablations")
    parser.add_argument("--course-id", required=True, help="Target course_id in SQLite DB")
    parser.add_argument("--language", default="en", choices=["en", "fr", "ar"])
    parser.add_argument("--output", default="", help="Optional JSON output path")
    args = parser.parse_args()

    req = AblationRunRequest(
        course_id=args.course_id,
        language=LanguageCode(args.language),
        run_fusion_ablation=True,
        run_critic_ablation=True,
        run_dag_ablation=True,
    )
    report = await run_course_ablations(req)
    formatted = json.dumps(report, indent=2, ensure_ascii=False)
    print(formatted)
    if args.output:
        Path(args.output).write_text(formatted, encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
