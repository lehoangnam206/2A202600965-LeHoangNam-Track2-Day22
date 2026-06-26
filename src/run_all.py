"""
Run all lab steps in order, or run one selected step.

Usage:
    python run_all.py
    python run_all.py --step 1
    python run_all.py --step 3
"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


STEPS = {
    1: ("Step 1: LangSmith RAG Pipeline", "01_langsmith_rag_pipeline"),
    2: ("Step 2: Prompt Hub & A/B Routing", "02_prompt_hub_ab_routing"),
    3: ("Step 3: RAGAS Evaluation", "03_ragas_evaluation"),
    4: ("Step 4: Guardrails AI Validators", "04_guardrails_validator"),
}


def run_step(step_num: int):
    title, module_name = STEPS[step_num]
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")
    try:
        module = importlib.import_module(module_name)
        module.main()
        print(f"\nPASS: {title}")
        return True
    except SystemExit as exc:
        if exc.code != 0:
            print(f"\nSTOPPED: {title} (missing config or error)")
        return exc.code == 0
    except Exception as exc:
        print(f"\nERROR: {title}: {exc}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run Day22 Lab: LangSmith + Prompt Versioning + RAGAS + Guardrails"
    )
    parser.add_argument(
        "--step",
        type=int,
        choices=[1, 2, 3, 4],
        help="Run only the selected step (1-4)",
    )
    args = parser.parse_args()

    steps_to_run = [args.step] if args.step else list(STEPS.keys())
    results = {}

    for step_num in steps_to_run:
        success = run_step(step_num)
        results[step_num] = success
        if not success and not args.step:
            print(f"\nStopped because step {step_num} failed.")
            break

    print(f"\n{'=' * 60}")
    print("  Summary")
    print(f"{'=' * 60}")
    for step_num, success in results.items():
        title = STEPS[step_num][0]
        status = "PASS" if success else "FAIL"
        print(f"  {status}  {title}")


if __name__ == "__main__":
    main()
