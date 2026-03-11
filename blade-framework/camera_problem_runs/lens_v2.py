"""
V2: Larger population, diverse mutations, tighter timeout,
    with domain-aware lens optimisation context.
"""
from math import lcm
import os
import sys

# Ensure the blade-framework root is on sys.path
_FRAMEWORK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _FRAMEWORK_ROOT not in sys.path:
    sys.path.insert(0, _FRAMEWORK_ROOT)

from iohblade.experiment import Experiment
from iohblade.methods import LLaMEA, RandomSearch
from iohblade.loggers import ExperimentLogger
from iohblade.loggers.base import RunLogger
from contextual_lens_problem import ContextualLensOptimisation
from config import get_llm, get_n_jobs

# Set this to True to enable verbose debugging output
DEBUG = os.getenv("BLADE_DEBUG", "false").lower() == "true"
if DEBUG:
    print("\n" + "="*60)
    print("DEBUG MODE ENABLED: Detailed LLaMEA logs will be printed.")
    print("="*60 + "\n")

class DebugRunLogger(RunLogger):
    """A RunLogger that prints conversation prompts for debugging."""
    def log_conversation(self, role, content, cost=0.0, tokens=0):
        if DEBUG:
            print(f"\n{'='*20} DEBUG: CONVERSATION ({role}) {'='*20}")
            print(f"Content:\n{content}")
            print(f"{'='*60}\n")
        super().log_conversation(role, content, cost, tokens)

    def log_individual(self, individual):
        if DEBUG:
            print(f"\n{'*'*20} DEBUG: INDIVIDUAL EVALUATED {'*'*20}")
            print(f"Name: {individual.name}")
            print(f"Score: {individual.fitness}")
            print(f"Feedback: {individual.feedback}")
            if individual.error:
                print(f"Error: {individual.error}")
            print(f"Code:\n{individual.code}")
            print(f"{'*'*60}\n")
        super().log_individual(individual)

class DebugExperimentLogger(ExperimentLogger):
    """An ExperimentLogger that uses DebugRunLogger."""
    def _create_run_logger(self, run_name, budget, progress_cb):
        return DebugRunLogger(
            name=run_name,
            root_dir=self.dirname,
            budget=budget,
            progress_callback=progress_cb,
        )

# Metadata for the run selector
RUN_META = {
    "name": "Lens V2",
    "description": "LLaMEA with large population and domain-aware mutations (context)",
    "context": True,
    "version": "v2",
}


def configure_run(llm, n_jobs):
    """
    Return a fully configured Experiment ready to be called.

    Args:
        llm: Pre-initialized LLM instance from config.
        n_jobs: Worker count from config.

    Returns:
        iohblade.experiment.Experiment instance.
    """
    budget = 50

    RS = RandomSearch(llm, budget=budget, name="RS_baseline")

    mutation_prompts = [
        # Small refinement — tweak parameters, fix bugs
        "Refine the strategy of the selected algorithm to improve it.",
        # Exploration — force the LLM to try something structurally new
        "Generate a new algorithm that is different from the "
        "algorithms you have tried before.",
        # Simplification — sometimes less is more
        "Refine and simplify the selected algorithm to improve it.",
        # Domain-aware — nudge toward optics-specific strategies
        "The lens design landscape is highly multimodal with many "
        "infeasible regions. Refine the algorithm to better handle "
        "discrete glass material parameters and avoid local optima.",
    ]

    llamea = LLaMEA(
        llm,
        budget=budget,
        name="LLaMEA_v2",
        n_parents=4,
        n_offspring=12,
        elitism=False,
        mutation_prompts=mutation_prompts,
    )

    training_seeds = [(s,) for s in range(1, 6)]
    test_seeds = [(s,) for s in range(6, 16)]

    lens_problem = ContextualLensOptimisation(
        training_instances=training_seeds,
        test_instances=test_seeds,
        budget_factor=2000,
        eval_timeout=60,
        name="DoubleGauss_v2",
    )

    os.makedirs("results", exist_ok=True)
    LoggerClass = DebugExperimentLogger if DEBUG else ExperimentLogger
    logger = LoggerClass("results/lens_v2")

    return Experiment(
        methods=[llamea],
        problems=[lens_problem],
        runs=3,
        show_stdout=True,
        exp_logger=logger,
        budget=budget,
        n_jobs=n_jobs,
    )


if __name__ == "__main__":
    
    experiment = configure_run(get_llm(), n_jobs=1)

    print(f"Starting experiment: {RUN_META['name']} - {RUN_META['description']}")
    experiment()
