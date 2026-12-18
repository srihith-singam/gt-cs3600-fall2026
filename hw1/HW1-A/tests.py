"""
Grading harness for the Monster Evidence (Bayesian creature-hunting) homework section.

`test_all_configs()` is the primary entry point -- runnable by students as a sanity check, and
used by the instructor autograder (against hidden seeds/configs) for the real grade. It thresholds
each of a solution's 6 returned probabilities at 0.5 against the environment's true sampled state
(env.get_ground_truth(), grading-only -- see helpers.py), and reports accuracy averaged over many
(config, seed) runs.

Accuracy alone is a deceptive signal here: most variables have a low prior (~0.03-0.3), so a
trivial solution that always predicts False regardless of evidence would already score well just
from class imbalance, without doing any real inference. To catch that, test_all_configs() also
computes a "prior-only" baseline -- the marginal probabilities implied by infos['cpts'] alone,
completely ignoring any evidence -- over the same runs, and scores a solution by how far its
accuracy beats that baseline, not by absolute accuracy.

Grading is continuous, not pass/fail: a solution that barely beats the baseline (e.g. one that
only reads the starting room and never explores -- the per-room Noisy-OR item-placement model
means even one room is legitimately informative, so this clears a low bar) should earn some
credit, but nowhere near what a solution that explores thoroughly earns. `min_margin_over_baseline`
is the floor below which `score` is 0; `target_margin_over_baseline` is the margin at or above
which `score` saturates at 1.0; between the two, `score` is linear in the margin.
"""

from helpers import CreatureTextWorldExpressEnv

VARIABLE_NAMES = ("gremlin", "goblin", "orc", "invisible_hobbit", "hell", "middle_earth")

DEFAULT_TEST_CONFIGS = [
    "numLocations=8,includeDoors=0,numDistractorItems=0",
    "numLocations=6,includeDoors=0,numDistractorItems=0",
]

# NOTE on sample size: the margin-over-baseline check below is noisy at small sample sizes -- a
# genuinely correct solution's true advantage over the baseline seems to be roughly 0.05-0.08 (see
# empirical checks during development), but at only ~60 runs that can measure as low as ~0.03 by
# chance alone. These defaults (2 configs x 40 seeds = 80 runs) are a reasonable balance for an
# interactive student-facing sanity check; the instructor autograder should use a larger `seeds`
# list (100+ per config) against hidden configs for the actual grade, where the margin is much
# more reliably measured.
DEFAULT_SEEDS = list(range(40))


def _check_probabilities_format(probabilities):
    """Basic structural sanity check on whatever run_agent() returned."""
    if not isinstance(probabilities, dict):
        raise TypeError(f"run_agent() must return a dict, got {type(probabilities)}")
    missing = set(VARIABLE_NAMES) - set(probabilities.keys())
    if missing:
        raise ValueError(f"run_agent() result is missing keys: {missing}")
    for name in VARIABLE_NAMES:
        value = probabilities[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeError(f"probabilities['{name}'] must be a number, got {type(value)}")
        if not (0.0 <= value <= 1.0):
            raise ValueError(
                f"probabilities['{name}'] = {value} is not a valid probability (must be in [0, 1])"
            )


def _prior_only_probabilities(cpts):
    """A trivial baseline predictor that ignores all gathered evidence and just returns the
    marginal probabilities implied by infos['cpts'] alone (i.e. what you'd predict having explored
    zero rooms). Used to make sure a passing solution is actually using the evidence it gathers,
    not just coasting on class imbalance in the priors."""
    hell_p = cpts["hell_prior"]
    me_p = cpts["middle_earth_prior"]

    gremlin_p = (
        hell_p * cpts["creature_cpt"]["gremlin"][True]
        + (1 - hell_p) * cpts["creature_cpt"]["gremlin"][False]
    )
    invisible_hobbit_p = (
        me_p * cpts["creature_cpt"]["invisible_hobbit"][True]
        + (1 - me_p) * cpts["creature_cpt"]["invisible_hobbit"][False]
    )
    goblin_p = 0.0
    orc_p = 0.0
    for hell in (True, False):
        for middle_earth in (True, False):
            p_hm = (hell_p if hell else 1 - hell_p) * (me_p if middle_earth else 1 - me_p)
            goblin_p += p_hm * cpts["creature_cpt"]["goblin"][(hell, middle_earth)]
            orc_p += p_hm * cpts["creature_cpt"]["orc"][(hell, middle_earth)]

    return {
        "hell": hell_p, "middle_earth": me_p,
        "gremlin": gremlin_p, "goblin": goblin_p, "orc": orc_p,
        "invisible_hobbit": invisible_hobbit_p,
    }


def test_all_configs(
    run_agent,
    configs=None,
    seeds=None,
    min_accuracy=0.55,
    min_margin_over_baseline=0.03,
    target_margin_over_baseline=0.15,
    verbose=True,
):
    """
    Runs `run_agent` across every (config, seed) combination, thresholds each of its 6 returned
    probabilities at 0.5 against the environment's true ground truth (env.get_ground_truth()), and
    reports per-variable accuracy averaged over every run -- alongside the same accuracy for a
    trivial "ignore all evidence, just use the priors" baseline computed over the identical runs.

    `score` (0.0-1.0) is a continuous function of `margin = overall_accuracy -
    overall_baseline_accuracy`:
      - 0.0 if `total_runs == 0`, or `overall_accuracy < min_accuracy` (a low absolute floor --
        this alone does not imply correctness, given class imbalance -- see module docstring), or
        `margin < min_margin_over_baseline`,
      - 1.0 (saturating) once `margin >= target_margin_over_baseline`,
      - linear in `margin` in between.
    A real homework grade should scale `score` by however many points this section is worth (e.g.
    `score * 35`), rather than treating it as pass/fail.

    Returns a dict: {"accuracy": {...}, "baseline_accuracy": {...}, "overall_accuracy": float,
    "overall_baseline_accuracy": float, "margin": float, "score": float, "num_runs": int}.
    """
    configs = configs if configs is not None else DEFAULT_TEST_CONFIGS
    seeds = seeds if seeds is not None else DEFAULT_SEEDS

    env = CreatureTextWorldExpressEnv(envStepLimit=100)

    correct = {name: 0 for name in VARIABLE_NAMES}
    baseline_correct = {name: 0 for name in VARIABLE_NAMES}
    total_runs = 0
    format_errors = 0

    for game_params in configs:
        env.load(gameName="coin", gameParams=game_params)
        for seed in seeds:
            obs, infos = env.reset(seed=seed, gameFold="train")
            truth = env.get_ground_truth()

            baseline_probabilities = _prior_only_probabilities(infos["cpts"])
            for name in VARIABLE_NAMES:
                if (baseline_probabilities[name] > 0.5) == truth[name]:
                    baseline_correct[name] += 1

            try:
                probabilities = run_agent(env, obs, infos)
                _check_probabilities_format(probabilities)
            except Exception as e:
                format_errors += 1
                if verbose:
                    print(
                        f"  [config={game_params!r} seed={seed}] run_agent() raised or returned "
                        f"invalid output: {e}"
                    )
                continue

            total_runs += 1
            for name in VARIABLE_NAMES:
                if (probabilities[name] > 0.5) == truth[name]:
                    correct[name] += 1

    total_attempts = len(configs) * len(seeds)
    accuracy = {
        name: (correct[name] / total_runs if total_runs > 0 else 0.0) for name in VARIABLE_NAMES
    }
    # Baseline is computed over every attempted run (it can't fail/raise), not just successful ones.
    baseline_accuracy = {name: baseline_correct[name] / total_attempts for name in VARIABLE_NAMES}

    overall_accuracy = sum(accuracy.values()) / len(VARIABLE_NAMES) if total_runs > 0 else 0.0
    overall_baseline_accuracy = sum(baseline_accuracy.values()) / len(VARIABLE_NAMES)
    margin = overall_accuracy - overall_baseline_accuracy

    if total_runs == 0 or overall_accuracy < min_accuracy or margin < min_margin_over_baseline:
        score = 0.0
    else:
        score = (margin - min_margin_over_baseline) / (
            target_margin_over_baseline - min_margin_over_baseline
        )
        score = min(1.0, score)

    if verbose:
        ran_msg = f"Ran {total_runs} / {total_attempts} (config, seed) combinations successfully"
        if format_errors:
            ran_msg += f" ({format_errors} failed with an error or malformed output)"
        print(ran_msg + ".")
        print(f"{'variable':<14}{'accuracy':>10}{'baseline':>12}")
        for name in VARIABLE_NAMES:
            print(f"{name:<14}{accuracy[name]:>10.3f}{baseline_accuracy[name]:>12.3f}")
        print(f"{'overall':<14}{overall_accuracy:>10.3f}{overall_baseline_accuracy:>12.3f}")
        print(
            f"margin over baseline: {margin:.3f}  "
            f"(0 credit below {min_margin_over_baseline:.2f}, full credit at/above "
            f"{target_margin_over_baseline:.2f})"
        )
        print(f"score: {score:.3f}  (fraction of this section's points earned)")

    return {
        "accuracy": accuracy,
        "baseline_accuracy": baseline_accuracy,
        "overall_accuracy": overall_accuracy,
        "overall_baseline_accuracy": overall_baseline_accuracy,
        "margin": margin,
        "score": score,
        "num_runs": total_runs,
    }
