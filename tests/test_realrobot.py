"""The real-robot numbers of the paper from the released per-rollout table in results/realrobot/."""
import itertools
import math

from nwyt.paper import realrobot


def test_real_robot_numbers_match_the_paper():
    assert realrobot.check() == []
    assert [realrobot.failures(phase) for phase in realrobot.PHASES] == [(16, 96), (4, 96), (10, 96)]
    assert realrobot.numbers()["approach minus grasp"] == "+12.5 pp [3.9, 21.6], p 0.008"


def test_the_table_holds_the_full_design_and_the_unperturbed_rollouts():
    assert realrobot.design() == []
    rows = realrobot.rollouts()
    assert len(rows) == 292 and len(realrobot.perturbed()) == 288
    unperturbed = [r for r in rows if r["perturbation"] == "none"]
    assert sorted(r["task"] for r in unperturbed) == sorted(realrobot.TASKS)
    assert len({r["video"] for r in rows}) == len(rows)


def test_exact_permutation_test_against_enumeration():
    # three strata; per stratum the outcomes of group a, then those of group b (1: failure)
    strata = (((1, 1, 0), (0, 0, 0)), ((1, 0, 0), (1, 0, 0)), ((1, 1, 1), (0, 1, 0)))
    observed = sum(sum(a) - sum(b) for a, b in strata)
    as_large = total = 0
    splits = [[(c, tuple(i for i in range(6) if i not in c)) for c in itertools.combinations(range(6), 3)]
              for _ in strata]
    for choice in itertools.product(*splits):
        d = sum(sum((a + b)[i] for i in in_a) - sum((a + b)[i] for i in in_b)
                for (a, b), (in_a, in_b) in zip(strata, choice))
        as_large += abs(d) >= abs(observed)
        total += 1
    p = realrobot.exact_permutation_p([(sum(a), len(a), sum(b), len(b)) for a, b in strata])
    assert total == 20 ** 3 and math.isclose(p, as_large / total)


def test_a_stratum_without_failures_does_not_change_the_test():
    strata = [(2, 3, 0, 3), (1, 3, 1, 3)]
    assert realrobot.exact_permutation_p(strata) == realrobot.exact_permutation_p(strata + [(0, 3, 0, 3)])
    assert realrobot.exact_permutation_p([(0, 3, 0, 3)]) == 1.0


def test_wilson_and_newcombe_intervals():
    # Newcombe (1998), Statistics in Medicine 17, 873-890: 56/70 against 48/80, method 10
    d, low, high = realrobot.newcombe(56, 70, 48, 80)
    assert float(d) == 0.2 and round(low, 4) == 0.0524 and round(high, 4) == 0.3339
    rate, low, high = realrobot.wilson(0, 36)
    assert rate == 0.0 and abs(low) < 1e-12 and math.isclose(high, realrobot.Z ** 2 / (36 + realrobot.Z ** 2))


def test_half_up_rounding_of_the_exact_value():
    assert realrobot.half_up(100 * (realrobot.Fraction(16, 96) - realrobot.Fraction(10, 96))) == "6.3"
    assert realrobot.half_up(-0.04) == "0.0" and realrobot.signed("0.0") == "0.0"
    assert realrobot.format_p(0.0078) == "0.008" and realrobot.format_p(0.0762) == "0.08"
