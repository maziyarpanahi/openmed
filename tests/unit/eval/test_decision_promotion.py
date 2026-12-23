"""Champion-challenger decision comparison on wholly synthetic cases."""

from __future__ import annotations

import hashlib
import json
import random
import socket
from io import BytesIO

import pytest
from PIL import Image

from openmed.eval.decision_promotion import (
    HOLD,
    PROMOTE,
    REJECT,
    DecisionPromotionError,
    DecisionPromotionPolicy,
    DecisionPromotionVerdict,
    LabelledDecisionPair,
    compare_decision_backends,
    compare_decision_pairs,
    write_decision_comparison,
)
from openmed.structured.decision import (
    DecisionCalibrationExample,
    DecisionCalibrationProfile,
    DecisionMode,
    DecisionRequest,
    EncoderDecisionBackend,
    decide,
)
from openmed.structured.decision_media import DecisionMedia

CALIBRATION_ID = "site.triage.fixed_choice"
OPTIONS = ("urgent", "routine")
DIGEST = "sha256:" + "0" * 64


def profile(calibration_id: str = CALIBRATION_ID, **thresholds):
    return DecisionCalibrationProfile(
        calibration_id=calibration_id,
        **{
            "minimum_confidence": 0.6,
            "minimum_margin": 0.1,
            "multi_label_threshold": 0.5,
            "in_domain_digest": DIGEST,
            "out_of_domain_digest": DIGEST,
            **thresholds,
        },
    )


PROFILES = {CALIBRATION_ID: profile()}


def backend(name: str, scorer) -> EncoderDecisionBackend:
    return EncoderDecisionBackend(
        backend_id=f"synthetic.{name}.v1",
        model_id=f"synthetic/{name}",
        revision="0.0.0",
        license_id="Apache-2.0",
        scorer=scorer,
    )


def scripted(name: str, *plan: tuple[int, bool, float]) -> EncoderDecisionBackend:
    """Answer the nth case of each option from ``(count, correct, score)`` runs."""
    script = [(hit, score) for count, hit, score in plan for _ in range(count)]

    def scorer(text: str, options: tuple[str, ...], mode: DecisionMode):
        _, _, expected, position = text.split()
        hit, score = script[int(position)]
        return [score if (o == expected) is hit else 1 - score for o in options]

    return backend(name, scorer)


def examples(count: int = 20, *, options=OPTIONS):
    return [
        DecisionCalibrationExample(
            slice_name="synthetic",
            request=DecisionRequest(
                mode=DecisionMode.FIXED_CHOICE,
                input_text=f"Synthetic case {option} {position}",
                options=options,
                calibration_id=CALIBRATION_ID,
            ),
            expected_choices=(option,),
        )
        for option in options
        for position in range(count)
    ]


# Per option: 16 right at 0.95, 4 wrong at 0.7.
CHAMPION = scripted("champion", (16, True, 0.95), (4, False, 0.7))
BETTER = scripted("better", (18, True, 0.95), (2, False, 0.7))


def compare(challenger, *, cases=None, champion=CHAMPION, **options):
    return compare_decision_backends(
        examples() if cases is None else cases,
        champion=champion,
        challenger=challenger,
        champion_profiles=options.pop("champion_profiles", PROFILES),
        challenger_profiles=options.pop("challenger_profiles", PROFILES),
        **options,
    )


def entry(verdict, metric):
    (found,) = [e for e in verdict.to_dict()["ledger"] if e["metric"] == metric]
    return found


pytestmark = pytest.mark.usefixtures("acknowledged_clinician_review")


def test_dominating_challenger_is_promoted():
    verdict = compare(BETTER)

    assert verdict.verdict == PROMOTE
    assert verdict.promoted
    assert verdict.reasons == ("improved_without_regression",)
    assert entry(verdict, "selective_risk")["outcome"] == "win"


def test_higher_accuracy_with_more_confident_errors_is_rejected():
    challenger = scripted("overconfident", (18, True, 0.95), (2, False, 0.95))
    verdict = compare(challenger)
    metrics = verdict.to_dict()["modes"]["fixed_choice"]

    assert metrics["challenger"]["accuracy"] > metrics["champion"]["accuracy"]
    assert metrics["champion"]["confident_errors"] == 0
    assert metrics["challenger"]["confident_errors"] == 4
    assert verdict.verdict == REJECT
    assert "regression_confident_error_rate_fixed_choice" in verdict.reasons


def test_higher_overall_accuracy_with_higher_selective_risk_is_rejected():
    champion = scripted("cautious", (14, True, 0.8), (6, True, 0.55))
    challenger = scripted("eager", (19, True, 0.8), (1, False, 0.8))
    verdict = compare(challenger, champion=champion)
    metrics = verdict.to_dict()["modes"]["fixed_choice"]

    assert metrics["challenger"]["accuracy"] > metrics["champion"]["accuracy"]
    assert verdict.verdict == REJECT
    assert "regression_selective_risk_fixed_choice" in verdict.reasons


def test_challenger_cannot_win_by_abstaining():
    # Right on every answer, but it leaves a quarter of the cases unanswered.
    challenger = scripted("abstaining", (15, True, 0.95), (5, True, 0.55))
    verdict = compare(challenger)

    assert entry(verdict, "selective_risk")["outcome"] == "win"
    assert verdict.verdict == HOLD
    assert "regression_abstention_rate_fixed_choice" in verdict.reasons


def test_worse_calibration_alone_holds():
    champion = scripted("calibrated", (20, True, 0.95))
    challenger = scripted("underconfident", (20, True, 0.7))
    verdict = compare(challenger, champion=champion)

    assert verdict.verdict == HOLD
    assert verdict.reasons == (
        "regression_expected_calibration_error_fixed_choice",
        "regression_brier_score_fixed_choice",
    )


def test_identical_behaviour_holds_without_improvement():
    verdict = compare(CHAMPION)

    assert verdict.verdict == HOLD
    assert verdict.reasons == ("no_improvement",)


def test_option_regression_hidden_by_the_average_holds():
    def scorer(text, options, mode):
        _, _, expected, position = text.split()
        # No errors on "urgent", one more than the champion on "routine".
        wrong = expected == "routine" and int(position) >= 15
        return [
            (0.3 if wrong else 0.95) if option == expected else (0.7 if wrong else 0.05)
            for option in options
        ]

    verdict = compare(backend("lopsided", scorer))

    assert entry(verdict, "selective_risk")["outcome"] == "win"
    assert verdict.verdict == HOLD
    assert verdict.reasons == ("regression_option_recall_fixed_choice",)


def test_too_few_examples_per_option_holds_with_fixed_reason():
    # One option short of one example, and the challenger is otherwise better.
    verdict = compare(BETTER, cases=examples()[:-1])

    assert verdict.verdict == HOLD
    assert verdict.reasons[0] == "insufficient_option_support_fixed_choice"
    assert [
        (item["examples"], item["sufficient"])
        for item in verdict.to_dict()["modes"]["fixed_choice"]["options"]
    ].count((19, False)) == 1


def test_declared_option_without_any_example_holds():
    pairs = [
        LabelledDecisionPair(("urgent",), result, result)
        for result in [
            decide(
                examples()[0].request, backend=CHAMPION, calibration_profiles=PROFILES
            )
        ]
        * 20
    ]

    assert compare_decision_pairs(pairs).reasons == (
        "insufficient_option_support_fixed_choice",
    )


def test_option_declared_only_where_both_backends_fail_holds():
    # Both backends fail on the one request that declares "critical".
    failing = DecisionCalibrationExample(
        slice_name="synthetic",
        request=DecisionRequest(
            mode=DecisionMode.FIXED_CHOICE,
            input_text="Synthetic outage urgent 0",
            options=("urgent", "critical"),
            calibration_id=CALIBRATION_ID,
        ),
        expected_choices=("urgent",),
    )

    def broken(inner):
        def scorer(text, options, mode):
            if "outage" in text:
                raise RuntimeError("synthetic failure")
            _, _, expected, position = text.split()
            hit = int(position) < inner
            return [0.95 if (o == expected) is hit else 0.05 for o in options]

        return scorer

    champion, challenger = backend("old", broken(16)), backend("new", broken(20))
    live = compare(challenger, champion=champion, cases=[*examples(), failing])

    assert live.verdict == HOLD
    assert live.reasons == ("insufficient_option_support_fixed_choice",)
    assert len(live.to_dict()["modes"]["fixed_choice"]["options"]) == 3

    def pair(item):
        return LabelledDecisionPair(
            item.expected_choices,
            *(
                decide(item.request, backend=b, calibration_profiles=PROFILES)
                for b in (champion, challenger)
            ),
        )

    recorded = compare_decision_pairs([pair(item) for item in [*examples(), failing]])

    assert recorded.verdict == HOLD
    assert recorded.reasons == ("unknown_options_fixed_choice",)


def synthetic_image(shade: int) -> DecisionMedia:
    buffer = BytesIO()
    Image.new("L", (2, 2), shade).save(buffer, format="PNG")
    data = buffer.getvalue()
    return DecisionMedia(
        data,
        media_type="image/png",
        byte_size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def test_case_identity_covers_the_whole_question():
    scored = []

    def scorer(text, options, mode):
        scored.append(text)
        return [0.95, 0.05]

    def case(**changes):
        fields = {
            "mode": DecisionMode.FIXED_CHOICE,
            "input_text": "Synthetic note",
            "options": OPTIONS,
            "calibration_id": CALIBRATION_ID,
            "instructions": "Synthetic question one",
            **changes,
        }
        return DecisionCalibrationExample(
            "synthetic", DecisionRequest(**fields), ("urgent",)
        )

    def run(*cases):
        same = backend("same", scorer)
        return compare(same, champion=same, cases=cases).to_dict()

    first = case()
    other_question = case(instructions="Synthetic question two")
    described = case(option_descriptions=("Synthetic, today", None))

    pictured = [case(media=(synthetic_image(shade),)) for shade in (0, 255)]

    questions = run(first, other_question, described, *pictured)
    assert questions["evidence"]["cases"] == 5
    # Equal outputs for a different question must not give the same record.
    digests = {run(item)["evidence"]["digest"] for item in (first, other_question)}
    assert len(digests) == 2

    scored.clear()
    for copy in (case(timeout_ms=4000), case(input_text="synthetic  NOTE")):
        with pytest.raises(DecisionPromotionError, match="^duplicate_case$"):
            run(first, copy)
    assert not scored


def test_thin_evidence_holds_even_when_the_challenger_looks_unsafe():
    challenger = scripted("overconfident", (3, True, 0.95), (2, False, 0.95))
    champion = scripted("sound", (5, True, 0.95))
    verdict = compare(challenger, cases=examples(5), champion=champion)

    assert verdict.verdict == HOLD
    assert verdict.reasons[0] == "insufficient_option_support_fixed_choice"
    assert "regression_confident_error_rate_fixed_choice" in verdict.reasons


def test_challenger_without_answers_holds():
    verdict = compare(scripted("silent", (20, True, 0.55)))

    assert verdict.verdict == HOLD
    assert verdict.reasons[0] == "no_answered_cases_fixed_choice"


def test_new_backend_errors_reject_without_leaking_the_message():
    def failing(text, options, mode):
        if text.endswith("urgent 19"):
            raise RuntimeError(f"secret detail {text}")
        return [0.95 if option in text else 0.05 for option in options]

    verdict = compare(backend("failing", failing))

    assert verdict.verdict == REJECT
    assert "regression_error_rate_fixed_choice" in verdict.reasons
    assert "secret detail" not in verdict.to_json()


def test_tolerance_is_inclusive_and_declared_in_the_record():
    # 8 against 6 confident errors in 40 cases. In binary floating point,
    # 0.2 - 0.15 is slightly more than 0.05, which must still count as a tie.
    champion = scripted("base", (12, True, 0.95), (3, False, 0.95), (5, False, 0.7))
    challenger = scripted("tolerated", (16, True, 0.95), (4, False, 0.95))
    tolerant = compare(
        challenger,
        champion=champion,
        policy=DecisionPromotionPolicy(confident_error_tolerance=0.05),
    )

    assert 0.2 - 0.15 > 0.05
    assert compare(challenger, champion=champion).verdict == REJECT
    assert entry(tolerant, "confident_error_rate")["delta"] == 0.05
    assert entry(tolerant, "confident_error_rate")["outcome"] == "tie"
    assert tolerant.verdict == PROMOTE
    assert tolerant.to_dict()["policy"]["confident_error_tolerance"] == 0.05


def test_metrics_match_hand_computed_values():
    metrics = compare(BETTER).to_dict()["modes"]["fixed_choice"]["champion"]

    # 32 of 40 right at 0.95 and 8 wrong at 0.7.
    assert metrics["selective_accuracy"] == 0.8
    assert metrics["selective_risk"] == 0.2
    assert metrics["abstention_rate"] == 0.0
    assert metrics["brier_score"] == pytest.approx((32 * 0.05**2 + 8 * 0.7**2) / 40)
    # Two occupied bins. One unbinned average would give 0.1 instead.
    assert metrics["expected_calibration_error"] == pytest.approx(
        0.8 * 0.05 + 0.2 * 0.7
    )
    assert set(metrics["option_recall"].values()) == {0.8}


def test_confident_error_threshold_includes_point_nine():
    at = scripted("at", (19, True, 0.95), (1, False, 0.9))
    below = scripted("below", (19, True, 0.95), (1, False, 0.89))

    def confident_errors(challenger):
        modes = compare(challenger).to_dict()["modes"]
        return modes["fixed_choice"]["challenger"]["confident_errors"]

    assert confident_errors(at) == 2
    assert confident_errors(below) == 0


def test_each_backend_uses_its_own_frozen_profile():
    strict = {CALIBRATION_ID: profile(minimum_confidence=0.8)}
    record = compare(CHAMPION, challenger_profiles=strict).to_dict()
    metrics = record["modes"]["fixed_choice"]

    assert metrics["champion"]["abstained"] == 0
    assert metrics["challenger"]["abstained"] == 8
    assert (
        record["champion"]["backend_digest"] == record["challenger"]["backend_digest"]
    )
    assert (
        record["champion"]["calibration_digests"]
        != record["challenger"]["calibration_digests"]
    )


def test_a_regression_in_one_mode_is_not_averaged_away():
    label_id = "site.triage.multi_label"
    profiles = {**PROFILES, label_id: profile(label_id)}
    labelled = [
        DecisionCalibrationExample(
            slice_name="synthetic",
            request=DecisionRequest(
                mode=DecisionMode.MULTI_LABEL,
                input_text=f"Synthetic labels both {position}",
                options=OPTIONS,
                calibration_id=label_id,
            ),
            expected_choices=OPTIONS,
        )
        for position in range(20)
    ]

    def with_labels(inner, score):
        def scorer(text, options, mode):
            if mode is DecisionMode.MULTI_LABEL:
                return [0.95, score]
            position = int(text.split()[-1])
            hit = position < inner
            return [
                (0.95 if hit else 0.3) if o in text else (0.05 if hit else 0.7)
                for o in options
            ]

        return scorer

    verdict = compare(
        backend("partial", with_labels(20, 0.2)),
        champion=backend("complete", with_labels(16, 0.95)),
        cases=[*examples(), *labelled],
        champion_profiles=profiles,
        challenger_profiles=profiles,
    )

    assert verdict.verdict == REJECT
    assert "regression_selective_risk_multi_label" in verdict.reasons
    assert not any(reason.endswith("fixed_choice") for reason in verdict.reasons)


def test_record_reproduces_byte_for_byte_in_any_order(tmp_path):
    shuffled = examples()
    random.Random(7).shuffle(shuffled)
    first = write_decision_comparison(compare(BETTER), tmp_path / "a" / "one.json")
    second = write_decision_comparison(
        compare(BETTER, cases=shuffled), tmp_path / "two.json"
    )

    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes().endswith(b"}\n")


def test_integer_and_float_tolerances_give_the_same_record():
    policy = DecisionPromotionPolicy(selective_risk_tolerance=0)

    assert compare(BETTER, policy=policy).digest == compare(BETTER).digest


def test_evidence_digest_tracks_the_supplied_cases():
    renamed = [
        DecisionCalibrationExample(
            slice_name=item.slice_name,
            request=DecisionRequest(
                mode=item.request.mode,
                input_text=item.request.input_text.replace("Synthetic", "Fictional"),
                options=item.request.options,
                calibration_id=CALIBRATION_ID,
            ),
            expected_choices=item.expected_choices,
        )
        for item in examples()
    ]
    first, second = compare(BETTER).to_dict(), compare(BETTER, cases=renamed).to_dict()

    assert first["modes"] == second["modes"]
    assert first["evidence"]["digest"] != second["evidence"]["digest"]


def test_stored_record_round_trips_and_detects_changes(tmp_path):
    verdict = compare(CHAMPION)
    path = write_decision_comparison(verdict, tmp_path / "record.json")
    record = json.loads(path.read_text("utf-8"))

    assert DecisionPromotionVerdict.from_dict(record) == verdict

    for changed, code in (
        ({**record, "verdict": PROMOTE}, "record_digest_mismatch"),
        ({**record, "record_digest": DIGEST}, "record_digest_mismatch"),
        ({**record, "verdict": "SHIP"}, "invalid_record"),
        ({**record, "schema_version": "9.0.0"}, "invalid_record"),
        ({**record, "ledger": {object()}}, "invalid_record"),
        ([], "invalid_record"),
    ):
        with pytest.raises(DecisionPromotionError) as error:
            DecisionPromotionVerdict.from_dict(changed)
        assert error.value.code == code


def test_record_and_reprs_hold_no_source_values():
    options = ("synthetic-ward-zeta", "synthetic-ward-omega")
    verdict = compare(BETTER, cases=examples(options=options))
    record = verdict.to_json()

    assert verdict.verdict == PROMOTE
    for value in (*options, "Synthetic case", "synthetic/better", "synthetic.better"):
        assert value not in record
        assert value not in repr(verdict)
    result = decide(
        examples(options=options)[0].request,
        backend=CHAMPION,
        calibration_profiles=PROFILES,
    )
    pair = LabelledDecisionPair((options[0],), result, result)
    assert options[0] not in repr(pair)


def test_comparison_uses_no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)

    assert compare(BETTER).promoted


def test_recorded_pairs_give_the_same_metrics_as_backends():
    def result(example, scorer):
        return decide(example.request, backend=scorer, calibration_profiles=PROFILES)

    pairs = [
        LabelledDecisionPair(
            item.expected_choices, result(item, CHAMPION), result(item, BETTER)
        )
        for item in examples()
    ]
    recorded, live = compare_decision_pairs(pairs), compare(BETTER)

    assert recorded.verdict == PROMOTE
    assert recorded.to_dict()["ledger"] == live.to_dict()["ledger"]


def test_invalid_comparisons_fail_with_controlled_codes():
    def result(example, scorer=CHAMPION, profiles=PROFILES):
        return decide(example.request, backend=scorer, calibration_profiles=profiles)

    cases = examples()
    other_options = examples(options=("urgent", "deferred"))[0]
    first = result(cases[0])
    other_profile = {CALIBRATION_ID: profile(minimum_confidence=0.7)}

    def fails(code, call):
        with pytest.raises(DecisionPromotionError) as error:
            call()
        assert error.value.code == code
        assert str(error.value) == code

    def pair(expected=("urgent",), champion=first, challenger=first, **extra):
        return LabelledDecisionPair(expected, champion, challenger, **extra)

    fails("empty_comparison", lambda: compare(BETTER, cases=[]))
    fails("duplicate_case", lambda: compare(BETTER, cases=[*cases, cases[0]]))
    fails("invalid_example", lambda: compare(BETTER, cases=["case"]))
    fails("backend_invalid", lambda: compare(object()))
    fails("calibration_unavailable", lambda: compare(BETTER, challenger_profiles={}))
    fails("invalid_policy", lambda: compare(BETTER, policy=None))
    fails("invalid_policy", lambda: DecisionPromotionPolicy(selective_risk_tolerance=2))
    fails("invalid_policy", lambda: DecisionPromotionPolicy(min_examples_per_option=0))
    fails(
        "invalid_policy",
        lambda: DecisionPromotionPolicy(calibration_tolerance=float("nan")),
    )
    fails("pair_mismatch", lambda: pair(challenger=result(other_options)))
    fails("invalid_pair", lambda: pair(expected=()))
    fails("invalid_pair", lambda: pair(expected="urgent"))
    fails("invalid_pair", lambda: pair(expected=OPTIONS))
    fails("invalid_pair", lambda: pair(expected=("unlisted",)))
    fails("invalid_pair", lambda: pair(challenger=None))
    fails("invalid_pair", lambda: pair(options="urgent"))
    fails("pair_mismatch", lambda: pair(options=("urgent", "deferred")))
    fails("invalid_pair", lambda: compare_decision_pairs([first]))
    fails(
        "mixed_backends",
        lambda: compare_decision_pairs(
            [pair(), pair(challenger=result(cases[0], BETTER))]
        ),
    )
    fails(
        "mixed_calibration",
        lambda: compare_decision_pairs(
            [pair(), pair(champion=result(cases[0], profiles=other_profile))]
        ),
    )


def test_unsupported_modes_are_refused_before_scoring():
    def refuse(text, options, mode):
        raise AssertionError("backend was scored")

    scalar = decide(
        DecisionRequest(
            mode=DecisionMode.SCALAR_SCORE,
            input_text="Synthetic urgent note",
            calibration_id=CALIBRATION_ID,
        ),
        backend=CHAMPION,
        calibration_profiles=PROFILES,
    )
    with pytest.raises(DecisionPromotionError, match="^unsupported_mode$"):
        LabelledDecisionPair(("urgent",), scalar, scalar)
    with pytest.raises(DecisionPromotionError, match="^calibration_unavailable$"):
        compare(backend("refuse", refuse), champion_profiles={})
