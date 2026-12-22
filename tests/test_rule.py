"""Tests for Horn rule representation, configuration, and generalization."""

import pytest

from anyburl.exceptions import ConfigurationError, InvalidRuleError
from anyburl.rule import (
    Atom,
    Rule,
    RuleConfig,
    RuleGeneralizer,
    RuleMetrics,
    RuleNotation,
    RuleThresholds,
    RuleType,
    Term,
    TermKind,
    classify_rule,
)
from anyburl.rule.quality import corrected_confidence
from tests.rules import cyclic_born_in_near

X_PERSON = Term.variable("X", node_type="person")
Y_CITY = Term.variable("Y", node_type="city")
Z0_CITY = Term.variable("Z0", node_type="city")
PERSON_0 = Term.constant(0, node_type="person")
CITY_1 = Term.constant(1, node_type="city")


def _atom(relation: str, subject: Term, object_: Term) -> Atom:
    return Atom(relation=relation, subject=subject, object_=object_)


LIVES_IN_XY = _atom("lives_in", X_PERSON, Y_CITY)


def test_term_variable_kind() -> None:
    term = Term.variable("X", node_type="person")
    assert term.kind is TermKind.VARIABLE
    assert term.name == "X"
    assert term.entity_id is None
    assert term.node_type == "person"


def test_term_constant_kind() -> None:
    term = Term.constant(42, node_type="city")
    assert term.kind is TermKind.CONSTANT
    assert term.entity_id == 42
    assert term.name is None
    assert term.node_type == "city"


@pytest.mark.parametrize(
    ("term", "expected"),
    [
        (Term.variable("X", node_type="person"), "X"),
        (Term.constant(3, node_type="city"), "city:3"),
    ],
    ids=["variable", "constant"],
)
def test_term_str(term: Term, expected: str) -> None:
    assert str(term) == expected


@pytest.mark.parametrize(
    ("kind", "kwargs", "match"),
    [
        (TermKind.VARIABLE, {"name": "X", "entity_id": 0}, "entity_id"),
        (TermKind.CONSTANT, {"entity_id": 0, "name": "X"}, "must not have a name"),
    ],
)
def test_term_invalid_combination_raises(
    kind: TermKind,
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(InvalidRuleError, match=match):
        Term(kind=kind, node_type="person", **kwargs)  # type: ignore[arg-type]


def test_atom_edge_signature() -> None:
    atom = _atom("born_in", X_PERSON, Y_CITY)
    assert atom.edge_signature == ("person", "born_in", "city")


def test_atom_str() -> None:
    atom = _atom("born_in", X_PERSON, Y_CITY)
    assert str(atom) == "person_born_in_city(X, Y)"


def test_untyped_notation_drops_node_types() -> None:
    atom = _atom("born_in", X_PERSON, CITY_1)

    assert atom.format(RuleNotation.UNTYPED) == "born_in(X, 1)"


def test_untyped_rule_notation() -> None:
    assert (
        cyclic_born_in_near().format(RuleNotation.UNTYPED)
        == "lives_in(X, Y) :- born_in(X, Z0), near(Z0, Y)"
    )


def test_str_is_the_typed_notation() -> None:
    rule = cyclic_born_in_near()

    assert str(rule) == rule.format(RuleNotation.TYPED)


def test_rule_length() -> None:
    assert cyclic_born_in_near().length == 2


def test_rule_variables() -> None:
    assert cyclic_born_in_near().variables == frozenset({"X", "Y", "Z0"})


def test_rule_constants() -> None:
    head = Atom(
        relation="lives_in",
        subject=Term.constant(0, node_type="person"),
        object_=Term.variable("Y", node_type="city"),
    )
    body = (
        Atom(
            relation="born_in",
            subject=Term.variable("X", node_type="person"),
            object_=Term.variable("Y", node_type="city"),
        ),
    )
    rule = Rule(head=head, body=body, rule_type=RuleType.AC1)
    assert rule.constants == frozenset({(0, "person")})


def test_rule_str_contains_key_parts() -> None:
    head = Atom(
        relation="lives_in",
        subject=Term.variable("X", node_type="person"),
        object_=Term.variable("Y", node_type="city"),
    )
    body = (
        Atom(
            relation="born_in",
            subject=Term.variable("X", node_type="person"),
            object_=Term.variable("Y", node_type="city"),
        ),
    )
    rule = Rule(head=head, body=body, rule_type=RuleType.CYCLIC)
    rule_str = str(rule)
    assert "lives_in" in rule_str
    assert "born_in" in rule_str
    assert ":-" in rule_str


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"min_support": 0}, "min_support must be positive"),
        ({"min_confidence": -0.1}, "min_confidence must be in"),
        ({"min_confidence": 1.1}, "min_confidence must be in"),
        ({"min_head_coverage": -0.1}, "min_head_coverage must be in"),
    ],
)
def test_rule_config_invalid(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        RuleConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("head", "body", "expected"),
    [
        (
            LIVES_IN_XY,
            (_atom("born_in", X_PERSON, Z0_CITY), _atom("near", Z0_CITY, Y_CITY)),
            RuleType.CYCLIC,
        ),
        (
            _atom("lives_in", PERSON_0, Y_CITY),
            (_atom("born_in", X_PERSON, Y_CITY),),
            RuleType.AC1,
        ),
        (LIVES_IN_XY, (_atom("born_in", X_PERSON, Z0_CITY),), None),
        (_atom("lives_in", X_PERSON, CITY_1), (_atom("near", Z0_CITY, Y_CITY),), None),
    ],
    ids=["cyclic", "ac1", "head_variable_unbound", "constant_head_disconnected"],
)
def test_classify_rule(
    head: Atom, body: tuple[Atom, ...], expected: RuleType | None
) -> None:
    assert classify_rule(head, body) is expected


@pytest.mark.parametrize(
    ("head", "body", "rule_type"),
    [
        (LIVES_IN_XY, (_atom("born_in", X_PERSON, Y_CITY),), RuleType.ACYCLIC),
        (LIVES_IN_XY, (_atom("born_in", X_PERSON, Y_CITY),), RuleType.AC1),
        (
            _atom("lives_in", X_PERSON, CITY_1),
            (_atom("born_in", X_PERSON, Z0_CITY), _atom("near", Z0_CITY, Y_CITY)),
            RuleType.ACYCLIC,
        ),
        (
            _atom("lives_in", X_PERSON, CITY_1),
            (_atom("born_in", X_PERSON, CITY_1),),
            RuleType.AC1,
        ),
        (
            _atom("lives_in", X_PERSON, CITY_1),
            (_atom("born_in", X_PERSON, Y_CITY),),
            RuleType.CYCLIC,
        ),
        (LIVES_IN_XY, (_atom("born_in", X_PERSON, Z0_CITY),), RuleType.CYCLIC),
        (LIVES_IN_XY, (_atom("born_in", X_PERSON, Z0_CITY),), RuleType.AC1),
        (
            _atom("lives_in", X_PERSON, CITY_1),
            (_atom("near", Z0_CITY, Y_CITY),),
            RuleType.AC1,
        ),
    ],
    ids=[
        "cyclic_as_acyclic",
        "cyclic_as_ac1",
        "acyclic_with_two_atoms",
        "body_constant_as_ac1",
        "ac1_as_cyclic",
        "unbound_head_variable_as_cyclic",
        "unbound_head_variable_as_ac1",
        "disconnected_body_as_ac1",
    ],
)
def test_rule_rejects_type_inconsistent_with_structure(
    head: Atom, body: tuple[Atom, ...], rule_type: RuleType
) -> None:
    with pytest.raises(InvalidRuleError, match="does not have the structure"):
        Rule(head=head, body=body, rule_type=rule_type)


@pytest.mark.parametrize("end", [CITY_1, Y_CITY], ids=["constant_end", "variable_end"])
def test_single_atom_constant_head_rule_may_be_acyclic(end: Term) -> None:
    head = _atom("lives_in", X_PERSON, CITY_1)

    rule = Rule(
        head=head, body=(_atom("born_in", X_PERSON, end),), rule_type=RuleType.ACYCLIC
    )

    assert rule.rule_type is RuleType.ACYCLIC


def test_generalize_empty_path_raises() -> None:
    generalizer = RuleGeneralizer()
    with pytest.raises(InvalidRuleError, match="at least one step"):
        generalizer.generalize([], target_relation="r", head_type="A", tail_type="B")


def test_generalize_2step_path_produces_three_rules() -> None:
    generalizer = RuleGeneralizer()
    path = [(0, "person", "born_in"), (1, "city", "near"), (2, "city", "")]

    rules = generalizer.generalize(
        path,
        target_relation="lives_in",
        head_type="person",
        tail_type="city",
    )

    assert len(rules) == 3
    rule_types = {r.rule_type for r in rules}
    assert RuleType.CYCLIC in rule_types
    assert RuleType.AC1 in rule_types


@pytest.mark.parametrize(
    ("max_ac1_length", "expected_types"),
    [
        (None, [RuleType.CYCLIC, RuleType.AC1, RuleType.AC1]),
        (2, [RuleType.CYCLIC, RuleType.AC1, RuleType.AC1]),
        (1, [RuleType.CYCLIC]),
    ],
    ids=["unbounded", "at_limit", "over_limit"],
)
def test_generalize_caps_ac1_body_length(
    max_ac1_length: int | None, expected_types: list[RuleType]
) -> None:
    generalizer = RuleGeneralizer(max_ac1_length=max_ac1_length)
    path = [(0, "person", "born_in"), (1, "city", "near"), (2, "city", "")]

    rules = generalizer.generalize(
        path, target_relation="lives_in", head_type="person", tail_type="city"
    )

    assert [r.rule_type for r in rules] == expected_types


def test_generalizer_rejects_nonpositive_ac1_length() -> None:
    with pytest.raises(ConfigurationError, match="max_ac1_length"):
        RuleGeneralizer(max_ac1_length=0)


def test_generalize_1step_same_relation_filters_tautological() -> None:
    """A walk along the target edge itself only yields tautologies."""
    generalizer = RuleGeneralizer()
    path = [(0, "person", "lives_in"), (1, "city", "")]

    rules = generalizer.generalize(
        path,
        target_relation="lives_in",
        head_type="person",
        tail_type="city",
    )

    assert rules == []


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ((LIVES_IN_XY,), True),
        ((_atom("born_in", X_PERSON, Z0_CITY), LIVES_IN_XY), True),
        ((_atom("born_in", X_PERSON, Z0_CITY), _atom("near", Z0_CITY, Y_CITY)), False),
        ((_atom("lives_in", X_PERSON, Z0_CITY), _atom("near", Z0_CITY, Y_CITY)), False),
    ],
    ids=["head_as_body", "head_among_body", "different_relations", "same_edge_type"],
)
def test_is_tautological(body: tuple[Atom, ...], expected: bool) -> None:
    rule = Rule(head=LIVES_IN_XY, body=body, rule_type=RuleType.CYCLIC)

    assert rule.is_tautological is expected


@pytest.mark.parametrize(
    ("head", "body", "rule_type", "expected"),
    [
        (
            _atom("lives_in", PERSON_0, Y_CITY),
            (_atom("lives_in", X_PERSON, Y_CITY),),
            RuleType.AC1,
            True,
        ),
        (
            _atom("lives_in", X_PERSON, CITY_1),
            (_atom("lives_in", X_PERSON, Y_CITY),),
            RuleType.AC1,
            True,
        ),
        (
            _atom("lives_in", PERSON_0, Y_CITY),
            (_atom("born_in", X_PERSON, Y_CITY),),
            RuleType.AC1,
            False,
        ),
        (
            _atom("lives_in", X_PERSON, CITY_1),
            (_atom("lives_in", X_PERSON, Z0_CITY),),
            RuleType.ACYCLIC,
            False,
        ),
    ],
    ids=["subject_grounded", "object_grounded", "other_relation", "acyclic_prior"],
)
def test_constant_head_rules_over_the_head_relation_are_tautological(
    head: Atom, body: tuple[Atom, ...], rule_type: RuleType, expected: bool
) -> None:
    """An AC1 rule grounded along its own head edge only predicts known edges."""
    rule = Rule(head=head, body=body, rule_type=rule_type)

    assert rule.is_tautological is expected


def test_generalize_keeps_same_edge_type_different_variables() -> None:
    generalizer = RuleGeneralizer()

    path = [(0, "person", "lives_in"), (1, "city", "near"), (2, "city", "")]

    rules = generalizer.generalize(
        path,
        target_relation="lives_in",
        head_type="person",
        tail_type="city",
    )

    assert len(rules) == 3


def test_revisited_entity_gets_fresh_variable() -> None:
    """A walk returning to the head must not emit a repeated body variable.

    The evaluator grounds bodies by edge type alone, so a repeated
    variable would be scored as though unconstrained.
    """
    generalizer = RuleGeneralizer()
    path = [
        (0, "author", "to"),
        (5, "paper", "to"),
        (0, "author", "to"),
        (9, "paper", ""),
    ]

    rules = generalizer.generalize(
        path,
        target_relation="to",
        head_type="author",
        tail_type="paper",
    )

    cyclic = next(r for r in rules if r.rule_type is RuleType.CYCLIC)
    body_variables = [(atom.subject.name, atom.object_.name) for atom in cyclic.body]
    assert body_variables == [("X", "Z0"), ("Z0", "Z1"), ("Z1", "Y")]


def test_paths_differing_only_by_revisit_generalize_identically() -> None:
    """Revisit pattern must not split one chain into several scored rules."""
    generalizer = RuleGeneralizer()
    revisiting = [
        (0, "author", "to"),
        (5, "paper", "to"),
        (0, "author", "to"),
        (9, "paper", ""),
    ]
    distinct = [
        (0, "author", "to"),
        (5, "paper", "to"),
        (7, "author", "to"),
        (9, "paper", ""),
    ]

    def generalize(path: list[tuple[int, str, str]]) -> set[str]:
        return {
            str(rule)
            for rule in generalizer.generalize(
                path,
                target_relation="to",
                head_type="author",
                tail_type="paper",
            )
            if rule.rule_type is RuleType.CYCLIC
        }

    assert generalize(revisiting) == generalize(distinct)


def test_walk_returning_to_head_yields_no_cyclic_rule() -> None:
    """A tail equal to the head leaves ``Y`` out of the body, so only AC1."""
    generalizer = RuleGeneralizer()
    path = [(0, "person", "knows"), (3, "person", "knows"), (0, "person", "")]

    rules = generalizer.generalize(
        path,
        target_relation="knows",
        head_type="person",
        tail_type="person",
    )

    assert [r.rule_type for r in rules] == [RuleType.AC1, RuleType.AC1]
    assert all(rule.body[-1].object_.name == "Y" for rule in rules)


def test_thresholds_default_to_the_config_wide_floors() -> None:
    config = RuleConfig(min_support=5, min_confidence=0.2, min_head_coverage=0.3)

    for rule_type in RuleType:
        thresholds = config.thresholds_for(rule_type)
        assert thresholds.min_support == 5
        assert thresholds.min_confidence == 0.2
        assert thresholds.min_head_coverage == 0.3


def test_per_type_override_replaces_the_defaults() -> None:
    """AC1 rules are pinned to one entity and cannot reach a global floor."""
    config = RuleConfig(
        min_support=5,
        min_confidence=0.2,
        min_head_coverage=0.3,
        per_type={
            RuleType.AC1: RuleThresholds(
                min_support=2, min_confidence=0.5, min_head_coverage=0.0
            )
        },
    )

    ac1 = config.thresholds_for(RuleType.AC1)
    assert (ac1.min_support, ac1.min_confidence, ac1.min_head_coverage) == (2, 0.5, 0.0)
    assert config.thresholds_for(RuleType.CYCLIC).min_head_coverage == 0.3


def test_invalid_threshold_override_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="min_confidence must be in"):
        RuleThresholds(min_confidence=1.5)


class TestCorrectedConfidence:
    def test_zero_unseen_negatives_keeps_raw_confidence(self) -> None:
        metrics = RuleMetrics(2, 1.0, 0.5, 2)

        assert corrected_confidence(metrics, 0) == pytest.approx(1.0)

    def test_unseen_negatives_shrink_rules_with_few_predictions(self) -> None:
        few = RuleMetrics(
            support=2, confidence=1.0, head_coverage=0.1, num_predictions=2
        )
        many = RuleMetrics(
            support=90, confidence=0.9, head_coverage=0.1, num_predictions=100
        )

        assert corrected_confidence(few, 5) == pytest.approx(2 / 7)
        assert corrected_confidence(many, 5) > corrected_confidence(few, 5)
