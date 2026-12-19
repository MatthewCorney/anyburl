"""Generalization of concrete walk paths into Horn rules."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from ..exceptions import ConfigurationError, InvalidRuleError
from .model import (
    OBJECT_VARIABLE,
    SUBJECT_VARIABLE,
    Atom,
    PathStep,
    Rule,
    RuleType,
    Term,
    classify_rule,
)

__all__ = ["RuleGeneralizer"]

INTERMEDIATE_VARIABLE_PREFIX: str = "Z"
MIN_AC1_LENGTH: int = 1


@dataclass(frozen=True, slots=True)
class _GeneralizationContext:
    """Internal context shared across rule generalization methods."""

    variable_map: dict[int, str]
    target_relation: str
    head_type: str
    tail_type: str


class RuleGeneralizer:
    """Generalizes concrete walk paths into variable-based Horn rules.

    Given a path (a sequence of concrete entity-relation steps), the
    generalizer replaces entities with variables to produce AC1 and cyclic
    rules.

    Parameters
    ----------
    max_ac1_length : int | None
        Longest AC1 body to produce, in atoms; ``None`` produces AC1 rules
        of every walk length. Cyclic rules are not limited.

    Raises
    ------
    ConfigurationError
        If ``max_ac1_length`` is less than one.
    """

    def __init__(self, *, max_ac1_length: int | None = None) -> None:
        if max_ac1_length is not None and max_ac1_length < MIN_AC1_LENGTH:
            raise ConfigurationError(
                f"max_ac1_length must be at least 1, got {max_ac1_length}"
            )
        self._max_ac1_length = max_ac1_length

    def generalize(
        self,
        path: Sequence[PathStep],
        *,
        target_relation: str,
        head_type: str,
        tail_type: str,
    ) -> Sequence[Rule]:
        """Generalize a walk path into one or more Horn rules.

        A single path can produce a cyclic rule and two AC1 rules, the latter
        only when the body is within ``max_ac1_length``. The path
        represents a walk from the head entity to the tail entity of a
        target triple.

        Parameters
        ----------
        path : Sequence[PathStep]
            Concrete walk steps as ``(entity_id, node_type, relation)``
            tuples. The first step describes the head entity and the
            relation used to leave it. The final step is a sentinel
            containing the tail entity with an empty relation string.
            Path length equals the number of body atoms plus one.
        target_relation : str
            The relation of the target triple being learned.
        head_type : str
            Node type of the head entity in the target triple.
        tail_type : str
            Node type of the tail entity in the target triple.

        Returns
        -------
        Sequence[Rule]
            Generalized rules. May be empty if the path is too short.

        Raises
        ------
        InvalidRuleError
            If the path is empty.
        """
        if not path:
            raise InvalidRuleError("Path must contain at least one step")

        ctx = _GeneralizationContext(
            variable_map=self._assign_variables(path, head_type=head_type),
            target_relation=target_relation,
            head_type=head_type,
            tail_type=tail_type,
        )
        cyclic = self._create_cyclic_rule(path, ctx)
        rules = [] if cyclic is None else [cyclic]
        if self._allows_ac1(body_length=len(path) - 1):
            rules.extend(
                self._create_ac1_rule(path, ctx, head_atom=head_atom)
                for head_atom in _ac1_head_atoms(path, ctx)
            )
        return [r for r in rules if not r.is_tautological]

    def _allows_ac1(self, *, body_length: int) -> bool:
        """Return whether AC1 rules with this many body atoms are produced."""
        return self._max_ac1_length is None or body_length <= self._max_ac1_length

    def _assign_variables(
        self,
        path: Sequence[PathStep],
        *,
        head_type: str,
    ) -> dict[int, str]:
        """Assign a canonical variable name to each position in a walk path.

        Variables are keyed by **position**, not by entity identity: the
        first step gets ``X``, the last gets ``Y``, and every intermediate
        position gets a fresh ``Z0``, ``Z1``, ... even where the walk
        revisits an entity.

        Parameters
        ----------
        path : Sequence[PathStep]
            The walk path steps.
        head_type : str
            Node type of the head entity.

        Returns
        -------
        dict[int, str]
            Mapping from path position to variable name.
        """
        last_position = len(path) - 1
        variable_map: dict[int, str] = {0: SUBJECT_VARIABLE}

        if last_position > 0:
            tail_entity_id, tail_node_type, _ = path[last_position]
            returns_to_head = (
                tail_entity_id == path[0][0] and tail_node_type == head_type
            )
            variable_map[last_position] = (
                SUBJECT_VARIABLE if returns_to_head else OBJECT_VARIABLE
            )

        for position in range(1, last_position):
            variable_map[position] = f"{INTERMEDIATE_VARIABLE_PREFIX}{position - 1}"

        return variable_map

    def _create_cyclic_rule(
        self,
        path: Sequence[PathStep],
        ctx: _GeneralizationContext,
    ) -> Rule | None:
        """Create a cyclic rule from the walk path.

        A walk that returns to its head entity leaves ``Y`` absent from the
        body, which no rule type admits.

        Parameters
        ----------
        path : Sequence[PathStep]
            The walk path steps.
        ctx : _GeneralizationContext
            Shared generalization context.

        Returns
        -------
        Rule | None
            The cyclic rule, or ``None`` when ``Y`` is absent from the body.
        """
        head_atom = Atom(
            relation=ctx.target_relation,
            subject=Term.variable(SUBJECT_VARIABLE, node_type=ctx.head_type),
            object_=Term.variable(OBJECT_VARIABLE, node_type=ctx.tail_type),
        )

        body = self._build_body_atoms(path, ctx)
        if classify_rule(head_atom, body) is not RuleType.CYCLIC:
            return None
        return Rule(head=head_atom, body=body, rule_type=RuleType.CYCLIC)

    def _create_ac1_rule(
        self,
        path: Sequence[PathStep],
        ctx: _GeneralizationContext,
        *,
        head_atom: Atom,
    ) -> Rule:
        """Create an AC1 rule with one constant in the head.

        Parameters
        ----------
        path : Sequence[PathStep]
            The walk path steps.
        ctx : _GeneralizationContext
            Shared generalization context.
        head_atom : Atom
            Head with its subject or object grounded.

        Returns
        -------
        Rule
            An AC1 rule.
        """
        body = self._build_body_atoms(path, _ending_at_object(ctx, len(path)))
        return Rule(head=head_atom, body=body, rule_type=RuleType.AC1)

    def _build_body_atoms(
        self,
        path: Sequence[PathStep],
        ctx: _GeneralizationContext,
    ) -> tuple[Atom, ...]:
        """Build body atoms from consecutive path steps.

        Each consecutive pair of steps produces one body atom connecting
        the two entities via the relation from the first step.

        Parameters
        ----------
        path : Sequence[PathStep]
            The walk path steps.
        ctx : _GeneralizationContext
            Shared generalization context (provides variable_map).

        Returns
        -------
        tuple[Atom, ...]
            The body atoms.
        """
        atoms: list[Atom] = []
        for i in range(len(path) - 1):
            _, src_type, relation = path[i]
            _, dst_type, _ = path[i + 1]

            src_var = ctx.variable_map[i]
            dst_var = ctx.variable_map[i + 1]

            atom = Atom(
                relation=relation,
                subject=Term.variable(src_var, node_type=src_type),
                object_=Term.variable(dst_var, node_type=dst_type),
            )
            atoms.append(atom)

        return tuple(atoms)


def _ac1_head_atoms(
    path: Sequence[PathStep], ctx: _GeneralizationContext
) -> tuple[Atom, Atom]:
    """Return the AC1 heads grounding the head entity, then the tail entity."""
    subject_variable = Term.variable(SUBJECT_VARIABLE, node_type=ctx.head_type)
    object_variable = Term.variable(OBJECT_VARIABLE, node_type=ctx.tail_type)
    subject_constant = Term.constant(path[0][0], node_type=ctx.head_type)
    object_constant = Term.constant(path[-1][0], node_type=ctx.tail_type)
    return (
        Atom(ctx.target_relation, subject_constant, object_variable),
        Atom(ctx.target_relation, subject_variable, object_constant),
    )


def _ending_at_object(
    ctx: _GeneralizationContext, path_length: int
) -> _GeneralizationContext:
    """Return ``ctx`` with the walk's last position named ``Y``.

    An AC1 body is grounded from the head constant along its edge types, so
    its last variable stands for the free head end even when the walk
    returned to its head entity.
    """
    last_position = path_length - 1
    if last_position == 0:
        return ctx
    variable_map = {**ctx.variable_map, last_position: OBJECT_VARIABLE}
    return replace(ctx, variable_map=variable_map)
