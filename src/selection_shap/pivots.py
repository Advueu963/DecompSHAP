"""Which players of a target are forced: pivot and Shapley-value-player assignment.

A target interaction ``U`` is estimated by reading the Shapley value of one of its players
in sub-games that force the others in or out. These functions decide that split for a
set of targets, so that as many targets as possible share sub-games:

- :func:`select_pivot_assignment` picks one pivot per target for the ``global`` and
  ``per_target`` strategies (greedy set cover, or uniformly at random).
- :func:`v_assignment_max_independent` picks the read-out player per target for the
  ``max_sharing`` and ``clustered`` strategies, minimising the number of forced players.
- :func:`cluster_targets` groups targets that share no player.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "PIVOT_SELECTIONS",
    "cluster_targets",
    "pivot_assignment_random",
    "pivot_assignment_set_cover",
    "select_pivot_assignment",
    "v_assignment_max_independent",
]

# Rules accepted by :func:`select_pivot_assignment`.
PIVOT_SELECTIONS: tuple[str, ...] = ("greedy", "random")


def _drop_one_incidence(
    targets: list[tuple[int, ...]],
) -> dict[tuple[int, ...], set[tuple[int, ...]]]:
    """Build the incidence map Γ(U) for drop-one candidates U from targets.

    Args:
        targets: Canonical target interactions with order >= 2.

    Returns:
        Mapping from candidate subset U (|U|=|K|-1) to covered targets K.
    """
    incidence: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
    for target in targets:
        for idx in range(len(target)):
            candidate = target[:idx] + target[idx + 1 :]
            incidence.setdefault(candidate, set()).add(target)
    return incidence


def _greedy_set_cover_candidates(
    targets: list[tuple[int, ...]],
    incidence: dict[tuple[int, ...], set[tuple[int, ...]]],
) -> set[tuple[int, ...]]:
    """Greedy set-cover selection over drop-one candidates.

    At each step, select the candidate with largest marginal gain on uncovered targets.
    Ties are broken deterministically by candidate lexicographic order.

    Args:
        targets: Canonical target interactions with order >= 2.
        incidence: Candidate-to-covered-targets map from :func:`_drop_one_incidence`.

    Returns:
        The selected candidates, which together cover all targets.
    """
    uncovered = set(targets)
    selected: set[tuple[int, ...]] = set()

    while uncovered:
        best_candidate: tuple[int, ...] | None = None
        best_gain = 0

        for candidate, covered_targets in incidence.items():
            if candidate in selected:
                continue
            gain = len(covered_targets & uncovered)
            if gain > best_gain or (
                gain == best_gain
                and gain > 0
                and best_candidate is not None
                and candidate < best_candidate
            ):
                best_candidate = candidate
                best_gain = gain
            elif gain > 0 and best_candidate is None:
                best_candidate = candidate
                best_gain = gain

        if best_candidate is None or best_gain == 0:
            break

        selected.add(best_candidate)
        uncovered -= incidence[best_candidate]

    return selected


def pivot_assignment_set_cover(
    targets: list[tuple[int, ...]],
) -> dict[tuple[int, ...], int]:
    """Assign one pivot per target via greedy set-cover over drop-one candidates.

    Each selected candidate U covers targets K with U ⊂ K and |U|=|K|-1. The
    pivot orientation depends on the target order, matching what the
    sampling strategies share across targets:

    - **Pairs** (``PivotStrategy.pairwise_phi``): sub-games are
      indexed by the *forced* pivot j (``ν^{±j}``), so reuse requires targets
      to share the pivot itself. The covering candidate ``U = {j}`` is exactly
      the shared player — it *is* the pivot. (Assigning the complement
      ``K \\ U`` instead would hand every target a distinct sub-game pair and
      split the per-target budget, defeating the cover.)
    - **Order ≥ 3** (``PivotStrategy.general_phi``): the pivot is the read-out
      player i and the shared object is the forced candidate ``U = K \\ {i}``,
      so the pivot is the unique element of ``K \\ U``.

    Args:
        targets: Canonical target interactions with order >= 2.

    Returns:
        Mapping from each target to its pivot player.

    Raises:
        RuntimeError: If no pivot can be derived for a target.
    """
    if not targets:
        return {}

    incidence = _drop_one_incidence(targets)
    selected_candidates = _greedy_set_cover_candidates(
        targets, incidence
    )

    target_to_candidates: dict[tuple[int, ...], list[tuple[int, ...]]] = {
        t: [] for t in targets
    }
    for candidate in selected_candidates:
        for target in incidence.get(candidate, set()):
            target_to_candidates[target].append(candidate)

    assignment: dict[tuple[int, ...], int] = {}
    pivot_load: dict[int, int] = {}
    for target in sorted(targets):
        candidates = target_to_candidates[target]
        if not candidates:
            # Uncovered target: fall back to all of its own drop-one candidates.
            candidates = [
                target[:idx] + target[idx + 1 :] for idx in range(len(target))
            ]

        pivot_options: list[int] = []
        target_set = set(target)
        if len(target) == 2:
            # Pairwise: the covering candidate is the shared (forced) pivot.
            for candidate in candidates:
                if len(candidate) == 1:
                    pivot_options.append(candidate[0])
        else:
            # General order: pivot = read-out player K \ U.
            for candidate in candidates:
                pivot_set = target_set.difference(candidate)
                if len(pivot_set) != 1:
                    continue
                pivot_options.append(next(iter(pivot_set)))

        if not pivot_options:
            raise RuntimeError(f"Could not derive a pivot for target {target}.")

        pivot_options = sorted(set(pivot_options))
        if len(target) == 2:
            # Tie-break: concentrate on the most-loaded pivot (maximal sub-game
            # reuse), then the smallest index.
            pivot = min(pivot_options, key=lambda p: (-pivot_load.get(p, 0), p))
        else:
            # Tie-break: prefer the least-loaded pivot, then the smallest index.
            pivot = min(pivot_options, key=lambda p: (pivot_load.get(p, 0), p))
        assignment[target] = pivot
        pivot_load[pivot] = pivot_load.get(pivot, 0) + 1

    return assignment


def pivot_assignment_random(
    targets: list[tuple[int, ...]],
    rng: np.random.Generator,
) -> dict[tuple[int, ...], int]:
    """Assign one pivot per target uniformly at random from the target's members.

    Unlike :func:`pivot_assignment_set_cover`, this does not minimise the number of
    distinct pivots, so sub-games are shared far less. The estimators pass their seeded
    RNG (``random_state``), which is independent of the coalition sampler: for a fixed
    seed the greedy and random runs see the *same* coalition sample and differ only in
    the pivot assignment.

    Args:
        targets: Canonical target interactions with order >= 2.
        rng: Random generator the pivots are drawn from.

    Returns:
        Mapping from each target to one of its members, chosen uniformly at random.
    """
    assignment: dict[tuple[int, ...], int] = {}
    for target in targets:
        assignment[target] = int(rng.choice(np.asarray(target)))
    return assignment


def select_pivot_assignment(
    targets: list[tuple[int, ...]],
    pivot_selection: str,
    rng: np.random.Generator,
) -> dict[tuple[int, ...], int]:
    """Assign one pivot per target with the given rule.

    Args:
        targets: Canonical target interactions with order >= 2.
        pivot_selection: ``"greedy"`` (:func:`pivot_assignment_set_cover`) or
            ``"random"`` (:func:`pivot_assignment_random`).
        rng: Random generator of the ``"random"`` rule.

    Returns:
        Mapping from each target to one of its members (the pivot).
    """
    if pivot_selection == "random":
        return pivot_assignment_random(targets, rng)
    return pivot_assignment_set_cover(targets)


def v_assignment_max_independent(
    targets: list[tuple[int, ...]],
) -> tuple[set[int], set[int], dict[tuple[int, ...], int]]:
    """Assign the Shapley-value player ``V`` per target so the forced set ``P`` is minimal.

    Each target ``U`` is computed by reading the Shapley value of one player ``V_U``
    and forcing the rest, ``U \\ {V_U}`` (the pivot / forced players). The enumerated
    (forced) union is ``P = ⋃_U (U \\ {V_U})``. Minimising ``|P|`` is equivalent to
    maximising the set ``V`` of players that are the Shapley-value player in *every*
    target they occur in. ``V`` may contain at most one player per target (one ``V``
    per target), so it is an independent set in the conflict graph (players adjacent
    iff they co-occur in a target). Uses the standard min-degree greedy for maximum
    independent set.

    Args:
        targets: Interaction tuples (any order >= 2).

    Returns:
        Tuple ``(V, P, v_per_target)`` where ``V`` are the dedicated Shapley-value
        players (never forced), ``P`` the pivot / forced players (enumerated), and
        ``v_per_target`` maps each target to its Shapley-value player. Targets with no
        ``V``-member ("orphans") recycle a player already in ``P`` (no extra cost).
    """
    canonical = [tuple(sorted(t)) for t in targets]
    if not canonical:
        return set(), set(), {}

    participating: set[int] = set().union(*(set(t) for t in canonical))
    neighbors: dict[int, set[int]] = {p: set() for p in participating}
    for t in canonical:
        for a in t:
            for b in t:
                if a != b:
                    neighbors[a].add(b)

    # Min-degree greedy maximum independent set on the conflict graph.
    eligible = set(participating)
    v_players: set[int] = set()
    while eligible:
        p = min(eligible, key=lambda x: (len(neighbors[x] & eligible), x))
        v_players.add(p)
        eligible.discard(p)
        eligible -= neighbors[p]

    forced = participating - v_players  # P
    v_per_target: dict[tuple[int, ...], int] = {}
    for t in canonical:
        v_members = [p for p in t if p in v_players]
        # By independence each target has at most one V-member; orphans recycle a
        # forced player already in P (their forced players are already in P, so |P|
        # is unchanged).
        v_per_target[t] = v_members[0] if v_members else min(t)
    return v_players, forced, v_per_target


def cluster_targets(
    targets: list[tuple[int, ...]]
) -> list[list[tuple[int, ...]]]:
    """Partition targets into player-disjoint clusters (connected components)."""
    canonical = [tuple(sorted(t)) for t in targets]
    parent = list(range(len(canonical)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    player_to_target: dict[int, int] = {}
    for i, t in enumerate(canonical):
        for p in t:
            if p in player_to_target:
                union(i, player_to_target[p])
            else:
                player_to_target[p] = i

    clusters: dict[int, list[tuple[int, ...]]] = {}
    for i, t in enumerate(canonical):
        clusters.setdefault(find(i), []).append(t)
    return list(clusters.values())
