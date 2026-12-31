"""G4 synthetic policy fixtures. No production calibration is implied."""

import math
import struct
from dataclasses import replace
from itertools import combinations, permutations

import pytest

import gpu_accelerated_face_detection as package
from gpu_accelerated_face_detection import gallery
from gpu_accelerated_face_detection.analysis import AnalyzeRequest, Pair, Policy, Space
from gpu_accelerated_face_detection.gallery import ObservationPair, PersonConstraint


THRESHOLDS = (("linkage", .8), ("attachment", .8), ("margin", .05), ("support", 2))


def session(thresholds=THRESHOLDS, **options):
    return package.open_gallery_reference(
        profile="f", spaces=(Space(id="x", dimension=2),),
        policy=Policy(id="p", weights=(("x", 1.),), thresholds=thresholds), **options,
    )


def request(rows, **changes):
    return gallery.ProposeRequest(**(dict(
        token="t", profile="f", revision="r", policy="p", rows=rows,
        prototypes={}, mode="reconcile",
    ) | changes))


def test_only_complete_explicit_policy_advertises_proposals():
    assert session().describe().operations == ("rank", "propose")
    for thresholds in ((), THRESHOLDS[:-1], THRESHOLDS[:-1] + (("support", 1.5),),
                       (("linkage", -2),) + THRESHOLDS[1:]):
        provider = session(thresholds)
        assert provider.describe().operations == ("rank",)
        assert provider.propose(request({})).status == "unavailable"
    assert package.open_session().propose(request({})).status == "unavailable"
    result = session().propose(request({}))
    assert (result.status, result.token, result.profile, result.revision, result.operation) == (
        "ok", "t", "f", "r", "propose",
    )
    assert result.groups == result.unassigned == () and result.review == {}


def test_misrouting_is_refused_before_probing_or_reading_the_gallery():
    calls = []
    provider = session(cancelled=lambda: calls.append(1))
    sample = request(None)
    pixels = AnalyzeRequest(token="t", profile="f", photo="a", width=1, height=1, rgb=b"rgb")
    rank = gallery.RankRequest(token="t", profile="f", revision="r", policy="p",
                               query=None, rows={}, limit=1)
    for operation, wrong in (("rank", sample), ("analyze", sample), ("reembed", sample),
                             ("propose", rank), ("propose", pixels),
                             ("propose", replace(sample, policy="wrong"))):
        failure = getattr(provider, operation)(wrong)
        assert failure.status == "invalid-input" and failure.reason == "request-binding"
        assert (failure.token, failure.profile, failure.operation) == ("t", "f", operation)
        if operation in ("rank", "propose"):
            assert failure.revision == ("" if wrong is pixels else "r")
        else:
            assert failure.photo == ""
    assert not calls


def face(key, score=1., tier="clear"):
    return gallery.GalleryRow(
        photo=key, burst=key, tier=tier, vectors={"x": struct.pack("<ff", score, math.sqrt(1-score**2))},
    )


def test_proposal_reads_shared_vectors_once_for_distinct_faces():
    class Once(dict):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            if self.reads > 1:
                raise AssertionError("duplicate branch read")
            return super().__getitem__(key)

    vectors = Once(face("A").vectors)
    rows = {key: replace(face(key), vectors=vectors) for key in ("A", "B")}
    result = session().propose(request(rows))
    assert result.status == "ok" and vectors.reads == 1
    assert [group.members for group in result.groups] == [("A", "B")]


def owner_pair(first, second):
    """Build an unordered owner fact for synthetic observation IDs."""
    return ObservationPair(first=first, second=second)


def known(prototypes, **changes):
    return gallery.Constraints(memberships=tuple(
        PersonConstraint(observation=key, person=person) for person, keys in prototypes.items() for key in keys
    ), **changes)


def membership(result):
    assert isinstance(result, gallery.Proposal)
    return {group.person: group.members for group in result.groups}


@pytest.mark.parametrize("operation, source", [
    ("rank", "query"), ("rank", "rows"), ("rank", "vectors"),
    ("propose", "rows"), ("propose", "vectors"), ("propose", "prototypes"),
])
@pytest.mark.parametrize("step", ["length", "iterator", "advance", "lookup", "end"])
def test_gallery_stops_before_next_disconnected_read(operation, source, step):
    """Observe every external step, including nested readers and exhaustion."""
    events = []
    target = (source, step)

    def read(name, action):
        events.append((name, action))
        if target in events[:-1] or (fault and events[-1] == target):
            raise FileNotFoundError

    class Reader(dict):
        def __init__(self, name, data):
            super().__init__(data)
            self.name = name

        def __len__(self):
            read(self.name, "length")
            return super().__len__()

        def __iter__(self):
            read(self.name, "iterator")
            self.keys_iter = super().__iter__()
            return self

        def __next__(self):
            key = next(self.keys_iter, None)
            read(self.name, "advance" if key else "end")
            if key is None:
                raise StopIteration
            return key

        def __getitem__(self, key):
            read(self.name, "lookup")
            return super().__getitem__(key)

    row = face("A")
    rows = Reader("rows", {"a": replace(row, vectors=Reader("vectors", row.vectors))})
    if operation == "rank":
        sample = gallery.RankRequest(
            token="t", profile="f", revision="r", policy="p", rows=rows, limit=1,
            query=gallery.Query(observation="q", photo="B", vectors=Reader("query", row.vectors)),
        )
    else:
        prototypes = {"P": ("a",)}
        sample = request(rows, constraints=known(prototypes), prototypes=Reader("prototypes", prototypes))
    run = getattr(session(cancelled=lambda: target in events), operation)
    fault = True
    assert run(sample).status == "failed"
    assert events[-1] == target
    events.clear()
    fault = False
    assert run(sample).status == "cancelled"
    assert events[-1] == target
    events.clear()
    target = None
    assert run(sample).status == "ok"
    assert len(set(events)) == len(events)


@pytest.mark.parametrize("operation", ["rank", "propose"])
@pytest.mark.parametrize("history", [False, True])
def test_stored_exhaustion_releases_gallery_borrows(operation, history):
    import gc
    import weakref

    stop = StopIteration()
    if history:
        try:
            raise stop
        except StopIteration:
            pass
    prior = stop.__traceback__
    exhausted = False

    # The iterator itself owns neither the rows nor the other request mapping.
    class Empty:
        def __iter__(self):
            return self

        def __next__(self):
            nonlocal exhausted
            exhausted = True
            raise stop

    class Rows(dict):
        def __iter__(self):
            return Empty()

    class Marker(dict):
        pass

    rows = Rows()
    sibling = Marker()
    active = session()
    if operation == "rank":
        sibling.update(face("A").vectors)
        sample = gallery.RankRequest(
            token="t", profile="f", revision="r", policy="p", rows=rows, limit=1,
            query=gallery.Query(observation="q", photo="B", vectors=sibling),
        )
    else:
        sample = request(rows, prototypes=sibling)
    borrowed = weakref.ref(rows), weakref.ref(sibling)
    result = getattr(active, operation)(sample)
    assert exhausted and result.status == "ok"
    del sample, rows, sibling
    gc.collect()
    assert tuple(ref() for ref in borrowed) == (None, None)
    assert stop.__traceback__ is prior


@pytest.mark.parametrize("tier", ["clear", "weak"])
@pytest.mark.parametrize("mode", ["incremental", "reconcile"])
def test_winner_support_runner_below_cutoff_and_correction(tier, mode):
    prototypes = {"P": ("a", "b"), "Q": ("c", "d")}
    rows = {k: face(k, s) for k, s in zip("abcd", [.82, .81, .79, .78])}
    rows["q"] = face("q", tier=tier)
    sample = request(rows, prototypes=prototypes, constraints=known(prototypes), mode=mode)
    provider = session()
    for score in (.79, .82):
        disputed = provider.propose(replace(sample, rows=rows | {"c": face("c", score)}))
        assert disputed.unassigned == ("q",) and "margin" in disputed.review["q"]
    held = provider.propose(replace(sample, constraints=known(
        prototypes, rejections=(PersonConstraint(observation="q", person="P"),),
    )))
    assert held.unassigned == ("q",)
    rows.update(c=face("c", .74), d=face("d", .73))
    result = provider.propose(sample)
    assert membership(result) == {"P": ("a", "b", "q"), "Q": ("c", "d")}
    group = result.groups[0]
    assert group.exemplars == ("a", "b")
    evidence, = group.scores
    assert (evidence.kind, evidence.first, evidence.second) == ("attachment", "q", "a")
    assert evidence.score == pytest.approx(.82)
    for conflict in (
        {"rejections": (PersonConstraint(observation="q", person="P"),)},
        {"separations": (owner_pair("q", "b"),)},
    ):
        corrected = provider.propose(replace(sample, constraints=known(prototypes, **conflict)))
        assert corrected.unassigned == ("q",)
    # A rejected competitor is no longer a compatible runner.
    rows.update(c=face("c", .83))
    corrected = provider.propose(replace(sample, constraints=known(
        prototypes, rejections=(PersonConstraint(observation="q", person="Q"),),
    )))
    assert membership(corrected)["P"] == ("a", "b", "q")


@pytest.mark.parametrize("mode", ["incremental", "reconcile"])
@pytest.mark.parametrize("p_score, expected", [
    (.91, ("margin", "possible-repeat")),
    (.99, ("possible-repeat",)),
    (.85, None),
])
def test_possible_repeat_competes_without_automatic_attachment(mode, p_score, expected):
    prototypes = {"P": ("a", "b"), "Q": ("c", "d")}
    rows = {k: face(k, s) for k, s in zip("abcd", (p_score, p_score - .01, .93, .92))}
    rows.update(q=face("scene"), reflection=face("scene"))
    hint = Pair(first="q", second="reflection", kind="possible-repeat")
    owner = known(prototypes, links=(owner_pair("reflection", "a"),))
    sample = request(rows, prototypes=prototypes, constraints=owner, mode=mode, pairs=(hint,))
    provider = session()
    result = provider.propose(sample)
    if expected:
        assert result.unassigned == ("q",)
        assert result.review["q"] == expected
    else:
        assert membership(result)["Q"] == ("c", "d", "q")
        assert result.review["q"] == ("possible-repeat",)
    assert membership(result)["P"] == ("a", "b", "reflection")
    assert provider.propose(replace(
        sample, rows=dict(reversed(rows.items())), pairs=(replace(hint, first="reflection", second="q"),),
        constraints=replace(owner, memberships=owner.memberships[::-1]),
    )) == result


@pytest.mark.parametrize("mode", ["incremental", "reconcile"])
def test_repeat_exception_is_pair_specific_after_owner_closure(mode):
    prototypes = {"P": ("a", "b"), "Q": ("c", "d")}
    rows = {k: face(k, s) for k, s in zip("abcd", (.91, .90, .93, .92))}
    rows.update(q=face("scene"), reflection=face("scene"), linked=face("other"))
    hint = Pair(first="q", second="reflection", kind="possible-repeat")
    owner = known(prototypes, links=(owner_pair("reflection", "a"), owner_pair("q", "linked")))
    sample = request(rows, prototypes=prototypes, constraints=owner, mode=mode, pairs=(hint,))
    provider = session()
    held = provider.propose(sample)
    assert membership(held)[None] == ("linked", "q")
    assert "margin" in held.review["linked"]
    for constraint in (
        dict(rejections=(PersonConstraint(observation="linked", person="P"),)),
        dict(separations=(owner_pair("linked", "b"),)),
    ):
        excluded = provider.propose(replace(sample, constraints=replace(owner, **constraint)))
        assert membership(excluded)["Q"] == ("c", "d", "linked", "q")
        assert excluded.review == {}
    linked = provider.propose(replace(sample, constraints=replace(
        owner, links=owner.links + (owner_pair("linked", "b"),),
    )))
    assert membership(linked)["P"] == ("a", "b", "linked", "q", "reflection")
    assert linked.review == {}
    # A second shared pair still blocks P, even within the same original.
    distinct = Pair(first="linked", second="reflection", kind="distinct")
    for pairs in ((hint,), (hint, distinct)):
        separate = provider.propose(replace(sample, rows=rows | {"linked": face("scene")}, pairs=pairs))
        assert membership(separate)["Q"] == ("c", "d", "linked", "q")
    repeated = provider.propose(replace(
        sample, rows=rows | {"linked": face("scene")}, pairs=(hint, replace(distinct, kind="possible-repeat")),
    ))
    assert membership(repeated)[None] == ("linked", "q")
    assert repeated.review["linked"] == ("margin", "possible-repeat")
    other_photo = provider.propose(replace(sample, rows=rows | {"linked": face("b")}))
    assert membership(other_photo)["Q"] == ("c", "d", "linked", "q")
    bystander = provider.propose(replace(
        sample, rows=rows | {"bystander": face("scene")},
        pairs=(hint, replace(distinct, first="bystander")),
    ))
    assert membership(bystander)["Q"] == ("bystander", "c", "d")
    assert "bystander" not in bystander.review


def test_burst_and_photo_repetitions_do_not_supply_independent_support():
    keys = tuple(f"a{i}" for i in range(20))
    for burst in ("event", None, "separate"):
        prototypes = {"P": keys, "Q": ("b", "c")}
        rows = {k: replace(face(k, .99), burst=k if burst == "separate" else burst,
                           photo="one" if burst == "separate" else k) for k in keys}
        rows.update(q=face("q", tier="weak"), b=face("b", .88), c=face("c", .87))
        result = session().propose(request(rows, constraints=known(prototypes), prototypes=prototypes))
        assert result.unassigned == ("q",) and "support" in result.review["q"]
        if burst == "event":
            assert result.groups[0].exemplars == ("a0",)


def test_person_rejection_does_not_reject_an_observation_with_the_same_id():
    rows = {k: face(k) for k in ("a", "b", "q", "P")}
    prototypes = {"P": ("a", "b")}
    facts = known(prototypes, rejections=(PersonConstraint(person="P", observation="q"),))
    sample = request(rows, prototypes=prototypes, constraints=facts, mode="incremental")
    provider = session()
    result = provider.propose(sample)
    assert membership(result) == {"P": ("P", "a", "b")}
    assert result.unassigned == ("q",)
    for bad in (
        replace(facts, rejections=(("P", "q"),)),
        replace(facts, links=(("a", "b"),)),
        replace(facts, separations=(("a", "q"),)),
        replace(facts, links=facts.rejections),
        replace(facts, separations=(Pair(first="a", second="q", kind="distinct"),)),
        replace(facts, memberships=(owner_pair("a", "P"),)),
    ):
        failure = provider.propose(replace(sample, constraints=bad))
        assert (failure.status, failure.reason) == ("invalid-input", "invalid-gallery")


def test_positive_closure_and_contradiction_are_atomic():
    rows = {k: face(k) for k in "abc"}
    sample = request(rows, constraints=gallery.Constraints(links=(owner_pair("a", "b"), owner_pair("b", "c"))))
    assert membership(session().propose(sample)) == {None: ("a", "b", "c")}
    a = PersonConstraint(observation="a", person="P")
    for bad in (
        dict(separations=(owner_pair("a", "c"),)),
        dict(memberships=(a, PersonConstraint(observation="c", person="Q"))),
        dict(memberships=(a,), rejections=(PersonConstraint(observation="c", person="P"),)),
    ):
        result = session().propose(replace(sample, constraints=replace(sample.constraints, **bad)))
        assert (result.status, result.reason) == ("invalid-input", "contradictory-constraints")
        assert not hasattr(result, "groups")


def angles(*degrees):
    return {key: face(key, math.cos(math.radians(angle)))
            for key, angle in zip("abcdef", degrees)}


def partition(result):
    assert isinstance(result, gallery.Proposal)
    members = [group.members for group in result.groups] + [(k,) for k in result.unassigned]
    assert sum(map(len, members)) == len({k for ids in members for k in ids})
    return set(members)


@pytest.mark.parametrize("pairs, extra", [
    ("a", None), ("abc", None), ("abc", 90), ("abc", 75), ("abc", 105), ("abc", 3),
])
def test_shared_events_cannot_displace_independent_neighbors(pairs, extra):
    provider = session()
    rows = {k: face(k, math.cos(math.radians(angle))) for k, angle in (("q", 10), ("z", 40))}
    for angle, name in enumerate(pairs):
        for event in "12":
            key = name + event
            rows[key] = replace(face(key, math.cos(math.radians(angle))), burst=event)
    links = [(name + "1", name + "2") for name in pairs]
    if extra is not None:
        for name in pairs[1:]:
            key = name + "3"
            rows[key] = replace(face(key, math.cos(math.radians(extra))), burst="3")
            links.append((name + "1", key))
    owner = gallery.Constraints(
        links=tuple(owner_pair(a, b) for a, b in links),
        separations=tuple(owner_pair(k, name + "1") for name in pairs for k in ("z" if name == "a" else "qz")),
    )
    sample = request(rows, constraints=owner)
    result = provider.propose(sample)
    # Only the close third event should win a nomination over q.
    if extra == 3:
        assert ("a1", "a2", "b1", "b2", "b3") in partition(result)
        assert ("q", "z") in partition(result)
    else:
        assert ("a1", "a2", "q") in partition(result)
        assert result.groups[0].scores[0].score == pytest.approx(math.cos(math.radians(10)))
    assert provider.propose(replace(sample, rows=dict(reversed(rows.items())), constraints=replace(
        owner, links=owner.links[::-1], separations=owner.separations[::-1],
    ))) == result


@pytest.mark.parametrize("middle, last, joined", [
    (70, 100, False), (65, 95, False), (70, 110, False), (60, 78, True),
])
def test_shared_burst_cannot_bridge_contracted_cores(middle, last, joined):
    provider = session()
    base = angles(0, 45, middle, last)
    for copies, delta in ((0, 0), (1, 0), (1, -.1), (20, .1)):
        rows = base.copy()
        for i in range(copies):
            key = f"e{i}"
            rows[key] = replace(face(key, math.cos(math.radians(middle + delta))), burst="c")
        result = provider.propose(request(rows))
        groups = partition(result)
        assert any("b" in group and "d" in group for group in groups) is joined
        assert set().union(*groups) == set(rows)
        assert provider.propose(request(dict(reversed(rows.items())))) == result


def test_independent_burst_mean_controls_evidence_cutoff_and_priority():
    rows = angles(15, 35, 35, 55)
    rows["c"] = replace(rows["c"], burst="b")
    owner = gallery.Constraints(links=(owner_pair("a", "b"), owner_pair("c", "d")))
    vectors = {k: struct.unpack("<ff", row.vectors["x"]) for k, row in rows.items()}
    # The full mean is .911, but assigning the shared burst to only
    # one side gives .853. Use the lower of the two direct reductions.
    expected = min(math.fsum(math.sumprod(vectors[x], vectors[y]) for x, y in pairs) / 2
                   for pairs in (("ac", "ad"), ("ad", "bd")))
    sample = request(rows, constraints=owner)
    accepted = session((("linkage", expected),) + THRESHOLDS[1:]).propose(sample)
    assert partition(accepted) == {tuple("abcd")}
    assert accepted.groups[0].scores[0].score == expected
    above = math.nextafter(expected, math.inf)
    refused = session((("linkage", above),) + THRESHOLDS[1:]).propose(sample)
    assert partition(refused) == {tuple("ab"), tuple("cd")}
    # .893 beats independent .853 but loses to the inflated full mean.
    competing = replace(owner, separations=(owner_pair("d", "e"),))
    result = session().propose(request(rows | {"e": face("e")}, constraints=competing))
    assert partition(result) == {tuple("abe"), tuple("cd")}


@pytest.mark.parametrize("coefficients, added, expected", [
    ((1, 0, 1, -.5, 3), "S", .25),       # Unchanged A against B and S.
    ((1, 3, .5, 1.25, 1), "S", .75),     # Opposite direction now wins.
    ((1, 3, .5, 1.25, 1.5), "A", 1.0625),  # Both operands involving A change.
])
def test_join_reuses_only_unchanged_independent_means(coefficients, added, expected):
    # Exact binary offsets keep all three edges within the priority guard.
    # After the join the respective minimum offsets are 1*(1-.5)/2,
    # .5*(1+2)/2 and .5*(1.25+3)/2, in units of step squared.
    base, step = 1 - 2**-20, 2**-24
    cutoff = base**2 + expected * step**2
    for x, y, z in permutations("abc"):
        keys = (x + "1", x + "2", y + "1", y + "2", z + "1")
        rows = {
            key: replace(face(key), burst=event, vectors={"x": struct.pack("<ff", base, c * step)})
            for key, event, c in zip(keys, ("A", "S", "B", "S", added), coefficients)
        }
        owner = gallery.Constraints(links=(owner_pair(*keys[:2]), owner_pair(*keys[2:4])))
        sample = request(rows, constraints=owner)
        accepted = session((("linkage", cutoff),) + THRESHOLDS[1:]).propose(sample)
        assert partition(accepted) == {tuple(sorted(rows))}
        assert accepted.groups[0].scores[-1].score == cutoff
        above = math.nextafter(cutoff, math.inf)
        refused = session((("linkage", above),) + THRESHOLDS[1:]).propose(sample)
        assert partition(refused) == {tuple(sorted((*keys[:2], keys[4]))), keys[2:4]}


@pytest.mark.parametrize("inner", [False, True])
@pytest.mark.parametrize("extra", [0., 2**-53])
@pytest.mark.parametrize("seed, added", ["ab", "ba"])
def test_extended_mean_retains_unrounded_sums(inner, extra, seed, added):
    # Both rivals tie against the seed, so ID chooses the added frame.
    # Its tiny coordinate either leaves the exact sum halfway between
    # floats or carries it to the next float. Exercise both fsum levels.
    anchor = .375 if inner else .25
    vectors = {
        seed + "1": (1., 0., 0.),
        seed + "2": (2**-53, 1., 0.),
        seed + "3": (.25, anchor, math.sqrt(1 - .25**2 - anchor**2)),
        added: (extra, 1., 0.),
        "c": (1., 0., 0.),
    }
    rows = {
        key: replace(face(key), burst="S" if inner and key in (seed + "1", seed + "2", added) else key,
                     vectors={"x": struct.pack("<fff", *vector)})
        for key, vector in vectors.items()
    }
    owner = gallery.Constraints(links=tuple(owner_pair(seed + "1", seed + i) for i in "23"))
    expected = ((math.fsum([1., 2**-53, extra]) / 3 + .25) / 2 if inner
                else math.fsum([1., 2**-53, .25, extra]) / 4)
    sample = request(rows, constraints=owner)
    for cutoff in (expected, math.nextafter(expected, math.inf)):
        provider = package.open_gallery_reference(
            profile="f", spaces=(Space(id="x", dimension=3),),
            policy=Policy(id="p", weights=(("x", 1.),),
                          thresholds=(("linkage", cutoff),) + THRESHOLDS[1:]),
        )
        result = provider.propose(sample)
        if cutoff == expected:
            assert partition(result) == {tuple(sorted(rows))}
            assert result.groups[0].scores[-1].score == expected
        else:
            assert partition(result) == {tuple(sorted(rows.keys() - {"c"})), ("c",)}


def test_minority_independent_event_keeps_inclusive_cutoff():
    rows = angles(0, 0, 30, 0, 0)
    rows["d"] = replace(rows["d"], burst="a")
    rows["e"] = replace(rows["e"], burst="b")
    owner = gallery.Constraints(links=(owner_pair("a", "b"), owner_pair("a", "c"), owner_pair("d", "e")))
    sample = request(rows, constraints=owner)
    # Only c is independent. Both d and e are the x unit vector.
    expected = struct.unpack("<ff", rows["c"].vectors["x"])[0]
    accepted = session((("linkage", expected),) + THRESHOLDS[1:]).propose(sample)
    assert partition(accepted) == {tuple("abcde")}
    assert accepted.groups[0].scores[0].score == expected
    above = math.nextafter(expected, math.inf)
    refused = session((("linkage", above),) + THRESHOLDS[1:]).propose(sample)
    assert partition(refused) == {tuple("abc"), tuple("de")}


@pytest.mark.parametrize("scores, linked_wins", [((1., .5, .95), False), ((.95, .99, .96), True)])
def test_nomination_preserves_distinct_candidates_in_one_burst(scores, linked_wins):
    provider = session()
    for first, second, other, query in permutations("abcd"):
        rows = {k: replace(face(k, s), burst="B") for k, s in zip((first, second, other), scores)}
        rows[query] = face(query)
        owner = gallery.Constraints(links=(owner_pair(first, second),), separations=(owner_pair(second, other),))
        result = provider.propose(request(rows, constraints=owner))
        winner = (first, second, query) if linked_wins else (other, query)
        assert tuple(sorted(winner)) in partition(result)


@pytest.mark.parametrize("tied, size, linked", [
    (False, 40, False), (False, 80, False), (True, 40, False), (True, 80, False),
    (True, 32, True), (True, 64, True),
])
def test_growing_shared_burst_bounds_direct_work(monkeypatch, tied, size, linked):
    from gpu_accelerated_face_detection import _proposals

    provider = package.open_gallery_reference(
        profile="f", spaces=(Space(id="x", dimension=3),),
        policy=Policy(id="p", weights=(("x", 1.),), thresholds=THRESHOLDS),
    )
    rows = {}
    for i in range(size + 2):
        key = f"{i:03}"
        angle = math.radians((i - 2) / (size - 1))
        if tied:
            radius = math.sqrt(1 - .97**2)
            vector = (1., 0., 0.) if i < 2 else (
                .97, radius * math.sin(angle), radius * math.cos(angle),
            )
        else:
            theta = math.radians(i) if i < 2 else math.radians(10) + angle
            vector = (math.cos(theta), math.sin(theta), 0.)
        rows[key] = replace(face(key), burst=key if i < 2 else "frames",
                            vectors={"x": struct.pack("<fff", *vector)})
    evidence_order = tuple(rows)[1:]
    anchors = [struct.unpack("<fff", row.vectors["x"]) for row in list(rows.values())[:2]]
    links = []
    if linked:
        # The first burst has many originals, but still one vote. Growing
        # "frames" leaves both anchor bursts unchanged against every rival.
        for i in range(1, size):
            key = f"000-{i:03}"
            rows[key] = replace(rows["000"], photo=key)
            links.append(owner_pair("000", key))
    direct = _proposals._dot
    calls = 0

    def count(*args):
        nonlocal calls
        calls += 1
        return direct(*args)

    monkeypatch.setattr(_proposals, "_dot", count)
    sample = request(rows, constraints=gallery.Constraints(links=tuple(links)))
    result = provider.propose(sample)
    assert partition(result) == {tuple(sorted(rows))}
    evidence = result.groups[0].scores
    assert tuple(item.second for item in evidence) == evidence_order
    assert evidence[0].score == math.sumprod(*anchors)
    for item in evidence[1:]:
        frame = struct.unpack("<fff", rows[item.second].vectors["x"])
        assert item.score == math.fsum(math.sumprod(a, frame) for a in anchors) / 2
    forward = calls
    calls = 0
    assert provider.propose(replace(sample, rows=dict(reversed(rows.items())))) == result
    assert 0 < max(forward, calls) <= 5 * len(rows)**2


@pytest.mark.parametrize("events", [None, 1, 2, 64])
def test_growing_full_mean_bounds_direct_work(monkeypatch, events):
    from gpu_accelerated_face_detection import _proposals

    size = 64
    width = size + 1 if events is None else 2
    provider = package.open_gallery_reference(
        profile="f", spaces=(Space(id="x", dimension=width),),
        policy=Policy(id="p", weights=(("x", 1.),), thresholds=THRESHOLDS),
    )
    # Distinct frames tie against each anchor and one another. The
    # already joined frames pull the full mean below the independent one.
    cosine = 15/16 if events is None else 1 - 2**-18
    rows = {}
    expected = [1.]
    joined = set()
    for i in range(2 * size + 1):
        key = f"{i:03}"
        vector = [1.] + [0.] * (width - 1)
        burst = "A" if i < size else "B"
        if i > size:
            frame = i - size
            vector[0] = cosine
            if events is None:
                vector[frame] = math.sqrt(31) / 16
                burst = "S"
            else:
                # The second coordinate distinguishes shapes without
                # changing any rounded dot at fixed dimension.
                vector[1] = frame * 2**-80
                burst = str((frame - 1) * events // size)
            terms = [cosine, cosine] + [cosine**2] * len(joined)
            expected.append(math.fsum(terms) / len(terms))
            joined.add(burst)
        rows[key] = replace(face(key), burst=burst, vectors={"x": struct.pack(f"<{width}f", *vector)})
    links = tuple(owner_pair("000", key) for key in tuple(rows)[1:size])
    direct = _proposals._dot
    calls = 0

    def count(*args):
        nonlocal calls
        calls += 1
        return direct(*args)

    monkeypatch.setattr(_proposals, "_dot", count)
    sample = request(rows, constraints=gallery.Constraints(links=links))
    result = provider.propose(sample)
    assert partition(result) == {tuple(rows)}
    evidence = result.groups[0].scores
    assert tuple(item.second for item in evidence) == tuple(rows)[size:]
    assert [item.score for item in evidence] == expected
    forward = calls
    calls = 0
    assert provider.propose(replace(sample, rows=dict(reversed(rows.items())))) == result
    assert 0 < max(forward, calls) <= 5 * len(rows)**2


@pytest.mark.parametrize("size, repeated, bridge", [(32, False, False), (64, True, True)])
def test_interleaved_extensions(monkeypatch, size, repeated, bridge):
    from gpu_accelerated_face_detection import _linkage, _proposals

    # Each sign's mean decreases after every join, so the two signs
    # alternate. Tiny coordinates distinguish shapes without changing dots.
    c = 1 - 2**-18
    rows, links, expected = {}, [], {}
    for sign, first, second in ((1, "a", "c"), (-1, "b", "d")):
        rows[first], rows[second] = face(first, sign), face(second, sign)
        members = [first, second]
        evidence = [(first, second, 1.)]
        events = set()
        for i in range(size):
            root = f"{first}g{i:03}0"
            # Every prior event contributes c², including the repeated
            # event. Dropping it from the growing side only raises the mean.
            terms = [c, c] + [c*c] * len(events)
            evidence.append((first, root, math.fsum(terms) / len(terms)))
            for j in range(2 if repeated else 8):
                key = f"{first}g{i:03}{j}"
                burst = first + "S" if repeated and not j else key
                events.add(burst)
                members.append(key)
                rows[key] = replace(face(key), burst=burst,
                                    vectors={"x": struct.pack("<ff", sign * c, (i + 1) * 2**-80)})
                if j:
                    links.append(owner_pair(root, key))
        expected[tuple(sorted(members))] = evidence
    if bridge:
        # Both sets of anchors receive nominations from the owner pair,
        # but its opposing vectors give zero linkage to either sign.
        rows.update(z1=face("z1"), z2=face("z2", -1))
        links.append(owner_pair("z1", "z2"))
        expected["z1", "z2"] = []

    # A retired endpoint can leak without changing the published result.
    begin = _linkage._Extensions.begin_join

    def check_survivors(cache, left, right, bursts):
        unaffected = {key for key in cache.pending if {left, right}.isdisjoint(key)}
        begin(cache, left, right, bursts)
        assert cache.pending.keys() == unaffected

    monkeypatch.setattr(_linkage._Extensions, "begin_join", check_survivors)
    direct = _proposals._dot
    calls = 0

    def count(*args):
        nonlocal calls
        calls += 1
        return direct(*args)

    monkeypatch.setattr(_proposals, "_dot", count)
    sample = request(rows, constraints=gallery.Constraints(links=tuple(links)))
    provider = session()
    result = provider.propose(sample)
    assert partition(result) == set(expected)
    assert not result.unassigned and not result.review
    for group in result.groups:
        assert [(s.first, s.second, s.score) for s in group.scores] == expected[group.members]
    forward = calls
    calls = 0
    reverse = replace(sample, rows=dict(reversed(rows.items())),
                      constraints=gallery.Constraints(links=tuple(reversed(links))))
    assert provider.propose(reverse) == result
    assert 0 < max(forward, calls) <= 2 * len(rows)**2


@pytest.mark.parametrize("size, perturb, distinct, singleton, tiers", [
    (40, 0., False, None, False), (5, 2**-24, False, None, False),
    (40, 0., True, None, False), (40, 2**-24, True, None, False),
    (40, 0., True, (0., 1.), False), (40, 0., True, (0., -1.), False),
    (12, 0., True, (.8, -.6), False),
    pytest.param(40, 0., True, None, True, id="two-tiers"),
])
def test_equivalent_multi_event_extensions(monkeypatch, size, perturb, distinct, singleton, tiers):
    from random import Random

    from gpu_accelerated_face_detection import _proposals

    # Distinct photos in eight events per owner component. The tiny
    # coordinate distinguishes components or even individual frames without
    # changing rounded dots. Distinct frames exhaust the raw pair cache.
    coefficients = [1 - 2**-18] * 8
    coefficients[-1] -= perturb
    rows = {key: face(key) for key in ("a", "b")}
    links = []
    expected = [("a", "b", 1.)]
    history = []
    late = singleton is not None and singleton[0] > 0
    step = 2**-38 if late else 2**-80
    for i in range(1, size + 1):
        # The second tier competes only after the first exhausted the cache.
        if tiers and i == 14:
            coefficients = [1 - 2**-17] * 8
        first = f"c{i:02}-0"
        for event, c in enumerate(coefficients):
            key = f"c{i:02}-{event}"
            index = 8 * i + event if distinct else i
            rows[key] = replace(face(key), burst=str(event),
                                vectors={"x": struct.pack("<ff", c, index * step)})
            if key != first:
                links.append(owner_pair(first, key))
        # Each prior component contributes once within each event pair.
        means = [math.fsum(previous[e] * b for previous in history) / len(history)
                 for e in range(8) for b in coefficients] if history else []
        terms = coefficients * 2 + means
        expected.append(("a", first, math.fsum(terms) / len(terms)))
        history.append(coefficients)

    members = tuple(rows)
    cutoff = expected[-1][2] if perturb else .8
    if singleton:
        # Either disconnected or nominated below the floor. Only the late
        # contender can reach the floor, once all eight events have grown.
        rows["z"] = replace(face("z"), vectors={"x": struct.pack("<ff", *singleton)})
        if late:
            x, y = struct.unpack("<ff", rows["z"].vectors["x"])
            dots = [x * coefficients[0] + y * (8 * i + e) * step
                    for i in range(1, size + 1) for e in range(8)]
            assert len(set(dots)) == len(dots)
            means = [math.fsum(dots[e::8]) / size for e in range(8)]
            cutoff = math.fsum([x, x] + means) / 10
            assert cutoff != math.fsum([x, x] + dots[:8]) / 10
            expected.append(("a", "z", cutoff))

    direct = _proposals._dot
    calls = 0

    diagonal = None

    def count(left, right, weights):
        nonlocal calls, diagonal
        calls += 1
        if left is right and diagonal is None:
            diagonal = calls
        return direct(left, right, weights)

    monkeypatch.setattr(_proposals, "_dot", count)
    sample = request(rows, constraints=gallery.Constraints(links=tuple(links)))
    provider = session((("linkage", cutoff),) + THRESHOLDS[1:])
    result = provider.propose(sample)
    separate = singleton is not None and not late
    assert partition(result) == ({members, ("z",)} if separate else {tuple(rows)})
    assert result.unassigned == (("z",) if separate else ()) and not result.review
    assert [(s.first, s.second, s.score) for s in result.groups[0].scores] == expected
    assert 0 < calls <= 2 * len(rows)**2
    calls = 0
    reverse = replace(sample, rows=dict(reversed(rows.items())),
                      constraints=gallery.Constraints(links=tuple(reversed(links))))
    assert provider.propose(reverse) == result
    assert 0 < calls <= 2 * len(rows)**2
    if singleton or tiers:
        calls = 0
        items = list(rows.items())
        rng = Random(75)
        rng.shuffle(items)
        if tiers:
            rng.shuffle(links)
        shuffled = replace(sample, rows=dict(items), constraints=gallery.Constraints(links=tuple(links)))
        assert provider.propose(shuffled) == result
        assert 0 < calls <= 2 * len(rows)**2
    if distinct and not perturb:
        # Only the refinement compares an observation against itself.
        diagonal = None
        interrupted = session(cancelled=lambda: diagonal is not None).propose(sample)
        assert interrupted.status == "cancelled" and not hasattr(interrupted, "groups")
        assert calls == diagonal
        assert provider.propose(sample) == result
    if late:
        above = session((("linkage", math.nextafter(cutoff, math.inf)),) + THRESHOLDS[1:])
        rejected = above.propose(sample)
        assert partition(rejected) == {members, ("z",)}
        assert rejected.unassigned == ("z",)
    if perturb:
        above = session((("linkage", math.nextafter(cutoff, math.inf)),) + THRESHOLDS[1:])
        # All subsequent joins tie at this cutoff.
        ids = tuple(rows)
        assert partition(above.propose(sample)) == {
            ids[:10], *(ids[start:start + 8] for start in range(10, len(ids), 8)),
        }


@pytest.mark.parametrize("singleton", [False, True])
def test_reduction_tokens_distinguish_the_last_score_column(singleton):
    from gpu_accelerated_face_detection import _linkage

    # A and B have identical rounded rows. C differs only against the
    # last probe, either itself or a singleton isolated by the first probe.
    vectors = {"a": (1., 0.), "b": (1., 2**-80),
               "c": (1., 2**-30 if singleton else 2**-20)}
    if singleton:
        vectors["d"] = (1 - 2**-18, 2**-13)

    def score(left, right):
        return math.sumprod(vectors[left], vectors[right])

    assert [key for key in vectors if score("a", key) != score("c", key)] == [next(reversed(vectors))]
    tokens = _linkage._BatchTokens(vectors, lambda: None)
    assert tokens.token(["a"]) != tokens.token(["b"])
    tokens.refine(score)
    assert tokens.token(["a"]) == tokens.token(["b"]) != tokens.token(["c"])


def test_expanding_reduction_tokens_check_both_directions():
    from gpu_accelerated_face_detection import _linkage

    # Each pair agrees internally. The only distinguishing dot crosses
    # cohorts. Reintroduce a copy of b after it has shared a token with a.
    vectors = {"a": (1., 0.), "b": (1., 2**-30), "copy": (1., 2**-30),
               "x": (-1., 0.), "y": (-1., 0.),
               "c": (1., 2**-23), "d": (1., 2**-23 + 2**-46)}
    calls = set()

    def score(left, right):
        calls.add((left, right))
        return math.sumprod(vectors[left], vectors[right])

    assert [k for k in "abcd" if score("a", k) != score("b", k)] == ["d"]
    assert [k for k in "abcd" if score("c", k) != score("d", k)] == ["b"]
    tokens = _linkage._BatchTokens(vectors, lambda: None)
    tokens.refine(score, ["a", "b"])
    shared = tokens.token(["a"])
    assert shared == tokens.token(["b"])
    tokens.refine(score, ["copy", "x", "y"])
    assert shared == tokens.token(["copy"])
    mixed = tokens.token(["x", "b"])
    assert mixed == tokens.token(["a", "y"])
    calls.clear()
    tokens.refine(score, ["c", "d"])
    tokens.retain([{"stable": ["a", "y"], "moved": ["x", "b"], "copy": ["copy"]}])
    assert not any(left in "ab" and right in "ab" for left, right in calls)
    assert tokens.token(["a"]) != tokens.token(["b"]) == tokens.token(["copy"])
    assert mixed == tokens.token(["a", "y"]) != tokens.token(["x", "b"])
    assert tokens.token(["c"]) != tokens.token(["d"])


def test_repeated_splits_preserve_unrelated_burst_sums(monkeypatch):
    from gpu_accelerated_face_detection import _linkage, _proposals

    # Each late z distinguishes one more +/- pair in A. Their contributions
    # cancel in A's mean. No split changes any earlier S-to-S product.
    size = 20
    dimension = 2 * size + 2
    d, c, seed = 2**-9, 1 - 2**-17, 1 - 2**-18
    rows = {}

    def add(key, burst, x, coordinates):
        vector = [x] + [0.] * (dimension - 1)
        for index, value in coordinates.items():
            vector[index] = value
        data = struct.pack(f"<{dimension}f", *vector)
        rows[key] = gallery.GalleryRow(photo=key, burst=burst, tier="clear", vectors={"x": data})

    for i in range(1, size + 1):
        add(f"a{i:02}m", "A", 1., {size + i + 1: -2**-30})
        add(f"a{i:02}p", "A", 1., {size + i + 1: 2**-30})
    root = "a01m"
    links = tuple(owner_pair(root, key) for key in rows if key != root)
    add("b", "B", 1., {})
    add("r00", "S", seed, {1: d})
    expected = [(root, "b", 1.), (root, "r00", seed)]
    for i in range(1, size + 1):
        add(f"r{i:02}", "S", c, {i + 1: d})
        add(f"z{i:02}", "S", c, {i + 1: d, 1: -d, size + i + 1: d})
        mean = (seed * c + (i - 1) * c * c) / i
        expected.append((root, f"r{i:02}", math.fsum([c, c, mean]) / 3))
    for i in range(1, size + 1):
        # z's offset against r00 cancels its match with r_i.
        mean = (seed * c + size * c * c + (i - 1) * (c * c + d * d)) / (size + i)
        expected.append((root, f"z{i:02}", math.fsum([c, c, mean]) / 3))

    direct, reduce = _proposals._dot, _linkage._Extensions._sum
    dots = prefix = 0

    def count(*args):
        nonlocal dots
        dots += 1
        return direct(*args)

    def observe(self, first, second):
        nonlocal prefix
        before = dots
        result = reduce(self, first, second)
        if len(first) > 1:
            prefix += dots - before
        return result

    monkeypatch.setattr(_proposals, "_dot", count)
    monkeypatch.setattr(_linkage._Extensions, "_sum", observe)
    provider = package.open_gallery_reference(
        profile="f", spaces=(Space(id="x", dimension=dimension),),
        policy=Policy(id="p", weights=(("x", 1.),), thresholds=THRESHOLDS),
    )
    sample = request(rows, constraints=gallery.Constraints(links=links))
    result = provider.propose(sample)
    assert partition(result) == {tuple(sorted(rows))}
    assert [(s.first, s.second, s.score) for s in result.groups[0].scores] == expected
    assert prefix <= (2 * size + 1)**2
    prefix = 0
    reverse = replace(sample, rows=dict(reversed(rows.items())),
                      constraints=gallery.Constraints(links=tuple(reversed(links))))
    assert provider.propose(reverse) == result
    assert prefix <= (2 * size + 1)**2


@pytest.mark.parametrize("linked, repeated, outlier, shared", [
    (False, False, False, 0), (True, False, False, 0), (True, True, False, 0),
    (False, False, True, 0), (True, False, True, 0),
    (True, False, True, 1), (True, False, True, 2),
])
def test_equivalent_alternatives_keep_linkage_quadratic(monkeypatch, linked, repeated, outlier, shared):
    from gpu_accelerated_face_detection import _proposals

    provider = package.open_gallery_reference(
        profile="f", spaces=(Space(id="x", dimension=2), Space(id="y", dimension=2)),
        policy=Policy(id="p", weights=(("x", 1.), ("y", 0.)), thresholds=THRESHOLDS),
    )
    size = 64
    rows = {str(i): replace(face(str(i)), vectors={
        "x": struct.pack("<ff", 1., -0. if i % 2 else 0.), "y": face("y", i / size).vectors["x"],
    }) for i in range(size)}
    if repeated:
        rows["1"] = replace(rows["1"], burst="0")
    links = (("0", "1"),) if linked else ()
    if outlier:
        # Every cross dot is still one. Only the growing core is nonuniform.
        rows["0"] = replace(rows["0"], vectors=rows["0"].vectors | {"x": struct.pack("<ff", 1., 2**-13)})
        if linked:
            links = tuple((str(i), str(i + 1)) for i in range(0, size, 2))
            # Share one or both frames of every alternative. A private
            # event also requires the opposite independent comparison.
            if shared:
                links = links[1:]  # Two independent anchors for nomination.
            for pair in links:
                for key in pair[:shared]:
                    rows[key] = replace(rows[key], burst="S")
    owner = gallery.Constraints(links=tuple(owner_pair(a, b) for a, b in links))
    direct = _proposals._dot
    calls = 0

    def count(*args):
        nonlocal calls
        calls += 1
        return direct(*args)

    monkeypatch.setattr(_proposals, "_dot", count)
    result = provider.propose(request(rows, constraints=owner))
    assert partition(result) == {tuple(sorted(rows))}
    assert all(item.score == 1. for item in result.groups[0].scores)
    assert calls <= 2 * size**2
    constant = {key: replace(row, vectors=rows["1"].vectors) for key, row in rows.items()}
    calls = 0
    assert provider.propose(request(constant, constraints=owner)) == result
    assert calls <= 2 * size**2
    invalid = replace(rows["0"], vectors=rows["0"].vectors | {"y": b"invalid"})
    assert provider.propose(request({"0": invalid})).status == "invalid-input"
    missing = provider.propose(request({"0": face("0")}))
    assert missing.review == {"0": ("missing-branch",)}


@pytest.mark.parametrize("anchor, variation", [
    (1., False), (1., True), (1 - 2**-20, False), (1 - 2**-19, False),
])
def test_equivalent_alternatives_with_distinct_shared_events(monkeypatch, anchor, variation):
    from gpu_accelerated_face_detection import _proposals

    size = 64
    scale = 1 - 2**-20
    # A weaker anchor makes the independent mean win. Keep free-to-free
    # matches below the anchor as well, so the same nominations survive.
    alternative = scale - 2**-18 if anchor < scale else scale
    vectors = {"a": (anchor, 0.)}
    links = []
    outside = []
    for i in range(1, size + 1):
        fixed, free = f"b{i:03}", f"c{i:03}"
        vectors[fixed] = (scale, i * 2**-19)
        vectors[free] = (alternative, 2**-32 if variation and i == size else 0.)
        links.append(("a", fixed))
        outside.append(free)
    rows = {k: replace(face(k), burst=k[1:] or k, vectors={"x": struct.pack("<ff", *v)})
            for k, v in vectors.items()}
    direct = _proposals._dot
    calls = 0

    def count(*args):
        nonlocal calls
        calls += 1
        return direct(*args)

    monkeypatch.setattr(_proposals, "_dot", count)
    owner = gallery.Constraints(links=tuple(owner_pair(a, b) for a, b in links))
    result = session().propose(request(rows, constraints=owner))
    assert partition(result) == {tuple(sorted(rows))}
    if variation:
        outside.insert(0, outside.pop())
    batches = {rows[k].burst: [vectors[k]] for k in ("a", *(b for _, b in links))}
    assert [item.second for item in result.groups[0].scores] == outside
    for item in result.groups[0].scores:
        vector = vectors[item.second]
        shared = rows[item.second].burst
        means = {event: math.fsum(math.sumprod(v, vector) for v in batch) / len(batch)
                 for event, batch in batches.items()}
        full = math.fsum(means.values()) / len(means)
        del means[shared]
        independent = math.fsum(means.values()) / len(means)
        assert item.score == min(full, independent)
        batches[shared].append(vector)
    assert 0 < calls <= 2 * len(rows)**2


@pytest.mark.parametrize("winner, other", [("c", "d"), ("d", "c")])
@pytest.mark.parametrize("close", [False, True])
def test_equal_overlap_counts_keep_distinct_dropped_vectors(winner, other, close):
    rows = angles(0, 30, 0, 0)
    if close:
        # Both contenders survive priority pruning. Dropping b now
        # leaves the lower dot, reversing which event the winner shares.
        rows = angles(0, 0, 20, 20)
        rows["b"] = replace(rows["b"], vectors={"x": struct.pack("<ff", 1., 2**-50)})
    rows[winner] = replace(rows[winner], burst="a" if close else "b")
    rows[other] = replace(rows[other], burst="b" if close else "a")
    owner = gallery.Constraints(links=(owner_pair("a", "b"),), separations=(owner_pair("c", "d"),))
    vectors = {k: struct.unpack("<ff", row.vectors["x"]) for k, row in rows.items()}
    dots = [math.sumprod(vectors[k], vectors[winner]) for k in "ab"]
    expected = math.fsum(dots) / 2
    assert min(dots) < expected < max(dots)
    result = session().propose(request(rows, constraints=owner))
    assert partition(result) == {("a", "b", winner), (other,)}
    assert result.groups[0].scores[0].score == expected


def test_uniform_equal_shapes_keep_distinct_close_dots():
    rows = angles(20, 0, 0)
    rows["c"] = replace(rows["c"], vectors={"x": struct.pack("<ff", 1., 2**-50)})
    owner = gallery.Constraints(separations=(owner_pair("b", "c"),))
    expected = math.sumprod(*(struct.unpack("<ff", rows[k].vectors["x"]) for k in "ac"))
    assert expected > struct.unpack("<ff", rows["a"].vectors["x"])[0]
    result = session().propose(request(rows, constraints=owner))
    assert partition(result) == {("a", "c"), ("b",)}
    assert result.groups[0].scores[0].score == expected


@pytest.mark.parametrize("bins", [8, 16])
@pytest.mark.parametrize("shared", [False, True])
def test_uniform_histogram_work_across_contractions(monkeypatch, bins, shared):
    from gpu_accelerated_face_detection import _linkage

    rows = {}
    for size in range(1, bins + 1):
        for i in range(size):
            key = f"a{size:02}-{i}"
            rows[key] = replace(face(key), burst=str(size))
    owner = gallery.Constraints(links=tuple(owner_pair("a01-0", key) for key in list(rows)[1:]))
    outside = tuple(f"b{i:03}" for i in range(len(rows)))
    for i, key in enumerate(outside):
        event = str(i + 1) if shared and i < bins else key
        rows[key] = replace(face(key), burst=event)

    reduce = _linkage._uniform_linkage
    products = 0

    def count(left, right, dot, check):
        nonlocal products
        products += len(left) * len(right)
        return reduce(left, right, dot, check)

    monkeypatch.setattr(_linkage, "_uniform_linkage", count)
    sample = request(rows, constraints=owner)
    provider = session()
    result = provider.propose(sample)
    assert partition(result) == {tuple(sorted(rows))}
    assert [(item.first, item.second, item.score) for item in result.groups[0].scores] == [
        ("a01-0", key, 1.) for key in outside
    ]
    forward = products
    products = 0
    assert provider.propose(replace(sample, rows=dict(reversed(rows.items())), constraints=replace(
        owner, links=owner.links[::-1],
    ))) == result
    # One growing histogram against a single shape, plus singleton edges.
    assert 0 < max(forward, products) <= len(outside) * (bins + 2)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_uniform_linkage_preserves_both_roundings_and_overlap_guards(shared, reverse):
    rows = {}
    links = []
    for prefix, value, sizes in zip("ba" if reverse else "ab", (.9999, .9), ((3, 1, 1, 1), (3, 9))):
        for event, size in enumerate(sizes):
            burst = "shared" if shared and not event else f"{prefix}{event}"
            for i in range(size):
                key = f"{prefix}{event}{i}"
                rows[key] = replace(face(key, value), burst=burst)
                if event or i:
                    links.append((f"{prefix}00", key))

    # The eight pair means round up in aggregate. Excluding the shared
    # event from the two-event core lowers the result by exactly one ulp.
    dot = math.sumprod(*(struct.unpack("<ff", rows[k].vectors["x"]) for k in ("a00", "b00")))
    expected = dot if shared else math.nextafter(dot, math.inf)
    sample = request(rows, constraints=gallery.Constraints(links=tuple(owner_pair(a, b) for a, b in links)))
    accepted = session((("linkage", expected),) + THRESHOLDS[1:]).propose(sample)
    assert partition(accepted) == {tuple(sorted(rows))}
    evidence, = accepted.groups[0].scores
    assert evidence.score == expected
    above = math.nextafter(expected, math.inf)
    refused = session((("linkage", above),) + THRESHOLDS[1:]).propose(sample)
    assert partition(refused) == {tuple(sorted(k for k in rows if k.startswith(p))) for p in "ab"}


@pytest.mark.parametrize("rejections", [
    (),
    (PersonConstraint(observation="x1", person="P"),),
    (PersonConstraint(observation="x2", person="P"),),
    (PersonConstraint(observation="x1", person="P"), PersonConstraint(observation="x2", person="P")),
    (PersonConstraint(observation="x1", person="P"), PersonConstraint(observation="x2", person="R")),
])
def test_only_active_discovery_conflicts_distinguish_repeated_frames(rejections):
    rows = {k: face(k, math.cos(math.radians(angle)))
            for k, angle in (("a", 40), ("q", 70), ("b", 74), ("p", 150), ("r", 170))}
    for key in ("x1", "x2"):
        rows[key] = replace(face(key, math.cos(math.radians(75))), burst="X")
    owner = gallery.Constraints(
        memberships=(PersonConstraint(observation="p", person="P"),
                     PersonConstraint(observation="r", person="R")),
        separations=(owner_pair("q", "b"),), rejections=rejections,
    )
    provider = session()
    bystander = rows | {"y": face("x1", -1.)}
    for current, conflicts, exchangeable in (
        (rows, (), True),
        (bystander, (owner_pair("x2", "y"),), True),
        (bystander, (), False),
        (rows | {"y": face("y", -1.)}, (owner_pair("x2", "y"),), False),
    ):
        # A bystander in x1's photo distinguishes the frames unless x2
        # also conflicts with that same candidate through an owner fact.
        facts = replace(owner, separations=owner.separations + conflicts)
        result = provider.propose(request(current, constraints=facts))
        assert (("a", "q") in partition(result)) is exchangeable
        assert ("q" in result.unassigned) is not exchangeable
        assert all(not {"q", "b"} <= set(group.members) for group in result.groups)
        assert provider.propose(request(dict(reversed(current.items())), constraints=replace(
            facts, memberships=facts.memberships[::-1], separations=facts.separations[::-1],
            rejections=rejections[::-1],
        ))) == result


@pytest.mark.parametrize("same_photo", [True, False])
def test_mutually_excluded_frames_keep_separate_votes(same_photo):
    rows = angles(1, 2)
    rows.update(x=face("scene"), y=replace(face("scene"), photo="scene" if same_photo else "other"))
    exclusions = (owner_pair("a", "b"),) if same_photo else (owner_pair("a", "b"), owner_pair("x", "y"))
    sample = request(rows, constraints=gallery.Constraints(separations=exclusions))
    result = session().propose(sample)
    assert partition(result) == {("a", "x"), ("b", "y")}
    assert session().propose(replace(sample, rows=dict(reversed(rows.items())))) == result


def test_exchangeable_frames_cannot_nominate_again_after_the_first_joins():
    rows = angles(0, 33, 50)
    for copies in (0, 20):
        for i in range(copies):
            rows[f"copy{i}"] = replace(rows["b"], photo=f"copy{i}")
        result = session().propose(request(rows))
        # b prefers c. Their mean to a is below cutoff, even though
        # each copy alone would clear it via the shared neighbor c.
        assert partition(result) == {("a",), ("b", "c")} | {(f"copy{i}",) for i in range(copies)}
        assert result.review == {}


@pytest.mark.parametrize("degrees, expected", [
    ((0, 15, 32), {("a", "b", "c")}),
    ((0, 20, 50), {("a", "b"), ("c",)}),
])
def test_reconcile_requires_all_pairs_and_checks_entire_union(degrees, expected):
    rows = angles(*degrees)
    assert partition(session().propose(request(rows, mode="incremental"))) == {("a",), ("b",), ("c",)}
    for order in permutations(rows.items()):
        sample = request(dict(order))
        result = session().propose(sample)
        assert partition(result) == expected
        limited = replace(sample, constraints=gallery.Constraints(separations=(owner_pair("a", "c"),)))
        assert partition(session().propose(limited)) == {("a", "b"), ("c",)}


def test_linkage_equal_burst_pair_mass_even_when_repeated():
    for repeats in (1, 10):
        rows = {"y": face("y", .72), "z": face("z", .72)}
        for i in range(repeats):
            for name, value in (("x", .99), ("w", .69)):
                key = f"{name}{i}"
                rows[key] = replace(face(key, value), burst="X")
        owner = gallery.Constraints(links=tuple(owner_pair("y", k) for k in rows if k != "y"))
        sample = request(rows | {"q": face("q")}, constraints=owner)
        assert partition(session().propose(sample)) == {tuple(sorted(rows)), ("q",)}
        accepted = session((("linkage", .75),) + THRESHOLDS[1:]).propose(sample)
        assert partition(accepted) == {tuple(sorted(sample.rows))}
        evidence, = accepted.groups[0].scores
        assert evidence.kind == "linkage" and evidence.score == pytest.approx(.76)


def test_missing_burst_on_one_original_cannot_seed_a_shared_event():
    rows = {"b1": replace(face("B"), burst="S"), "b2": replace(face("B"), burst=None),
            "q": replace(face("Q"), burst="S")}
    owner = gallery.Constraints(links=(owner_pair("b1", "b2"),))
    provider = session()
    expected = provider.propose(request(rows | {"b2": rows["b1"]}, constraints=owner))
    assert partition(expected) == {("b1", "b2"), ("q",)}
    for order in permutations(rows.items()):
        sample = request(dict(order), constraints=owner)
        assert provider.propose(sample) == expected
        assert sample.rows["b2"].burst is None


@pytest.mark.parametrize("labels", ["", "S", "T", "ST"])
def test_missing_local_label_cannot_turn_disagreement_into_an_independent_event(labels):
    rows = {k: replace(face(k), burst=event) for k, event in zip("abcd", "STST")}
    rows["x"] = replace(face("B"), burst=None)
    rows.update({k: replace(face("B", tier="unusable"), burst=k) for k in labels})
    owner = gallery.Constraints(links=(owner_pair("a", "b"), owner_pair("a", "x"), owner_pair("c", "d")))
    provider = session()
    result = provider.propose(request(rows, constraints=owner))
    # Only a wholly unknown original may add a tentative independent event.
    expected = {("a", "b", "x"), ("c", "d")} if labels else {tuple("abcdx")}
    assert partition(result) == expected | {(k,) for k in labels}
    if labels == "ST":
        assert all(result.review[k] == ("unconfirmed-event",) for k in "abx")
        # A local label still controls this component despite the bystanders.
        local = rows | {"x": replace(rows["x"], burst="U")}
        resolved = provider.propose(request(local, constraints=owner))
        assert partition(resolved) == {tuple("abcdx"), ("S",), ("T",)}
        assert resolved.review == {"S": ("unusable",), "T": ("unusable",)}
    assert provider.propose(request(dict(reversed(rows.items())), constraints=owner)) == result


@pytest.mark.parametrize("burst", ["S", None])
def test_one_original_contributes_one_pair_mean_even_without_a_burst(burst):
    rows = {"b1": replace(face("B"), burst=burst), "b2": replace(face("B", .3), burst=None),
            "c": face("C"), "q": face("Q")}
    owner = gallery.Constraints(links=(owner_pair("b1", "b2"), owner_pair("b2", "c")))
    provider = session()
    for order in permutations(rows.items()):
        result = provider.propose(request(dict(order), constraints=owner))
        assert partition(result) == {("b1", "b2", "c", "q")}
        group, = result.groups
        assert group.exemplars == ("b1", "c", "q")
        evidence, = group.scores
        assert evidence.score == pytest.approx(.825)
        assert set(result.review) == ({"b1", "b2"} if burst is None else set())


def test_photo_label_informs_only_supplied_prototypes_without_linking_people():
    rows = {"b": replace(face("B"), burst=None), "other": replace(face("B", -1), burst="S"),
            "c": face("C"), "q": face("Q")}
    prototypes = {"P": ("b", "c")}
    sample = request(rows, prototypes=prototypes, constraints=known(prototypes))
    result = session().propose(sample)
    assert membership(result) == {"P": ("b", "c", "q")}
    assert result.groups[0].exemplars == ("b", "c")
    assert result.unassigned == ("other",)
    assert rows["b"].burst is None


@pytest.mark.parametrize("mode", ["incremental", "reconcile"])
def test_disputed_photo_holds_anonymous_component_and_cannot_supply_support(mode):
    rows = {"a": face("B"), "b": replace(face("B"), burst="S"), "c": face("C"), "q": face("Q")}
    provider = session()
    owner = gallery.Constraints(links=(owner_pair("a", "b"), owner_pair("b", "c")))
    held = provider.propose(request(rows, constraints=owner, mode=mode))
    assert partition(held) == {("a", "b", "c"), ("q",)}
    for key in "abc":
        assert "unconfirmed-event" in held.review[key]
    prototypes = {"P": ("a", "b", "c")}
    known_result = provider.propose(request(rows, prototypes=prototypes, constraints=known(prototypes), mode=mode))
    assert known_result.unassigned == ("q",)
    assert known_result.review == {"a": ("unconfirmed-event",), "b": ("unconfirmed-event",),
                                   "q": ("support",)}


@pytest.mark.parametrize("mode", ["incremental", "reconcile"])
@pytest.mark.parametrize("labels, query_label, held", [
    ((None, None), None, True), (("S", "T"), "S", True), ((None, "S"), None, False),
])
def test_repeat_margin_uses_every_unresolved_prototype(mode, labels, query_label, held):
    prototypes = {"P": ("b", "a"), "Q": ("c", "d")}
    rows = {"a": replace(face("B", .1), burst=labels[0]),
            "b": replace(face("B", .95), burst=labels[1]),
            "c": face("C", .97), "d": face("D", .96), "q": replace(face("B"), burst=query_label)}
    hints = tuple(Pair(first="q", second=k, kind="possible-repeat") for k in "ab")
    sample = request(rows, prototypes=prototypes, constraints=known(prototypes), pairs=hints, mode=mode)
    provider = session()
    result = provider.propose(sample)
    assert membership(result)["P"] == ("a", "b")
    if held:
        assert result.unassigned == ("q",)
        assert result.review["q"] == ("margin", "possible-repeat")
        assert result.groups[0].exemplars == ("a", "b")
    else:
        # A single agreed label resolves both prototypes to one reliable event.
        assert membership(result)["Q"] == ("c", "d", "q")
        assert result.groups[0].exemplars == ("a",)
    assert provider.propose(replace(sample, rows=dict(reversed(rows.items())))) == result


@pytest.mark.parametrize("mode", ["incremental", "reconcile"])
def test_confirmed_dispute_flags_only_affected_rows_and_keeps_best_score(mode):
    rows = {"a": replace(face("B", .1), burst="S"), "b": replace(face("B", .99), burst="T"),
            "c": face("C", .92), "d": face("D", .91), "q": face("Q"),
            "x": replace(face("B", tier="unusable"), burst=None), "y": face("B", .8)}
    prototypes = {"P": ("a", "b", "c", "d"), "R": ("y",)}
    owner = known(prototypes, links=(owner_pair("x", "a"),))
    sample = request(rows, prototypes=prototypes, constraints=owner, mode=mode)
    provider = session()
    result = provider.propose(sample)
    assert membership(result) == {"P": tuple("abcdqx"), "R": ("y",)}
    evidence, = result.groups[0].scores
    assert (evidence.first, evidence.second, evidence.score) == ("q", "b", pytest.approx(.99))
    assert result.review == {"a": ("unconfirmed-event",), "b": ("unconfirmed-event",),
                             "x": ("unconfirmed-event", "unusable")}
    assert provider.propose(replace(sample, rows=dict(reversed(rows.items())))) == result


def test_disputed_prototype_still_competes_without_erasing_another_person():
    rows = {"a": face("B", .1), "b": replace(face("B", .95), burst="S"),
            "d": replace(face("B", .97), burst="D"), "e": face("E", .96), "q": face("Q")}
    prototypes = {"P": ("a", "b"), "Q": ("d", "e")}
    provider = session()
    for order in (rows, dict(reversed(rows.items()))):
        sample = request(order, prototypes=prototypes, constraints=known(prototypes))
        held = provider.propose(sample)
        assert held.unassigned == ("q",) and held.review["q"] == ("margin",)
        corrected = provider.propose(replace(sample, constraints=known(
            prototypes, rejections=(PersonConstraint(observation="q", person="P"),),
        )))
        assert membership(corrected)["Q"] == ("d", "e", "q")


def test_c3_replay_and_correct_without_stale_or_weak_bridge():
    rows = {f"b{i}": replace(row, photo="B", burst="B")
            for i, row in enumerate(angles(0, 2, 4).values(), 1)}
    rows["w"] = face("w", tier="weak")
    hints = tuple(Pair(first=a, second=b, kind=kind) for a, b, kind in (
        ("b1", "b2", "possible-repeat"), ("b1", "b3", "distinct"), ("b2", "b3", "distinct"),
    ))
    sample = request(rows, pairs=hints)
    late = session().propose(sample)
    assert late.unassigned == ("b1", "b2", "b3", "w")
    assert all("possible-repeat" in late.review[k] for k in ("b1", "b2"))
    corrected = replace(sample, revision="r2", constraints=gallery.Constraints(
        links=(owner_pair("b1", "b2"),), separations=(owner_pair("b1", "b3"),),
    ))
    provider = session()
    for order in permutations(rows.items()):
        result = provider.propose(replace(corrected, rows=dict(order)))
        assert result.revision == "r2" and late.revision != result.revision
        assert partition(result) == {("b1", "b2"), ("b3",), ("w",)}
        assert result.groups[0].exemplars == ("b1",)
        assert "possible-repeat" not in result.review.get("b1", ())
    assert provider.propose(sample) == late
    linked = replace(corrected, constraints=gallery.Constraints(links=(owner_pair("b1", "b3"),)))
    assert ("b1", "b3") in partition(provider.propose(linked))


@pytest.mark.parametrize("degrees, joins", [
    ((0, 7, 18), ("ab", "ac")),
    ((0, 5, 25, 26), ("cd", "ab", "ac")),
    ((0, 1, 21, 26), ("ab", "cd", "ac")),
    ((0, 0, 0, 0), ("ab", "ac", "ad")),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_unconstrained_linkage_distances_against_scipy(degrees, joins, reverse):
    from scipy.cluster.hierarchy import linkage

    rows = angles(*degrees)
    if reverse:
        rows = dict(reversed(rows.items()))
    distances = [1 - math.cos(math.radians(x - y)) for x, y in combinations(degrees, 2)]
    expected = linkage(distances, method="average")[:, 2]
    result = session().propose(request(rows))
    group, = result.groups
    assert [1 - s.score for s in group.scores] == pytest.approx(expected, abs=1e-7)
    # SciPy supplies distances. The proposal contract determines tied representatives.
    assert tuple(s.first + s.second for s in group.scores) == joins


def test_missing_branches_and_inspection_tiers_survive_even_inside_owner_links():
    rows = angles(0, 5, 6, 8)
    rows["b"] = replace(rows["b"], vectors={})
    rows["c"] = replace(rows["c"], tier="uncertain")
    rows["d"] = replace(rows["d"], tier="unusable")
    result = session().propose(request(rows, constraints=gallery.Constraints(links=(owner_pair("a", "b"),))))
    assert partition(result) == {("a", "b"), ("c",), ("d",)}
    assert result.groups[0].exemplars == ("a",)
    assert result.review == {"b": ("missing-branch",), "c": ("uncertain",), "d": ("unusable",)}
    assert (result.coverage.total, result.coverage.ineligible) == (4, 3)


def test_all_separation_graphs_on_three_vertices():
    # Independently enumerate feasible partitions, richest first, strongest
    # pair first among ties. For these angles every pair and mean clears .8.
    partitions = [
        {("a", "b", "c")}, {("a", "b"), ("c",)}, {("b", "c"), ("a",)},
        {("a", "c"), ("b",)}, {("a",), ("b",), ("c",)},
    ]
    edges = (("a", "b"), ("b", "c"), ("a", "c"))
    for mask in range(8):
        forbidden = tuple(edge for i, edge in enumerate(edges) if mask & 1 << i)
        expected = next(p for p in partitions if not any(
            x in group and y in group for x, y in forbidden for group in p
        ))
        constraints = gallery.Constraints(separations=tuple(owner_pair(a, b) for a, b in forbidden))
        sample = request(angles(0, 5, 14), constraints=constraints)
        assert partition(session().propose(sample)) == expected


def test_unknown_burst_is_tentative_and_single_event_cannot_seed():
    rows = {k: replace(face(k), burst="event") for k in "ab"}
    assert partition(session().propose(request(rows))) == {("a",), ("b",)}
    unknown = {k: replace(row, burst=None) for k, row in rows.items()}
    result = session().propose(request(unknown))
    assert partition(result) == {("a", "b")}
    assert all("unconfirmed-event" in result.review[k] for k in rows)
    # Two people in one event can each find their own other event.
    shared = rows | {"c": face("c"), "d": face("d", -1), "b": replace(face("b", -1), burst="event")}
    assert partition(session().propose(request(shared))) == {("a", "c"), ("b", "d")}


def test_near_boundary_all_pair_mean_includes_non_neighbors():
    rows = angles(0, 3, 10, 25, 30, 55)
    owner = gallery.Constraints(links=(
        owner_pair("a", "b"), owner_pair("a", "c"), owner_pair("d", "e"), owner_pair("e", "f"),
    ))
    sample = request(rows, constraints=owner)
    vectors = {k: struct.unpack("<ff", row.vectors["x"]) for k, row in rows.items()}
    expected = math.fsum(math.sumprod(vectors[a], vectors[b]) for a in "abc" for b in "def") / 9
    for delta in (-1e-13, 1e-13):
        provider = session((("linkage", expected + delta),) + THRESHOLDS[1:])
        result = provider.propose(sample)
        if delta < 0:
            assert partition(result) == {tuple("abcdef")}
            assert result.groups[0].scores[0].score == pytest.approx(expected, abs=1e-15)
        else:
            assert partition(result) == {tuple("abc"), tuple("def")}


def test_no_provisional_teaching_or_cross_component_exclusion_bypass():
    prototypes = {"P": ("u", "v")}
    rows = {"u": face("u"), "v": face("v"), "z": face("z", .84),
            "a": face("a", .99, "weak"), "b": face("b", .99, "weak"),
            "c": face("c", .73, "weak")}
    # z and c are closer to each other than c to either confirmed example.
    sample = request(rows, prototypes=prototypes, constraints=known(
        prototypes, separations=(owner_pair("a", "z"), owner_pair("b", "a")),
    ))
    result = session().propose(sample)
    assert membership(result) == {"P": ("b", "u", "v", "z")}
    assert result.unassigned == ("a", "c") and result.groups[0].exemplars == ("u", "v")
    assert result.review["a"] == ("excluded",)
    # A previous guess cannot be declared a prototype without owner confirmation.
    assert session().propose(replace(sample, prototypes={"P": ("z",)})).status == "invalid-input"
    weak_only = request({key: rows[key] for key in "abc"})
    assert session().propose(weak_only).unassigned == ("a", "b", "c")


@pytest.mark.parametrize("tier", ["clear", "weak"])
@pytest.mark.parametrize("mode", ["incremental", "reconcile"])
@pytest.mark.parametrize("angle, reason", [(50, "support"), (60, "below-threshold"), (40, "margin")])
def test_partial_linked_agreement_is_held_with_actual_reason(tier, mode, angle, reason):
    rows = angles(0, 20, 0, angle, angle / 2)
    prototypes = {"P": ("a", "b")}
    if reason == "margin":
        rows["f"] = face("f", .5)  # 60 degrees, tied with b for d.
        prototypes["Q"] = ("f",)
    for key in "cd":
        rows[key] = replace(rows[key], tier=tier)
    # e would link to c and d if partial agreement allowed discovery.
    owner = known(prototypes, links=(owner_pair("c", "d"),),
                  rejections=tuple(PersonConstraint(observation="e", person=person) for person in prototypes))
    sample = request(rows, prototypes=prototypes, constraints=owner, mode=mode)
    provider = session()
    result = provider.propose(sample)
    assert membership(result) == prototypes | {None: ("c", "d")}
    assert result.unassigned == ("e",)
    assert result.review["c"] == result.review["d"] == (reason,)
    assert provider.propose(replace(sample, rows=dict(reversed(rows.items())), constraints=replace(
        owner, memberships=owner.memberships[::-1], links=(owner_pair("d", "c"),),
    ))) == result


def test_ambiguous_clear_and_disputed_linked_queries_stay_out_of_discovery():
    prototypes = {"P": ("a", "b"), "Q": ("c", "d")}
    rows = angles(0, 1, 60, 61)
    rows.update(q=face("q", math.cos(math.radians(30))), r=face("r", math.cos(math.radians(30))),
                s=face("s"), t=face("t", .5))
    sample = request(rows, prototypes=prototypes, constraints=known(prototypes, links=(owner_pair("s", "t"),)))
    result = session().propose(sample)
    assert result.unassigned == ("q", "r")
    assert partition(result) == {("a", "b"), ("c", "d"), ("s", "t"), ("q",), ("r",)}
    assert result.review["s"] == result.review["t"] == ("competing-people",)
    assert result.review["q"] == result.review["r"] == ("margin",)


def test_threshold_and_next_float_compare_against_direct_pair_mean():
    from random import Random

    generator = Random(4373)
    owner = gallery.Constraints(links=(owner_pair("a", "b"), owner_pair("b", "c"), owner_pair("d", "e")))
    for _ in range(12):
        rows = {}
        for key in "abcde":
            angle = math.radians(generator.uniform(-18., 18.))
            vector = struct.pack("<ff", math.cos(angle), math.sin(angle))
            rows[key] = replace(face(key), vectors={"x": vector})
        vectors = {k: struct.unpack("<ff", row.vectors["x"]) for k, row in rows.items()}
        expected = math.fsum(math.sumprod(vectors[a], vectors[b]) for a in "abc" for b in "de") / 6
        sample = request(rows, constraints=owner)
        accepted = session((("linkage", expected),) + THRESHOLDS[1:]).propose(sample)
        assert partition(accepted) == {tuple("abcde")}
        assert accepted.groups[0].scores[0].score == expected
        higher = math.nextafter(expected, math.inf)
        refused = session((("linkage", higher),) + THRESHOLDS[1:]).propose(sample)
        assert partition(refused) == {tuple("abc"), tuple("de")}


def test_close_linkage_competitors_use_direct_scores_then_id():
    from random import Random

    generator = Random(4373)
    owner = gallery.Constraints(
        links=(owner_pair("a", "b"), owner_pair("b", "c")),
        separations=(owner_pair("d", "e"),),
    )
    for _ in range(5):
        rows = {}
        for key in "abc":
            angle = math.radians(generator.uniform(-18., 18.))
            vector = struct.pack("<ff", math.cos(angle), math.sin(angle))
            rows[key] = replace(face(key), vectors={"x": vector})
    rows.update(d=face("d"), e=replace(face("e"), vectors={"x": struct.pack("<ff", 1., 2**-50)}))
    for order in (rows, dict(reversed(rows.items()))):
        result = session().propose(request(order, constraints=owner))
        assert partition(result) == {tuple("abcd"), ("e",)}
        assert result.groups[0].scores[0].score == .9938273429870605


def test_invalid_prototypes_hints_policy_bindings_and_vectors_fail_atomically():
    rows = angles(0, 5)
    owner = gallery.Constraints(memberships=(PersonConstraint(observation="a", person="P"),))
    sample = request(rows, constraints=owner)
    for changes in (
        dict(mode="automatic"), dict(profile="stale"), dict(revision=""),
        dict(pairs=(Pair(first="a", second="b", kind="distinct"),)),
        dict(rows={"missing": replace(face("b"), vectors={"x": b"private"})}),
        dict(rows={"bad": replace(face("a"), vectors={"x": struct.pack("<ff", math.nan, 0.)})}),
        dict(prototypes={"P": ("b",)}), dict(prototypes={"P": ("a", "a")}),
        dict(prototypes={"P": ("a",)}, rows={"a": face("a", tier="weak")}),
        dict(prototypes={"P": ("a",)}, rows={"a": replace(face("a"), vectors={})}),
        dict(prototypes={"other": ("a",)}), dict(prototypes={"P": []}),
    ):
        result = session().propose(replace(sample, **changes))
        assert result.status == "invalid-input"
        assert not hasattr(result, "groups") and "private" not in repr(result)


@pytest.mark.parametrize("target", ["rows", "prototypes"])
def test_proposal_reader_failure(target):
    class Broken(dict):
        def __getitem__(self, key):
            raise OSError(0, "private", None, 1157)

    active = session()
    prototypes = {"P": ("a",)}
    sample = request({"a": face("a")}, prototypes=prototypes, constraints=known(prototypes))
    result = active.propose(replace(sample, **{target: Broken(getattr(sample, target))}))
    assert (result.status, result.reason) == ("failed", "propose-failed")
    assert "private" not in repr(result)
    assert active.propose(sample).status == "ok"


@pytest.mark.parametrize("failure", [
    "iteration", "context", "lookup", "coroutine", "proxy", "worker", "async-generator", "vectors",
])
@pytest.mark.parametrize("history", ["generator", "coroutine"])
@pytest.mark.parametrize("use_session", [False, True])
def test_reused_mapping_error_releases_only_package_borrows(failure, history, use_session):
    import asyncio
    import gc
    import weakref
    from concurrent.futures import ThreadPoolExecutor
    from types import MappingProxyType

    error = KeyError()

    def previous():
        try:
            raise error
        except KeyError:
            yield error.__traceback__

    async def prior_read():
        try:
            raise error
        except KeyError:
            return error.__traceback__

    if history == "generator":
        prior, = previous()
    else:
        prior = asyncio.run(prior_read())

    class Rows(dict):
        def __iter__(self):
            if failure in ("iteration", "context"):
                try:
                    raise error
                except KeyError:
                    if failure == "context":
                        raise ValueError from None
                    raise
            yield from super().__iter__()

        def __getitem__(self, key):
            async def route(task):
                return await task

            if failure in ("coroutine", "vectors", "proxy"):
                return asyncio.run(route(self.read(key)))
            if failure == "worker":
                with ThreadPoolExecutor(max_workers=1) as pool:
                    return pool.submit(self.lookup, key).result()
            if failure == "async-generator":
                return asyncio.run(anext(self.stream(key)))
            return self.lookup(key)

        def lookup(self, key):
            raise error

        async def read(self, key):
            raise error

        async def stream(self, key):
            raise error
            yield

    if failure == "vectors":
        rows = {"a": replace(face("A"), vectors=Rows(face("A").vectors))}
        borrowed = weakref.ref(rows["a"].vectors)
    else:
        rows = Rows(a=face("A"))
        borrowed = weakref.ref(rows)
    if failure == "proxy":
        rows = MappingProxyType(rows)
    if use_session:
        active = session()
        prototypes = Rows(P=("a",))
        sibling = weakref.ref(prototypes)
        result = active.propose(request(rows, prototypes=prototypes))
        assert (result.status, result.reason) == ("invalid-input", "invalid-gallery")
        del prototypes
        assert active.propose(request({})).status == "ok"
    else:
        # A completed caller task can independently keep its own reader
        # through a stored error. Exercise the same reader without a session.
        try:
            if failure == "vectors":
                rows["a"].vectors["x"]
            else:
                rows[next(iter(rows))]
        except (ValueError, KeyError):
            pass
        else:
            pytest.fail("reader did not fail")
    del rows
    gc.collect()
    if use_session:
        assert sibling() is None
    node = error.__traceback__
    while node is not prior:
        assert node is not None
        node = node.tb_next
    if use_session and failure == "lookup":
        assert borrowed() is None
        assert error.__traceback__ is prior
    else:
        if not use_session:
            assert borrowed() is not None
        error.__traceback__ = prior
        gc.collect()
        assert borrowed() is None


def test_late_cancellation_resource_and_probe_failures_are_bounded_and_retryable(monkeypatch):
    import weakref
    import gc

    from gpu_accelerated_face_detection import _proposals

    class Rows(dict):
        pass

    rows = Rows({"private" + str(i): face(str(i)) for i in range(10)})
    borrowed = weakref.ref(rows)
    sample = request(rows)
    calls = []

    def probe():
        calls.append(True)
        if len(calls) == when:
            if error:
                raise error("private")
            return True
        return False

    when = None
    provider = session(cancelled=probe)
    control = provider.propose(sample)
    assert len(control.groups[0].members) == len(rows)
    assert "private" not in repr(control) + repr(control.groups[0]) + repr(control.groups[0].scores)
    for when in (1, len(calls) // 2):
        for error, status in (
            (None, "cancelled"), (MemoryError, "resource-limit"), (ValueError, "failed"),
            (FileNotFoundError, "failed"), (ImportError, "failed"),
        ):
            calls.clear()
            result = provider.propose(sample)
            assert result.status == status and not hasattr(result, "groups")
            assert "private" not in repr(result)
    when = None
    assert provider.propose(sample) == control
    ready = []
    publish = _proposals._result

    def observe(*args):
        complete = publish(*args)
        ready.append(True)
        return complete

    monkeypatch.setattr(_proposals, "_result", observe)
    cancelled = session(cancelled=lambda: bool(ready)).propose(sample)
    assert ready and cancelled.status == "cancelled" and not hasattr(cancelled, "groups")
    del sample, rows
    gc.collect()
    assert borrowed() is None


def test_repeated_burst_does_not_displace_two_supporting_events_or_teach_future_calls():
    provider = session()
    for count in (1, 20):
        keys = tuple(f"a{i}" for i in range(count))
        prototypes = {"P": keys + ("x", "y"), "Q": ("b", "c")}
        rows = {k: replace(face(k, .72), burst="burst") for k in keys}
        rows.update(x=face("x", .94), y=face("y", .95), b=face("b", .88), c=face("c", .86),
                    q=face("q", tier="weak"))
        sample = request(rows, prototypes=prototypes, constraints=known(prototypes), mode="incremental")
        result = provider.propose(sample)
        assert membership(result)["P"] == tuple(sorted((*keys, "q", "x", "y")))
        assert result.groups[0].exemplars == ("a0", "x", "y")
        assert provider.propose(request({"q": rows["q"]})).unassigned == ("q",)


def test_policy_fusion_is_shared_with_ranking_and_never_renormalizes():
    provider = package.open_gallery_reference(
        profile="f", spaces=(Space(id="x", dimension=2), Space(id="y", dimension=2)),
        policy=Policy(id="p", weights=(("x", .75), ("y", .25)), thresholds=THRESHOLDS),
    )
    rows = {k: replace(face(k), vectors={"x": face(k, .95).vectors["x"],
                                       "y": face(k, .55).vectors["x"]}) for k in "ab"}
    rows.update(q=replace(face("q"), vectors={"x": face("q").vectors["x"], "y": face("q").vectors["x"]}),
                missing=face("missing"))
    prototypes = {"P": ("a", "b")}
    result = provider.propose(request(rows, prototypes=prototypes, constraints=known(prototypes)))
    assert membership(result) == {"P": ("a", "b", "q")}
    assert result.groups[0].scores[0].score == pytest.approx(.85)
    assert result.unassigned == ("missing",) and result.review["missing"] == ("missing-branch",)


@pytest.mark.parametrize("runner", [2**-54, 2**-149, 0., -(2**-54), -(2**-149)])
def test_positive_runner_below_cutoff_can_defeat_a_unit_margin(runner):
    # The exact gap from 1 is below one iff the stored runner is positive.
    provider = session(THRESHOLDS[:2] + (("margin", 1.), ("support", 2)))
    prototypes = {"P": ("a", "b"), "Q": ("c", "d")}
    rows = {k: face(k) for k in "abq"}
    rows.update(c=face("c", runner), d=face("d", runner))
    result = provider.propose(request(rows, prototypes=prototypes, constraints=known(prototypes)))
    if runner > 0:
        assert result.unassigned == ("q",) and result.review["q"] == ("margin",)
    else:
        assert membership(result)["P"] == ("a", "b", "q")
