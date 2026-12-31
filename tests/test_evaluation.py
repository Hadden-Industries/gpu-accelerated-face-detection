"""Synthetic DEC-009 arithmetic checks, never evidence of model accuracy."""

from dataclasses import replace
from fractions import Fraction

import pytest

from gpu_accelerated_face_detection import evaluation as ev


def box(x):
    return (x, 0, x + 21, 10)


def test_evaluation_public_api():
    expected = {
        "Box", "Face", "Photo", "Detection", "ImageResult", "Recall", "Counts", "DetectionReport",
        "Probe", "Scope", "Extra", "Hit", "Query", "Link", "Run", "Point", "Coverage", "Page",
        "Search", "Report", "Support", "Actions", "Groups", "Comparison", "Frozen",
        "detect", "score", "freeze",
    }
    assert set(ev.__all__) == expected
    assert all(hasattr(ev, name) for name in expected)


def test_matching_is_maximum_at_each_inclusive_iou_and_keeps_negatives():
    a = ev.Face("A", box(10), "a", "small")
    b = ev.Face("B", box(17), None)
    photos = (
        ev.Photo("group", "e", "f", (a, b)),
        ev.Photo("portrait", "e", "g", (ev.Face("C", box(10), "c", "portrait"),)),
        ev.Photo("negative", "n", "h", ()),
    )
    images = (
        ev.ImageResult("group", (ev.Detection(box(11), .8), ev.Detection(box(7), .9))),
        ev.ImageResult("portrait", (ev.Detection(box(17), .8),) * 2),
        ev.ImageResult("negative", (ev.Detection(box(1), .8), ev.Detection(box(3), .79))),
    )
    result = ev.detect(photos, images, .8)
    p, s = result.primary, result.strict
    assert (p.tp, p.fp, p.misses, p.recall, p.fp_per_photo) == (3, 2, 0, 1, Fraction(2, 3))
    assert (s.tp, s.fp, s.misses, s.recall, s.fp_per_photo) == (1, 4, 2, Fraction(1, 3), Fraction(4, 3))
    assert (p.small.recall, p.portrait.recall, s.portrait.recall, result.disputed) == (1, 1, 0, 1)
    # P overlaps both truths, Q only A, even under the stricter criterion.
    crowded = replace(photos[0], faces=(a, replace(b, box=box(14))))
    assert ev.detect((crowded,), images[:1], .8).strict.tp == 2
    failed = ev.detect(photos, (ev.ImageResult("group", None), *images[1:]), .8)
    assert (failed.failed, failed.primary.misses, failed.primary.fp_per_photo) == (1, 2, Fraction(2, 3))
    for bad in (images[1:], images + images[:1]):
        with pytest.raises(ValueError):
            ev.detect(photos, bad, .8)
POINT = ev.Point(.5, .8)


def pilot():
    # Canonical photo IDs also serve as face IDs here, except the reflection.
    photos = []
    for person, names in (
        ("a", ("EA", "A1", "A2", "R1", "R2", "R3", "burst")),
        ("b", ("EB", "B", *(f"G{i}" for i in range(11)))),
        ("c", ("EC", "C")), ("u", ("U",)), ("v", ("V",)), ("w", ("W1", "W2")),
    ):
        for name in names:
            faces = (ev.Face(name, box(10), person),)
            if name == "R1":
                faces += (ev.Face("reflection", box(50), "a"),)
            photos.append(ev.Photo(name, "A1" if name == "burst" else name, name, faces))
    gallery = ("A1", "burst", "R1", "R2", "R3", "W1", "W2", *(f"G{i}" for i in range(11)))
    probes = (ev.Probe("A1", "known"), ev.Probe("A2", "known"), ev.Probe("B", "known"),
              ev.Probe("C", "unscorable"), ev.Probe("U", "unknown"), ev.Probe("V", "unknown"))
    scope = ev.Scope(tuple(photos), ("EA", "EB", "EC"), gallery, probes)

    def ranked(*hits):
        return hits + tuple(ev.Hit(key, .79) for key in gallery if key not in {h.photo for h in hits})

    queries = (
        ev.Query("A1", ranked(ev.Hit("A1", 1), ev.Hit("burst", .99), ev.Hit("R1", .95, "R1"),
                              ev.Hit("R1", .93, "reflection"), ev.Hit("W1", .9), ev.Hit("R2", .8))),
        ev.Query("A2", None),
        ev.Query("B", ranked(ev.Hit("W2", .99), *(ev.Hit(f"G{i}", .95) for i in range(11)))),
        ev.Query("C", None), ev.Query("U", ranked(ev.Hit("W1", .9), ev.Hit("R1", .8))),
        ev.Query("V", ranked()),
    )
    images = tuple(ev.ImageResult(p.id, tuple(ev.Detection(f.box, .9) for f in p.faces)
                                  if p.id != "A2" else ()) for p in photos)
    return scope, ev.Run("single", images, scope.enrollment, (*gallery, "reflection"), queries, (), 13, 4096)


def test_event_false_positives_distinguish_clustered_duplicates_at_both_ious():
    scope, run = pilot()
    negative = ev.Photo("private-negative", "N", "N", ())
    scope = replace(scope, photos=(*scope.photos, negative))

    def report(duplicate):
        images = [ev.ImageResult(negative.id, (ev.Detection(box(0), .9),))]
        for image in run.images:
            if image.photo in duplicate:
                image = replace(image, detections=image.detections * 2)
            elif image.photo == "U":
                # Exactly .50 overlap with the unknown guest, a strict miss only.
                image = replace(image, detections=(ev.Detection(box(17), .9),))
            images.append(image)
        return ev.score(scope, replace(run, images=tuple(images)), POINT)

    clustered = report({"A1", "burst"})
    separate = report({"A1", "EA"})
    for result in (clustered, separate):
        assert (result.detection.primary.fp, result.detection.strict.fp) == (3, 4)
    assert clustered.by_event != separate.by_event
    for result, expected in ((clustered, (2, 0)), (separate, (1, 1))):
        events = {row.key: row for row in result.by_event}
        assert (events["A1"].primary_fp, events["EA"].primary_fp) == expected
        assert (events["A1"].strict_fp, events["EA"].strict_fp) == expected
        assert (events["N"].primary_fp, events["N"].strict_fp) == (1, 1)
        assert (events["U"].primary_fp, events["U"].strict_fp) == (0, 1)
        assert all(row.primary_fp is row.strict_fp is None for row in result.by_person)
        assert negative.id not in repr(result)


def test_reflection_under_changed_light_rare_guest_miss_and_unknown():
    scope, run = pilot()
    result = ev.score(scope, run, POINT)
    search = result.search
    a, missed, b, u, v = search.pages
    assert (a.suggestions, a.score, a.first_correct, a.wrong) == (("R1", "W1", "R2"), Fraction(2, 3), 1, 1)
    assert (missed.score, missed.available, missed.first_correct) == (0, False, None)
    assert (b.score, b.first_correct, b.wrong) == (Fraction(9, 10), 2, 1)
    assert (search.macro, search.unknown_rate, u.wrong, v.wrong) == (Fraction(37, 60), Fraction(1, 2), 2, 0)
    assert (search.known.rate, search.overall.rate, search.unscorable) == (Fraction(2, 3), Fraction(4, 5), 1)
    assert (search.suggestions, search.wrong, search.empty_known, search.empty_unknown) == (15, 4, 1, 1)
    assert (result.reviews_per_100, result.peak_bytes) == (50, 4096)
def test_weak_stranger_contaminates_a_group_without_a_merge():
    scope, run = pilot()
    scope = replace(scope, eligible=("A1", "R1", "A2", "W1", "W2"), separations=(("A1", "W1"),))
    clean = replace(run, links=(ev.Link("assignment", "A1", "R1"),))
    good = ev.score(scope, clean, POINT).groups
    assert (good.eligible, good.correct, good.abstentions, good.coverage) == (5, 2, 3, Fraction(2, 5))
    assert (good.mixed, good.splits, good.precision, good.recall) == (0, 2, 1, Fraction(8, 15))
    for kind in ("weak", "assignment", "union", "merge"):
        dirty = replace(run, links=clean.links + (ev.Link(kind, "R1", "W1"),))
        bad = ev.score(scope, dirty, POINT).groups
        assert (bad.mixed, bad.correct, bad.wrong, bad.violations, bad.abstentions) == (1, 0, 1, 1, 2)
        assert {a.kind for a in bad.actions if a.wrong} == {kind}
        assert sum(a.total for a in bad.actions if a.kind == "merge") == int(kind == "merge")
        assert bad.precision == Fraction(11, 15)
def test_exclude_observations_before_photo_reduction_and_report_failed_unknowns():
    scope, run = pilot()
    a, *rest = scope.probes
    limited = replace(scope, probes=(replace(a, excluded=("R1",)), *rest))
    query = run.queries[0]
    hits = tuple(replace(h, score=.81) if h.face == "reflection" else h for h in query.hits)
    run = replace(run, queries=(replace(query, hits=hits), *run.queries[1:-1], ev.Query("V", None)))
    report = ev.score(limited, run, POINT).search
    assert report.pages[0].suggestions == ("W1", "R1", "R2")
    for maximum in (.81, .95):
        combined = (*hits, ev.Hit("R1", maximum))
        for order in (combined, combined[::-1]):
            trial = replace(run, queries=(replace(query, hits=order), *run.queries[1:]))
            if maximum == .81:
                assert ev.score(limited, trial, POINT).search == report
            else:
                with pytest.raises(ValueError):
                    ev.score(limited, trial, POINT)
    assert (report.unknown_rate, report.unknown.completed, report.empty_unknown) == (Fraction(1, 2), 1, 0)
    limited = replace(scope, probes=(replace(a, excluded=("R1", "reflection")), *rest))
    page = ev.score(limited, run, POINT).search.pages[0]
    assert (page.suggestions, page.relevant, page.score) == (("W1", "R2"), 2, Fraction(1, 2))
    failed = ev.score(scope, replace(run, enrolled=("EB", "EC")), POINT).search
    assert (failed.known.completed, failed.enrollment.completed, failed.pages[0].score) == (1, 2, 0)
@pytest.mark.parametrize("pair", [("A1", "W1"), ("W1", "A1")])
def test_direct_separations_apply_before_search_without_placement_eligibility(pair):
    scope, run = pilot()
    scope = replace(scope, separations=(pair, ("W1", "R2")))
    page = ev.score(scope, run, POINT).search.pages[0]
    assert (page.suggestions, page.score) == (("R1", "R2"), Fraction(2, 3))
    frozen_pilot(scope)
    for pairs in ((pair, pair[::-1]), (("A1", "R2"),), (("missing", "A1"),), (("W1", "W1"),)):
        with pytest.raises(ValueError):
            frozen_pilot(replace(scope, separations=pairs))


@pytest.mark.parametrize("reason", ["event", "family", "self", "fully_excluded"])
def test_optional_photo_maximum_respects_observation_exclusions(reason):
    scope, run = pilot()
    probe = "R1" if reason == "self" else "A1"
    excluded = ("R1", "reflection") if reason == "fully_excluded" else ("R1",)
    if reason in ("event", "family"):
        photos = tuple(replace(p, **{reason: probe}) if p.id == "R1" else p for p in scope.photos)
        scope = replace(scope, photos=photos)
    scope = replace(scope, probes=(ev.Probe(probe, "known", excluded),))
    rest = tuple(h for h in run.queries[0].hits if h.photo != "R1")

    def search(*hits):
        trial = replace(run, queries=(ev.Query(probe, rest + hits),))
        return ev.score(scope, trial, POINT).search

    omitted = search()
    assert "R1" not in omitted.pages[0].suggestions
    named = (ev.Hit("R1", .95, "R1"), ev.Hit("R1", .81, "reflection"))
    valid, invalid = (.95, .81) if reason == "fully_excluded" else (.81, .95)
    assert search(*named, ev.Hit("R1", valid)) == omitted
    with pytest.raises(ValueError):
        search(ev.Hit("R1", invalid), *named)


@pytest.mark.parametrize("excluded", [(), ("reflection",), ("guest",)])
def test_ignored_ambiguous_maximum_still_needs_a_named_winner(excluded):
    scope, run = pilot()
    photo = next(p for p in scope.photos if p.id == "R1")
    faces = (*photo.faces, ev.Face("guest", box(90), "b"))
    photos = tuple(replace(p, faces=faces, event="U") if p == photo else p for p in scope.photos)
    scope = replace(scope, photos=photos, gallery=("R1",), probes=(ev.Probe("U", "unknown", excluded),))

    def search(*hits):
        trial = replace(run, indexed_faces=("R1", "reflection", "guest"), queries=(ev.Query("U", hits),))
        return ev.score(scope, trial, POINT).search

    omitted = search()
    compact = ev.Hit("R1", .9)
    winner = replace(compact, face="reflection" if excluded == ("guest",) else "guest")
    lower = ev.Hit("R1", .8, "R1")
    assert search(winner, compact, lower) == omitted
    for hits in ((compact,), (lower, compact)):
        with pytest.raises(ValueError):
            search(*hits)


@pytest.mark.parametrize("confirmed", [False, True])
def test_restriction_requires_named_winner_only_when_indexed_evidence_removed(confirmed):
    scope, run = pilot()
    probe = ev.Probe("U", "unknown", () if confirmed else ("reflection",))
    scope = replace(scope, probes=(probe,), gallery=("R1",))
    if confirmed:
        scope = replace(scope, enrollment=("EA", "reflection"), separations=(("U", "EA"),))
    compact = ev.Hit("R1", .8)
    base = replace(run, enrolled=("EA",), indexed_faces=("R1",), queries=(ev.Query("U", (compact,)),))
    search = ev.score(scope, base, POINT).search
    assert search.gallery_faces == ev.Coverage(1, 2)
    assert search.pages[0].suggestions == ("R1",)
    frozen = frozen_pilot(scope)
    dual = replace(base, profile="dual", indexed_faces=("R1", "reflection"))
    winner = replace(compact, face="R1")
    blocked = replace(compact, face="reflection")
    for hits in ((compact,), (blocked, compact), (winner, replace(compact, score=.9), blocked)):
        with pytest.raises(ValueError):
            frozen.compare(base, replace(dual, queries=(ev.Query("U", hits),)))
    for hits in ((winner,), (blocked, compact, winner), (winner, replace(blocked, score=.99), compact)):
        result = frozen.compare(base, replace(dual, queries=(ev.Query("U", hits),)))
        assert result.reference.search == search
        assert result.candidate.search.pages == search.pages
        assert result.candidate.search.gallery_faces == ev.Coverage(2, 2)


def test_partial_separation_requires_identified_survivor():
    scope, run = pilot()
    scope = replace(scope, separations=(("U", "reflection"),))
    query = run.queries[-2]
    for face in (None, "reflection", "R1"):
        hits = tuple(replace(h, face=face) if h.photo == "R1" else h for h in query.hits)
        candidate = replace(run, queries=(*run.queries[:-2], replace(query, hits=hits), run.queries[-1]))
        if face == "R1":
            assert ev.score(scope, candidate, POINT).search.pages[-2].wrong == 2
        else:
            with pytest.raises(ValueError):
                ev.score(scope, candidate, POINT)


def test_enrollment_anchors_affect_purity_but_never_count_as_placements():
    scope, run = pilot()
    scope = replace(scope, eligible=("A1", "R1"), separations=(("EB", "A1"),))
    frozen = frozen_pilot(scope)
    link = ev.Link("assignment", "A1", "EA")
    candidate = replace(run, profile="dual", links=(link,))
    result = frozen.compare(run, candidate)
    good = result.candidate.groups
    assert result.group_gain
    assert (good.eligible, good.correct, good.abstentions, good.coverage) == (2, 1, 1, Fraction(1, 2))
    assert (good.precision, good.recall, good.splits, good.mixed) == (1, Fraction(1, 2), 1, 0)
    weak = replace(candidate, links=(link, ev.Link("weak", "EA", "EB")))
    result = frozen.compare(run, weak)
    bad = result.candidate.groups
    assert not result.group_gain
    assert (bad.mixed, bad.wrong, bad.violations, bad.abstentions, bad.correct) == (1, 1, 1, 1, 0)
    assert {a.kind for a in bad.actions if a.wrong} == {"weak"}
    with pytest.raises(ValueError):
        frozen.compare(run, replace(candidate, enrolled=("EB", "EC")))
    with pytest.raises(ValueError):
        frozen_pilot(replace(scope, eligible=("A1", "EA")))


@pytest.mark.parametrize("reason", ["event", "family", "excluded", "self", "missing", "below"])
def test_unknown_rejection_needs_eligible_indexed_competition_on_both_sides(reason):
    scope, run = pilot()
    photos = tuple(replace(p, **{reason: "U"}) if p.id == "R2" and reason in ("event", "family")
                   else p for p in scope.photos)
    gallery = ("R2", "U") if reason == "self" else ("R2",)
    unknown = ev.Probe("U", "unknown", ("R2",) if reason in ("excluded", "self") else ())
    scope = replace(scope, photos=photos, gallery=gallery, probes=(scope.probes[0], unknown))
    frozen = frozen_pilot(scope)
    indexed = () if reason == "missing" else gallery
    base = replace(run, indexed_faces=indexed, queries=(
        ev.Query("A1", None), ev.Query("U", tuple(ev.Hit(key, .3) for key in indexed))))
    candidate = replace(run, profile="dual", indexed_faces=gallery, queries=(
        ev.Query("A1", tuple(ev.Hit(key, .9) for key in gallery)),
        ev.Query("U", tuple(ev.Hit(key, .3) for key in gallery))))
    result = frozen.compare(base, candidate)
    before, after = result.reference.search, result.candidate.search
    assert (before.macro, after.macro, before.unknown_rate, after.unknown_rate) == (0, 1, 0, 0)
    assert result.retrieval_gain == (reason == "below")
    assert before.unknown == after.unknown == ev.Coverage(1, 1)
    assert before.informative_unknown == ev.Coverage(int(reason == "below"), 1)
    assert after.pages[-1].informative == (reason in ("below", "missing"))


def calibration():
    photos = tuple(ev.Photo(f"c{i}", "cal", f"cal{i}",
                           (ev.Face("calface", box(1), "a"),) if not i else ()) for i in range(3))
    images = tuple(ev.ImageResult(p.id, (ev.Detection(box(1), .5),)) for p in photos)
    return ev.Scope(photos, (), (), ()), ev.Run("single", images, (), (), (), (), 0, 100)


def frozen_pilot(scope):
    c, single = calibration()
    return ev.freeze(c, scope, single, POINT, replace(single, profile="dual"), POINT)


@pytest.mark.parametrize("target", [None, .85, .9, .95])
def test_relevant_original_needs_the_winning_depiction_for_identity_gain(target):
    scope, run = pilot()
    photo = replace(scope.photos[4], faces=(ev.Face("R2", box(10), "w"), ev.Face("target", box(50), "a")))
    scope = replace(scope, photos=(*scope.photos[:4], photo, *scope.photos[5:]),
                    gallery=("R2",), probes=(scope.probes[0], scope.probes[-2]))
    frozen = frozen_pilot(scope)
    images = run.images
    hits = (ev.Hit("R2", .9, "R2"),)
    if target is not None:
        images = (*images[:4], ev.ImageResult("R2", (ev.Detection(box(10), .9), ev.Detection(box(50), .9))),
                  *images[5:])
        hits += (ev.Hit("R2", target, "target"),)
    unknown = ev.Query("U", (ev.Hit("R2", .3, "R2"),))
    base = replace(run, images=images, indexed_faces=tuple(h.face for h in hits),
                   queries=(ev.Query("A1", None), unknown))
    dual = replace(base, profile="dual", queries=(ev.Query("A1", hits), unknown))
    result = frozen.compare(base, dual)
    search = result.candidate.search
    page = search.pages[0]
    assert (page.suggestions, page.correct, page.wrong, page.first_correct, search.macro) == (("R2",), 1, 0, 1, 1)
    assert result.retrieval_gain == (target == .95)
    assert page.supported == search.supported_macro == int(target == .95)
    if target is not None:
        reversed_hits = replace(dual, queries=(ev.Query("A1", hits[::-1]), unknown))
        assert frozen.compare(base, reversed_hits) == result
        maximum = ev.Hit("R2", max(.9, target))
        for order in ((*hits, maximum), (maximum, *hits[::-1])):
            assert frozen.compare(base, replace(dual, queries=(ev.Query("A1", order), unknown))) == result
        with pytest.raises(ValueError):
            frozen.compare(base, replace(dual, queries=(ev.Query("A1", (ev.Hit("R2", .9),)), unknown)))
        unchanged = replace(base, queries=(ev.Query("A1", hits[:1]), unknown))
        assert not frozen.compare(unchanged, dual).retrieval_gain


@pytest.mark.parametrize("key", ["R3", "A1", "burst"])
@pytest.mark.parametrize("compact", [False, True])
def test_contradictory_observation_scores_even_on_ignored_rows(key, compact):
    scope, run = pilot()
    frozen = frozen_pilot(scope)
    query, *rest = run.queries
    first = next(h for h in query.hits if h.photo == key)
    named = replace(first, face=key)
    hits = tuple(h if h.photo != key or compact else named for h in query.hits)
    dual = replace(run, profile="dual", queries=(ev.Query("A1", hits + (named,)), *rest))
    comparison = frozen.compare(run, dual)
    assert comparison.reference == comparison.candidate
    for conflicting in (hits + (replace(named, score=.9),), (replace(named, score=.9), *hits)):
        with pytest.raises(ValueError):
            frozen.compare(run, replace(dual, queries=(ev.Query("A1", conflicting), *rest)))


def test_exhaustive_search_can_omit_self_same_event_family_and_blocked_originals():
    scope, run = pilot()
    photos = tuple(replace(p, family="A1") if p.id == "G0" else p for p in scope.photos)
    scope = replace(scope, photos=photos, separations=(("W1", "A1"),))
    frozen = frozen_pilot(scope)
    query, *rest = run.queries
    hits = tuple(h for h in query.hits if h.photo not in {"A1", "burst", "G0", "W1"})
    dual = replace(run, profile="dual", queries=(ev.Query("A1", hits), *rest))
    comparison = frozen.compare(run, dual)
    assert comparison.reference == comparison.candidate
    assert comparison.candidate.search.pages[0].suggestions == ("R1", "R2")


@pytest.mark.parametrize("pair", [("U", "R2"), ("R2", "U")])
def test_confirmed_examples_share_search_separations_even_after_enrollment_failure(pair):
    scope, run = pilot()
    gallery = ("R2", "R3")
    scope = replace(scope, enrollment=gallery, gallery=gallery, probes=(scope.probes[0], scope.probes[-2]),
                    separations=(pair,))
    queries = (ev.Query("A1", None), ev.Query("U", (ev.Hit("R2", .3), ev.Hit("R3", .3))))
    for anchors in (gallery, ("R3",)):
        base = replace(run, enrolled=anchors, indexed_faces=gallery, queries=queries)
        dual = replace(base, profile="dual", queries=(ev.Query("A1", (ev.Hit("R2", .9), ev.Hit("R3", .9))),
                                                      queries[-1]))
        result = frozen_pilot(scope).compare(base, dual)
        assert result.candidate.search.macro == 1
        assert not result.retrieval_gain
        assert result.candidate.search.informative_unknown == ev.Coverage(0, 1)
    # R3 has the same truth label, but is no longer a confirmed enrollment example.
    control = replace(scope, enrollment=("R2",))
    result = frozen_pilot(control).compare(replace(base, enrolled=("R2",)), replace(dual, enrolled=("R2",)))
    assert result.retrieval_gain


def test_group_support_distinguishes_targets_of_equally_wrong_actions():
    scope, run = pilot()
    scope = replace(scope, eligible=("A1", "W1"))

    def report(target, anchor):
        return ev.score(scope, replace(run, links=(ev.Link("assignment", target, anchor),)), POINT)

    first, second = report("A1", "EB"), report("W1", "EC")
    assert first.groups == second.groups and first.groups.wrong == 1
    assert first.search == second.search
    for by, a, w in (("by_event", "A1", "W1"), ("by_person", "a", "w")):
        left, right = getattr(first, by), getattr(second, by)
        assert left != right
        assert [row.key for row in left if row.placement_contaminated] == [a]
        assert [row.key for row in right if row.placement_contaminated] == [w]
        assert [row.key for row in left if row.placement_abstentions] == [w]
        assert [row.key for row in right if row.placement_abstentions] == [a]
        assert [row.wrong for row in left] == [row.wrong for row in right]


@pytest.mark.parametrize("kind", ["assignment", "weak", "union", "merge"])
def test_anchor_only_join_identifies_affected_events_and_people(kind):
    scope, run = pilot()
    scope = replace(scope, separations=(("EA", "EB"), ("EA", "EC")))

    def joined(key):
        return ev.score(scope, replace(run, links=(ev.Link(kind, "EA", key),)), POINT)

    first, second = joined("EB"), joined("EC")
    assert first.groups == second.groups
    assert first.search == second.search
    assert first != second
    for rows, affected in ((first.by_event, {"EA", "EB"}), (first.by_person, {"a", "b"}),
                           (second.by_event, {"EA", "EC"}), (second.by_person, {"a", "c"})):
        assert {r.key for r in rows if r.violations == 1} == affected
        assert {r.key: a for r in rows for a in r.actions if a.total} == {
            key: ev.Actions(kind, 1, 1) for key in affected
        }
        assert all(r.placement_eligible == 0 for r in rows)


def test_join_support_distinguishes_link_endpoints_from_violated_pairs():
    scope, run = pilot()
    photos = tuple(replace(p, event="EA") if p.id == "EB" else p for p in scope.photos)
    scope = replace(scope, photos=photos, eligible=("A1", "R2"),
                    separations=(("EA", "EB"), ("A1", "EB")))
    links = (ev.Link("assignment", "A1", "EA"), ev.Link("merge", "EA", "EB"),
             ev.Link("union", "R2", "A1"))
    report = frozen_pilot(scope).compare(run, replace(run, profile="dual", links=links)).candidate
    events = {r.key: r for r in report.by_event}
    people = {r.key: r for r in report.by_person}
    assert (events["EA"].violations, events["A1"].violations, events["R2"].violations) == (2, 1, 0)
    assert (people["a"].violations, people["b"].violations) == (2, 2)
    # The first placement was pure at the time. The later same-person union
    # joins a contaminated group and counts once for that person.
    assignment = ev.Actions("assignment", 1, 0)
    merge = ev.Actions("merge", 1, 1)
    union = ev.Actions("union", 1, 1)

    def active(row):
        return {a for a in row.actions if a.total}

    assert active(events["EA"]) == {assignment, merge}
    assert active(events["A1"]) == {assignment, union}
    assert active(events["R2"]) == {union}
    assert active(people["a"]) == {assignment, merge, union}
    assert active(people["b"]) == {merge}
    assert people["a"].placement_contaminated == 2
    assert people["a"].wrong == sum(p.wrong for p in report.search.pages if p.person == "a")


def test_final_group_purity_reaches_all_placed_targets_but_never_anchors():
    scope, run = pilot()
    scope = replace(scope, eligible=("A1", "R1", "W1", "W2", "B"))
    links = (ev.Link("assignment", "A1", "EA"), ev.Link("weak", "R1", "EA"),
             ev.Link("assignment", "B", "EB"))
    base = replace(run, links=links)
    dual = replace(run, profile="dual", links=(*links, ev.Link("weak", "W1", "EA")))
    result = frozen_pilot(scope).compare(base, dual)

    def counts(rows):
        return {r.key: (r.placement_eligible, r.placement_correct, r.placement_abstentions,
                        r.placement_contaminated) for r in rows if r.placement_eligible}

    clean, dirty = result.reference, result.candidate
    assert counts(clean.by_person) == {"a": (2, 2, 0, 0), "b": (1, 1, 0, 0), "w": (2, 0, 2, 0)}
    assert counts(dirty.by_person) == {"a": (2, 0, 0, 2), "b": (1, 1, 0, 0), "w": (2, 0, 1, 1)}
    assert counts(dirty.by_event) == {
        "A1": (1, 0, 0, 1), "R1": (1, 0, 0, 1), "W1": (1, 0, 0, 1),
        "B": (1, 1, 0, 0), "W2": (1, 0, 1, 0),
    }
    assert (dirty.groups.wrong, dirty.groups.correct, dirty.groups.abstentions) == (1, 1, 1)


def test_contamination_across_confirmed_anchors_counts_only_original_decisions_and_actions():
    scope, run = pilot()
    scope = replace(scope, enrollment=(*scope.enrollment, "R2"), eligible=("A1", "W1"),
                    separations=(("A1", "W1"), ("EA", "W1")))
    frozen = frozen_pilot(scope)
    base = replace(run, enrolled=scope.enrollment)
    links = (ev.Link("assignment", "A1", "EA"), ev.Link("weak", "W1", "R2"))
    dual = replace(base, profile="dual", links=links)
    direct = frozen_pilot(replace(scope, separations=scope.separations[:1]))
    assert direct.compare(base, dual).candidate.groups.violations == 1
    for sequence in (links, links[::-1]):
        groups = frozen.compare(base, replace(dual, links=sequence)).candidate.groups
        assert (groups.eligible, groups.correct, groups.mixed, groups.violations) == (2, 0, 1, 2)
        assert sum(a.total for a in groups.actions) == 2
        assert groups.wrong == (1 if sequence == links else 2)
    failed = replace(dual, enrolled=("EB", "EC", "R2"))
    with pytest.raises(ValueError):
        frozen.compare(base, failed)
    groups = frozen.compare(base, replace(failed, links=links[1:])).candidate.groups
    assert (groups.violations, groups.wrong, groups.abstentions) == (1, 1, 1)
    with pytest.raises(ValueError):
        frozen.compare(base, replace(dual, links=(ev.Link("union", "EA", "R2"),)))


@pytest.mark.parametrize(("stage", "left", "right", "a", "b"), [
    ("decode", "U", "V", "u", "v"),
    ("enrollment", "EA", "EB", "a", "b"),
    ("gallery", "R2", "W1", "a", "w"),
])
def test_processing_swaps_keep_global_totals_but_move_cluster_losses(stage, left, right, a, b):
    scope, run = pilot()
    scope = replace(scope, probes=(), gallery=("R2", "W1"))
    frozen = frozen_pilot(scope)

    def outcome(success):
        images = tuple(replace(i, detections=() if i.photo == success else None)
                       if stage == "decode" and i.photo in (left, right) else i for i in run.images)
        return replace(run, queries=(), images=images,
                       enrolled=(success,) if stage == "enrollment" else (),
                       indexed_faces=(success,) if stage == "gallery" else ())

    for first, second in ((left, right), (right, left)):
        base = outcome(first)
        trial = replace(outcome(second), profile="dual")
        result = frozen.compare(base, trial)
        assert result.reference.detection == result.candidate.detection
        assert result.reference.search == result.candidate.search
        assert result.reference.by_event != result.candidate.by_event
        assert result.reference.by_person != result.candidate.by_person
        for report, success in ((result.reference, first), (result.candidate, second)):
            for event, person in ((left, a), (right, b)):
                for rows, key in ((report.by_event, event), (report.by_person, person)):
                    row = next(r for r in rows if r.key == key)
                    assert getattr(row, stage) == ev.Coverage(int(event == success), 1)
                    if stage == "gallery":
                        assert row.gallery_faces == row.gallery
        recovered = tuple(replace(i, detections=(ev.Detection(box(10), .9),))
                          if i.photo == "A2" else i for i in trial.images)
        better = frozen.compare(base, replace(trial, images=recovered))
        assert better.candidate.detection.primary.tp > better.reference.detection.primary.tp
        assert not better.detection_gain


def test_gallery_support_counts_only_each_persons_labelled_depictions():
    faces = (ev.Face("one", box(10), "a"), ev.Face("two", box(50), "a"),
             ev.Face("guest", box(90), "b"), ev.Face("disputed", box(130), None))
    scope = ev.Scope((ev.Photo("p", "e", "p", faces), ev.Photo("n", "e", "n", ())),
                     (), ("p", "n"), ())
    images = (ev.ImageResult("p", ()), ev.ImageResult("n", None))
    report = ev.score(scope, ev.Run("single", images, (), ("two",), (), (), 0, 1), POINT)
    event, = report.by_event
    people = {row.key: row for row in report.by_person}
    assert set(people) == {"a", "b"}
    assert event.decode == ev.Coverage(1, 2)
    assert people["a"].decode == people["b"].decode == ev.Coverage(1, 1)
    assert event.gallery == report.search.gallery == people["a"].gallery == ev.Coverage(1, 1)
    assert event.gallery_faces == report.search.gallery_faces == ev.Coverage(1, 3)
    assert people["a"].gallery_faces == ev.Coverage(1, 2)
    assert people["b"].gallery == people["b"].gallery_faces == ev.Coverage(0, 1)


def test_support_separates_query_failures_from_enrollment_blocked_attempts():
    scope, run = pilot()
    queries = (*run.queries[:3], ev.Query("C", run.queries[-2].hits), *run.queries[4:])
    result = ev.score(scope, replace(run, enrolled=("EB",), queries=queries), POINT)
    assert result.search.all_attempts == ev.Coverage(5, 6)
    events = {row.key: row for row in result.by_event}
    people = {row.key: row for row in result.by_person}
    for row in (events["A1"], events["C"], people["c"]):
        assert row.all_attempts == ev.Coverage(1, 1)
        assert row.failed_queries == 0
        assert row.enrollment_blocked == 1
    assert (events["A2"].failed_queries, events["A2"].enrollment_blocked) == (1, 0)
    assert (people["a"].failed_queries, people["a"].enrollment_blocked) == (1, 1)
    for rows in (result.by_event, result.by_person):
        assert sum(row.failed_queries for row in rows) == 1
        assert sum(row.enrollment_blocked for row in rows) == 2


def test_unscorable_attempts_retain_coverage_but_never_contribute_to_retrieval():
    scope, run = pilot()
    frozen = frozen_pilot(scope)
    queries = (*run.queries[:3], ev.Query("C", run.queries[-2].hits), *run.queries[4:])
    successful = replace(run, queries=queries)
    changes = frozen.compare(successful, replace(run, profile="dual"))
    assert changes.reference != changes.candidate
    before, after = changes.reference.search, changes.candidate.search
    assert before.pages == after.pages and before.macro == after.macro == Fraction(37, 60)
    assert before.supported_macro == after.supported_macro == Fraction(37, 60)
    assert before.all_attempts == ev.Coverage(5, 6) and after.all_attempts == ev.Coverage(4, 6)
    for report, failures in ((changes.reference, 0), (changes.candidate, 1)):
        for rows, key in ((report.by_event, "C"), (report.by_person, "c")):
            row = next(r for r in rows if r.key == key)
            assert row.unscorable == 1
            assert row.all_attempts == ev.Coverage(1 - failures, 1)
            assert (row.known, row.unknown, row.failed_queries, row.wrong, row.score) == (0, 0, failures, 0, None)
    hits = tuple(replace(h, score=.9) if h.photo == "R3" else h for h in run.queries[0].hits)
    dual = replace(run, profile="dual", queries=(ev.Query("A1", hits), *run.queries[1:]))
    assert frozen.compare(run, dual).retrieval_gain
    assert not frozen.compare(successful, dual).retrieval_gain
    # Enrollment failed on both sides. The completed probe itself is still lost.
    assert not frozen.compare(replace(successful, enrolled=("EA", "EB")),
                              replace(dual, enrolled=("EA", "EB"))).retrieval_gain


def test_representative_calibration_can_label_disjoint_challenge_results_without_retuning():
    scope, run = pilot()
    representative = frozen_pilot(scope)
    challenge = frozen_pilot(replace(scope, cohort="challenge"))
    assert challenge.budget == representative.budget == Fraction(2, 3)
    assert challenge.reference_point == challenge.candidate_point == POINT
    for frozen, label in ((representative, "representative"), (challenge, "challenge")):
        result = frozen.compare(run, replace(run, profile="dual"))
        assert result.reference.cohort == result.candidate.cohort == label
    with pytest.raises(ValueError):
        frozen_pilot(replace(scope, cohort="pooled"))
    with pytest.raises(ValueError):
        frozen_pilot(replace(scope, cohort="challenge", photos=(replace(scope.photos[0], event="cal"),
                                                                 *scope.photos[1:])))


def test_frozen_identity_success_requires_primary_match_even_in_calibration():
    scope, run = pilot()
    scope = replace(scope, eligible=("A1", "A2"))
    frozen = frozen_pilot(scope)
    queries = (run.queries[0], ev.Query("A2", run.queries[0].hits), *run.queries[2:])
    copied = replace(run, queries=queries)
    assert ev.score(scope, copied, POINT).search.pages[1].score == Fraction(4, 5)
    assert frozen.compare(run, replace(run, profile="dual")).reference.search.pages[1].score == 0
    c, single = calibration()
    for bad in (copied, replace(run, links=(ev.Link("assignment", "A1", "A2"),)),
                *(replace(run, images=tuple(
                    ev.ImageResult(i.photo, (ev.Detection(box(10), .49),)) if i.photo == key else i
                    for i in run.images)) for key in ("EA", "W2", "V"))):
        dual = replace(bad, profile="dual")
        with pytest.raises(ValueError, match="Invalid or incomplete evaluation evidence"):
            frozen.compare(run, dual)
        with pytest.raises(ValueError):
            frozen.compare(bad, replace(run, profile="dual"))
        with pytest.raises(ValueError):
            ev.freeze(scope, c, run, POINT, dual, POINT)


def test_indexed_faces_preserve_support_even_when_original_stays_searchable():
    scope, run = pilot()
    frozen = frozen_pilot(scope)
    a, missed, b, *rest = run.queries
    # B's highest-scoring distractor occupies the tenth positive's slot.
    scores = tuple(replace(h, score=.7) if h.photo == "W2" else h for h in b.hits)
    named = tuple(replace(h, face="R1") if h.photo == "R1" else h for h in scores)
    distractor = replace(b, hits=(*named, ev.Hit("R1", .99, "reflection")))
    weaker = replace(run, queries=(a, missed, distractor, *rest))
    hits = tuple(h for h in a.hits if h.face != "reflection")
    candidate = replace(run, profile="dual", indexed_faces=run.indexed_faces[:-1],
                        queries=(replace(a, hits=hits), missed, replace(b, hits=scores), *rest))
    comparison = frozen.compare(weaker, candidate)
    before, after = comparison.reference.search, comparison.candidate.search
    assert before.gallery == after.gallery == ev.Coverage(18, 18)
    assert (before.gallery_faces, after.gallery_faces) == (ev.Coverage(19, 19), ev.Coverage(18, 19))
    assert (before.pages[2].score, after.pages[2].score) == (Fraction(9, 10), 1)
    assert before.macro < after.macro and not comparison.retrieval_gain
    assert frozen.compare(weaker, replace(candidate, indexed_faces=run.indexed_faces)).retrieval_gain
    partial = tuple(replace(i, detections=i.detections[:1]) if i.photo == "R1" else i for i in run.images)
    assert not frozen.compare(weaker, replace(candidate, images=partial)).retrieval_gain
    for bad in (replace(candidate, queries=run.queries),
                replace(candidate, images=partial, indexed_faces=run.indexed_faces),
                replace(candidate, indexed_faces=(*candidate.indexed_faces, "EA")),
                replace(candidate, queries=(ev.Query("A1", (*hits, ev.Hit("W1", .9, "R1"))),
                                            *candidate.queries[1:]))):
        with pytest.raises(ValueError):
            frozen.compare(run, bad)


@pytest.mark.parametrize(("left", "right"), [("A", "B"), ("B", "A")])
@pytest.mark.parametrize("x", [11, 14])
def test_duplicate_geometry_cannot_recover_an_adjacent_face_or_earn_detection_gain(left, right, x):
    faces = (ev.Face(left, box(10), "a", "small"), ev.Face(right, box(14), "b", "portrait"))
    group = ev.Photo("group", "e", "f", faces)
    photos = (group, ev.Photo("negative", "n", "g", ()))
    # At 11 both pass strict. At 14 the left still passes primary at IoU 17/25.
    expected = left if x == 11 else right
    first = ev.Detection(box(x), .5)
    duplicate = replace(first, score=.9)
    below = replace(first, score=.49)
    negative = ev.ImageResult("negative", ())
    images = (ev.ImageResult("group", (below, first, duplicate)), negative)
    report = ev.detect(photos, images, .5)
    reversed_group = replace(group, faces=faces[::-1])
    reversed_images = (replace(images[0], detections=images[0].detections[::-1]), negative)
    assert ev.detect((reversed_group, photos[1]), reversed_images, .5) == report
    for counts in (report.primary, report.strict):
        assert (counts.tp, counts.fp, counts.misses, counts.matched) == (1, 1, 1, {expected})
        assert (counts.small.recall, counts.portrait.recall) == ((1, 0) if x == 11 else (0, 1))

    calibration_scope, single = calibration()
    scope = ev.Scope(photos, (), (), ())
    frozen = ev.freeze(calibration_scope, scope, single, POINT, replace(single, profile="dual"), POINT)
    base = replace(single, images=(ev.ImageResult("group", (first,)), negative))
    candidate = replace(base, profile="dual", images=images)
    assert report.primary.fp_per_photo <= frozen.budget
    assert not frozen.compare(base, candidate).detection_gain
    adjacent = ev.ImageResult("group", (first, ev.Detection(box(12), .9)))
    improved = frozen.compare(base, replace(candidate, images=(adjacent, negative)))
    assert improved.detection_gain and improved.candidate.detection.strict.tp == 2


@pytest.mark.parametrize(("positions", "expected"), [
    # Taking B for the first prediction loses its exact match on the second.
    ((16, 13, 10, 12, 13), {"B", "C"}),
    # Both predictions tie between their neighbours. Prefer A, then B.
    ((10, 14, 18, 12, 16), {"A", "B"}),
])
def test_matching_optimizes_total_iou_then_stable_ids_under_permutation(positions, expected):
    a, b, c, x, y = positions
    faces = (ev.Face("A", box(a), "a"), ev.Face("B", box(b), "b"), ev.Face("C", box(c), "c"))
    predictions = (ev.Detection(box(x), .9), ev.Detection(box(y), .7))
    for labels in (faces, faces[::-1]):
        for boxes in (predictions, predictions[::-1]):
            report = ev.detect((ev.Photo("group", "e", "f", labels),), (ev.ImageResult("group", boxes),), .5)
            for counts in (report.primary, report.strict):
                assert counts.matched == expected


def test_nested_geometry_keeps_an_iou_advantage_smaller_than_float_precision():
    # Both IoUs round to 1.0, but only B covers the full predicted rectangle.
    inner = (2 ** -55, 0, 21, 10)
    faces = (ev.Face("A", inner, "a"), ev.Face("B", box(0), "b"))
    image = ev.ImageResult("group", (ev.Detection(box(0), .9),))
    report = ev.detect((ev.Photo("group", "e", "f", faces),), (image,), .5)
    assert report.primary.matched == report.strict.matched == {"B"}


@pytest.mark.parametrize(("labels", "boxes"), [(1, 128), (128, 1), (2, 128), (128, 2)])
def test_unbalanced_matching_bounds_scaled_edges(monkeypatch, labels, boxes):
    from gpu_accelerated_face_detection import _evaluation_detection as detection

    sizes = []
    original = detection.lcm

    def observe(*denominators):
        sizes.append(len(denominators))
        return original(*denominators)

    monkeypatch.setattr(detection, "lcm", observe)
    faces = tuple(ev.Face(str(i), (0, 0, 1024 + i / 8192, 1024), "a") for i in range(labels))
    proposals = tuple(ev.Detection((0, 0, 1024 + i / 8192, 1024), 1) for i in range(boxes))
    photo = ev.Photo("p", "e", "f", faces[::-1])
    report = ev.detect((photo,), (ev.ImageResult("p", proposals[::-1]),), .5)
    for counts in (report.primary, report.strict):
        assert counts.matched == {str(i) for i in range(min(labels, boxes))}
        assert counts.fp == boxes - min(labels, boxes)
    smaller = min(labels, boxes)
    assert sum(sizes) <= (0 if smaller == 1 else 2 * smaller ** 2)


def test_frozen_budget_and_combined_gains_never_credit_ties_regressions_or_swapped_failures():
    calibration_scope, single = calibration()
    scope, run = pilot()
    scope = replace(scope, eligible=("A1", "R1", "W1"))
    frozen = ev.freeze(calibration_scope, scope, single, POINT, replace(single, profile="dual"), POINT)
    assert frozen.budget == Fraction(2, 3)
    dual = replace(run, profile="dual")
    tie = frozen.compare(run, dual)
    assert not (tie.retrieval_gain or tie.detection_gain or tie.group_gain)
    # An additional pass recovers a known probe. Higher observed peak, fewer reviews.
    images = tuple(ev.ImageResult(i.photo, (ev.Detection(box(10), .5),))
                   if i.photo == "A2" else i for i in run.images)
    queries = (run.queries[0], ev.Query("A2", run.queries[0].hits), *run.queries[2:])
    better = replace(dual, queries=queries, images=images, reviews=10, peak_bytes=8192,
                     links=(ev.Link("assignment", "A1", "R1"),))
    gain = frozen.compare(run, better)
    assert gain.retrieval_gain and gain.detection_gain and gain.group_gain
    assert gain.candidate.reviews_per_100 < gain.reference.reviews_per_100
    assert gain.candidate.peak_bytes > gain.reference.peak_bytes
    for v in (ev.Query("V", queries[-2].hits), ev.Query("V", None)):
        assert not frozen.compare(run, replace(better, queries=(*queries[:-1], v))).retrieval_gain
    swapped = (ev.Query("A1", None), *queries[1:])
    assert not frozen.compare(run, replace(better, queries=swapped)).retrieval_gain
    noisy = replace(images[0], detections=images[0].detections * 19)
    worse = frozen.compare(run, replace(better, images=(noisy, *images[1:])))
    assert not (worse.detection_gain or worse.retrieval_gain or worse.group_gain)
    with pytest.raises(ValueError):
        frozen.compare(dual, run)
    for name in ("event", "family", "id"):
        leaked = replace(scope.photos[0], **{name: getattr(calibration_scope.photos[0], name)})
        with pytest.raises(ValueError):
            ev.freeze(calibration_scope, replace(scope, photos=(leaked, *scope.photos[1:])),
                      single, POINT, replace(single, profile="dual"), POINT)
def test_sparse_support_and_breakdowns_never_imply_a_winner():
    scope, run = pilot()
    result = ev.score(scope, run, POINT)
    people = {row.key: row for row in result.by_person}
    events = {row.key: row for row in result.by_event}
    assert (people["a"].known, people["a"].score, people["a"].wrong) == (2, Fraction(1, 3), 1)
    assert (events["A1"].photos, events["A1"].known, events["U"].unknown) == (2, 1, 1)
    assert (people["a"].labels, people["a"].misses, events["A2"].misses) == (8, 1, 1)
    c, single = calibration()
    for probes, queries in ((scope.probes[:3], run.queries[:3]), (scope.probes[-2:], run.queries[-2:])):
        subset = replace(scope, probes=probes)
        frozen = ev.freeze(c, subset, single, POINT, replace(single, profile="dual"), POINT)
        with pytest.raises(TypeError, match="field budget"):
            replace(frozen, calibration=c, reference_run=single, candidate_run=single, budget=Fraction(100))
        base = replace(run, queries=tuple(ev.Query(q.face, None) for q in queries))
        assert not frozen.compare(base, replace(run, profile="dual", queries=queries)).retrieval_gain
def test_invalid_or_incomplete_arrays_fail_closed_without_private_diagnostics():
    scope, run = pilot()
    a, *queries = run.queries
    private = "secret-opaque-id"
    assert private not in repr(replace(run, profile=private))
    for bad in (
        replace(run, queries=tuple(queries)),
        replace(run, queries=(*run.queries, a)),
        replace(run, queries=(replace(a, hits=tuple(h for h in a.hits if h.photo != "R3")), *queries)),
        replace(run, queries=(replace(a, hits=a.hits + (ev.Hit(private, .95),)), *queries)),
        replace(run, queries=(replace(a, hits=a.hits + (ev.Hit("A1", float("nan")),)), *queries)),
        replace(run, indexed_faces=run.indexed_faces + ("A1",)),
        replace(run, enrolled=(*run.enrolled, "U")),
        replace(run, peak_bytes=True),
        replace(run, reviews=-1),
        *(replace(run, images=tuple(ev.ImageResult(k, None) if i.photo == k else i for i in run.images))
          for k in ("EA", "R1", "U")),
    ):
        with pytest.raises(ValueError) as error:
            ev.score(scope, bad, POINT)
        assert private not in str(error.value)
    for bad in (
        replace(scope, photos=list(scope.photos)),
        replace(scope, probes=(ev.Probe("U", "known"), *scope.probes[:-1])),
        replace(scope, probes=tuple(ev.Probe("C", "known") if p.face == "C" else p for p in scope.probes)),
        replace(scope, eligible=("A1", "A1")),
        replace(scope, enrollment=(*scope.enrollment, "U")),
        replace(scope, photos=scope.photos + (ev.Photo(private, "e", "f", (ev.Face("A1", box(0), "x"),)),)),
    ):
        with pytest.raises(ValueError):
            ev.score(bad, run, POINT)
    for bad in (ev.Point(.5, float("inf")), ev.Point(True, .8)):
        with pytest.raises(ValueError):
            ev.score(scope, run, bad)
def test_excluded_hit_cannot_hide_a_remaining_unknown_suggestion():
    scope, run = pilot()
    u = replace(scope.probes[-2], excluded=("reflection",))
    scope = replace(scope, probes=(*scope.probes[:-2], u, scope.probes[-1]))
    query = run.queries[-2]
    masked = tuple(replace(h, face="reflection") if h.photo == "R1" else h for h in query.hits)
    for remaining in ((), (ev.Hit("R1", .9, "R1"),)):
        updated = (*run.queries[:-2], replace(query, hits=masked + remaining), run.queries[-1])
        if remaining:
            assert ev.score(scope, replace(run, queries=updated), POINT).search.pages[-2].wrong == 2
        else:
            with pytest.raises(ValueError):
                ev.score(scope, replace(run, queries=updated), POINT)


def test_combined_gallery_links_require_indexed_targets_but_abstentions_stay_eligible():
    scope, run = pilot()
    pair = ("R2", "R3")
    scope = replace(scope, gallery=pair, eligible=pair, probes=())
    frozen = frozen_pilot(scope)
    base = replace(run, indexed_faces=(), queries=())
    links = (ev.Link("union", *pair),)
    dual = replace(base, profile="dual", links=links)
    assert ev.score(scope, dual, POINT).groups.correct == 2
    result = frozen.compare(base, replace(dual, indexed_faces=pair))
    assert result.group_gain
    assert (result.reference.groups.eligible, result.reference.groups.abstentions) == (2, 2)
    calibration_scope, _ = calibration()
    for indexed in ((), ("R2",), ("R3",)):
        bad = replace(dual, indexed_faces=indexed)
        with pytest.raises(ValueError):
            frozen.compare(base, bad)
        with pytest.raises(ValueError):
            frozen.compare(replace(bad, profile="single"), replace(dual, indexed_faces=pair))
        with pytest.raises(ValueError):
            ev.freeze(scope, calibration_scope, base, POINT, bad, POINT)


def extra_pilot():
    scope, run = pilot()
    scope = replace(scope, gallery=("R3",), probes=(scope.probes[0], scope.probes[-2]))
    unknown = ev.Query("U", (ev.Hit("R3", .3),))
    base = replace(run, indexed_faces=("R3",), queries=(ev.Query("A1", (ev.Hit("R3", .79),)), unknown))
    images = tuple(replace(i, detections=(*i.detections, ev.Detection(box(60), .9)))
                   if i.photo == "R3" else i for i in run.images)
    dual = replace(base, profile="dual", images=images, queries=(ev.Query("A1", (ev.Hit("R3", .9),)), unknown))
    return scope, base, dual


def test_unattributed_gallery_detections_cannot_earn_combined_credit():
    scope, base, dual = extra_pilot()
    frozen = frozen_pilot(scope)
    assert frozen.compare(base, replace(dual, images=base.images)).retrieval_gain
    heldout, _ = calibration()
    swapped = (replace(base, images=dual.images), replace(dual, images=base.images))
    for single, candidate in ((base, dual), swapped):
        with pytest.raises(ValueError):
            frozen.compare(single, candidate)
        with pytest.raises(ValueError):
            ev.freeze(scope, heldout, single, POINT, candidate, POINT)
    # The detector's extra box produced no usable vector.
    assert frozen.compare(base, replace(dual, indexed_extras=())).retrieval_gain


def test_matched_copy_cannot_bypass_a_separation_or_require_inventory():
    scope, base, dual = extra_pilot()
    frozen = frozen_pilot(replace(scope, separations=(("U", "R3"),)))
    images = tuple(replace(i, detections=i.detections * 2) if i.photo == "R3" else i for i in base.images)
    known = ev.Query("A1", (ev.Hit("R3", .9, "R3"),))
    unknown = ev.Query("U", (ev.Hit("R3", .3, "extra"),))
    candidate = replace(dual, images=images, queries=(known, unknown), indexed_extras=(ev.Extra("R3", "extra"),))
    single = replace(candidate, profile="single", queries=(ev.Query("A1", None), unknown))
    with pytest.raises(ValueError):
        frozen.compare(single, candidate)
    clean = replace(candidate, queries=(known, ev.Query("U", ())), indexed_extras=None)
    result = frozen.compare(base, clean)
    assert result.candidate.detection.primary.fp == 1
    assert not result.candidate.search.pages[-1].informative
    assert not result.retrieval_gain


def test_mixed_copies_need_distinct_unmatched_sources():
    scope, base, dual = extra_pilot()
    frozen = frozen_pilot(replace(scope, separations=(("U", "R3"),)))
    images = tuple(replace(i, detections=(*i.detections, *i.detections, ev.Detection(box(80), .49)))
                   if i.photo == "R3" else i for i in dual.images)
    known = ev.Query("A1", (ev.Hit("R3", .9, "R3"),))
    unknown = ev.Query("U", (ev.Hit("R3", .3, "extra"),))
    extra = ev.Extra("R3", "extra")
    candidate = replace(dual, images=images, queries=(known, unknown), indexed_extras=(extra,))
    with pytest.raises(ValueError):
        frozen.compare(base, candidate)
    valid = replace(extra, box=box(60))
    for inventory in (None, (replace(extra, box=box(10)),), (replace(extra, box=box(80)),),
                      (valid, replace(valid, id="second"))):
        with pytest.raises(ValueError):
            frozen.compare(base, replace(candidate, indexed_extras=inventory))
    result = frozen.compare(base, replace(candidate, indexed_extras=(valid,)))
    assert result.candidate.detection.primary.fp == 3
    assert result.candidate.search.pages[-1].informative


def test_tied_boxes_reserve_the_first_geometry_and_each_other_source_only_once():
    scope, base, dual = extra_pilot()
    frozen = frozen_pilot(scope)
    # Equal IoUs at 9 and 11. Both input orders must reserve 9 for the label.
    proposals = tuple(ev.Detection(box(x), .9) for x in (11, 9, 60, 9))
    for order in (proposals, proposals[::-1]):
        images = tuple(replace(i, detections=order) if i.photo == "R3" else i for i in dual.images)
        first = ev.Extra("R3", "first", box(11))
        second = ev.Extra("R3", "second", box(60))
        candidate = replace(dual, images=images, indexed_extras=(first, second),
                            queries=(ev.Query("A1", None), ev.Query("U", None)))
        assert frozen.compare(base, candidate).candidate.detection.primary.fp == 3
        for invalid in (box(9), box(11)):
            with pytest.raises(ValueError):
                frozen.compare(base, replace(candidate, indexed_extras=(first, replace(second, box=invalid))))


def test_indexed_extra_can_win_an_original_without_supporting_identity():
    scope, base, dual = extra_pilot()
    frozen = frozen_pilot(scope)
    extra = ev.Extra("R3", "extra")
    dual = replace(dual, indexed_extras=(extra,))
    with pytest.raises(ValueError):
        frozen.compare(base, dual)
    unknown = ev.Query("U", (ev.Hit("R3", .3, "extra"),))
    for score in (.79, .95):
        known = ev.Query("A1", (ev.Hit("R3", .9, "extra"), ev.Hit("R3", score, "R3")))
        result = frozen.compare(base, replace(dual, queries=(known, unknown)))
        assert result.candidate.search.macro == 1
        assert result.candidate.search.supported_macro == int(score == .95)
        assert result.retrieval_gain == (score == .95)
        winner = known.hits[int(score == .95)]
        maximum = ev.Hit("R3", winner.score)
        for named in (known.hits, (winner,)):
            for order in ((*named, maximum), (maximum, *named[::-1])):
                assert frozen.compare(base, replace(dual, queries=(ev.Query("A1", order), unknown))) == result
            for bad in (.8, .99):
                with pytest.raises(ValueError):
                    query = ev.Query("A1", (*named, replace(maximum, score=bad)))
                    frozen.compare(base, replace(dual, queries=(query, unknown)))
    no_queries = frozen_pilot(replace(scope, probes=()))
    detector_only = no_queries.compare(replace(base, queries=()), replace(dual, queries=(), indexed_extras=None))
    assert detector_only.candidate.detection.primary.fp == 1
    for invalid in ([extra], (extra, extra), (extra, ev.Extra("R3", "second")),
                    (ev.Extra("R3", "EA"),), (ev.Extra("R3", " "),), (ev.Extra("R3", True),),
                    (ev.Extra("R2", "extra"),)):
        with pytest.raises(ValueError):
            no_queries.compare(replace(base, queries=()), replace(dual, indexed_extras=invalid, queries=()))


def test_extra_cannot_replace_a_missed_gallery_face_or_move_between_originals():
    scope, base, dual = extra_pilot()
    scope = replace(scope, gallery=("R2", "R3"))
    frozen = frozen_pilot(scope)
    images = tuple(replace(i, detections=i.detections[1:]) if i.photo == "R3" else i for i in dual.images)
    candidate = replace(dual, images=images, indexed_faces=(), indexed_extras=(ev.Extra("R3", "extra"),))
    result = frozen.compare(base, candidate)
    search = result.candidate.search
    assert search.gallery == search.gallery_faces == ev.Coverage(0, 2)
    assert search.macro == Fraction(1, 2) and search.supported_macro == 0
    assert not result.retrieval_gain
    with pytest.raises(ValueError):
        frozen.compare(base, replace(candidate, indexed_extras=(ev.Extra("R2", "extra"),),
                                     queries=(ev.Query("A1", None), ev.Query("U", None))))


def test_negative_gallery_original_can_supply_unknown_competition_without_label_coverage():
    scope, base, dual = extra_pilot()
    negative = ev.Photo("negative", "N", "N", ())
    scope = replace(scope, photos=(*scope.photos, negative), gallery=("R3", negative.id))
    frozen = frozen_pilot(scope)
    image = ev.ImageResult(negative.id, (ev.Detection(box(10), .9),))
    for score in (.3, .9):
        query = ev.Query("U", (ev.Hit(negative.id, score, "extra"),))
        single = replace(base, indexed_faces=(), indexed_extras=(ev.Extra(negative.id, "extra"),),
                         images=(*base.images, image), queries=(ev.Query("A1", None), query))
        candidate = replace(dual, images=(*base.images, replace(image, detections=())))
        result = frozen.compare(single, candidate)
        search = result.reference.search
        assert search.gallery == search.gallery_faces == ev.Coverage(0, 1)
        assert result.candidate.search.gallery == ev.Coverage(1, 1)
        assert search.informative_unknown == ev.Coverage(1, 1)
        assert search.unknown_rate == int(score == .9)
        assert result.retrieval_gain
        with pytest.raises(ValueError):
            frozen.compare(replace(single, queries=(single.queries[0], ev.Query("U", ()))), candidate)


def test_extra_survives_label_exclusion_but_not_event_or_family_exclusion():
    scope, base, dual = extra_pilot()
    scope = replace(scope, separations=(("U", "R3"),))
    known = ev.Query("A1", (ev.Hit("R3", .9, "R3"),))
    blocked = ev.Hit("R3", .99, "R3")
    dual = replace(dual, indexed_extras=(ev.Extra("R3", "extra"),),
                   queries=(known, ev.Query("U", (blocked,))))
    frozen = frozen_pilot(scope)
    with pytest.raises(ValueError):
        frozen.compare(base, dual)
    candidate = replace(dual, queries=(known, ev.Query("U", (blocked, ev.Hit("R3", .9, "extra")))))
    assert frozen.compare(base, candidate).candidate.search.unknown_rate == 1
    for attr in ("event", "family"):
        photos = tuple(replace(p, **{attr: "U"}) if p.id == "R3" else p for p in scope.photos)
        other = frozen_pilot(replace(scope, photos=photos))
        omitted = replace(dual, queries=(known, ev.Query("U", ())))
        assert not other.compare(base, omitted).candidate.search.pages[-1].informative
