"""Synthetic DEC-009 arithmetic checks, never evidence of model accuracy."""

from dataclasses import replace
from fractions import Fraction

import pytest

from gpu_accelerated_face_detection import evaluation as ev


def box(x):
    return (x, 0, x + 21, 10)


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
    return scope, ev.Run("single", images, scope.enrollment, gallery, queries, (), 13, 4096)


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
    assert (report.unknown_rate, report.unknown.completed, report.empty_unknown) == (Fraction(1, 2), 1, 0)
    limited = replace(scope, probes=(replace(a, excluded=("R1", "reflection")), *rest))
    page = ev.score(limited, run, POINT).search.pages[0]
    assert (page.suggestions, page.relevant, page.score) == (("W1", "R2"), 2, Fraction(1, 2))
    failed = ev.score(scope, replace(run, enrolled=("EB", "EC")), POINT).search
    assert (failed.known.completed, failed.enrollment.completed, failed.pages[0].score) == (1, 2, 0)
def calibration():
    photos = tuple(ev.Photo(f"c{i}", "cal", f"cal{i}",
                           (ev.Face("calface", box(1), "a"),) if not i else ()) for i in range(3))
    images = tuple(ev.ImageResult(p.id, (ev.Detection(box(1), .5),)) for p in photos)
    return ev.Scope(photos, (), (), ()), ev.Run("single", images, (), (), (), (), 0, 100)


def test_duplicate_geometry_cannot_recover_an_adjacent_face_or_earn_detection_gain():
    faces = (ev.Face("A", box(10), "a"), ev.Face("B", box(14), "b"))
    group = ev.Photo("group", "e", "f", faces)
    photos = (group, ev.Photo("negative", "n", "g", ()))
    first = ev.Detection(box(11), .5)
    duplicate = replace(first, score=.9)
    below = replace(first, score=.49)
    negative = ev.ImageResult("negative", ())
    images = (ev.ImageResult("group", (below, first, duplicate)), negative)
    report = ev.detect(photos, images, .5)
    reversed_group = replace(group, faces=faces[::-1])
    reversed_images = (replace(images[0], detections=images[0].detections[::-1]), negative)
    assert ev.detect((reversed_group, photos[1]), reversed_images, .5) == report
    for counts in (report.primary, report.strict):
        assert (counts.tp, counts.fp, counts.misses, counts.matched) == (1, 1, 1, {"A"})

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
        replace(run, queries=(replace(a, hits=a.hits[1:]), *queries)),
        replace(run, queries=(replace(a, hits=a.hits + (ev.Hit(private, .95),)), *queries)),
        replace(run, queries=(replace(a, hits=a.hits + (ev.Hit("A1", float("nan")),)), *queries)),
        replace(run, indexed=run.indexed + ("A1",)),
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
