import contextlib
from dataclasses import dataclass
import io
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

from avito_i2i import build
from avito_i2i.prepare import DAY, pack


FOLD = 3
CUTOFF = -FOLD * DAY
USER, LOWER_BOUND_USER, NEXT_USER = 7, 8, 45
ANCHOR, TARGET, ALTERNATIVE, BLOCKED, MOVING, LATE, UNSEEN = range(101, 108)
NEW_ANCHOR, CATALOG_ONLY = 201, 202
GROUP = (11, 7, 17)
MOVED_GROUP = (12, 7, 27)
VIEW, FAVORITE, CONTACT = "view", "favorite", "first_text_message"

HISTORY_SCHEMA = {
    "item_id": pl.Int32,
    "user_id": pl.Int32,
    "event_time_offset_us": pl.Int64,
    "event_type": pl.String,
    "microcat_id": pl.Int32,
    "region_id": pl.Int32,
    "location_id": pl.Int32,
}
CATALOG_SCHEMA = {key: HISTORY_SCHEMA[key] for key in (
    "item_id", "microcat_id", "region_id", "location_id",
)}
REQUEST_SCHEMA = {
    "request_id": pl.String,
    "user_id": pl.Int32,
    "anchor_item_id": pl.Int32,
    "anchor_view_offset_us": pl.Int64,
}
REQUEST_RECORD = struct.Struct("<5i")
CANDIDATE_RECORD = struct.Struct("<2i60f")

# Positions in the native feature record.
ANCHOR_GRAPH = 11
GRAPH_CONTACT = 16
ANCHOR_LOCATION_MATCH = 18
USER_VIEWS = 21
ANCHOR_AGE = 31
ITEM_VIEWS = 39
ITEM_CONTACTS = 41


def event(item, user, seconds, kind=VIEW, metadata=GROUP):
    return item, user, (CUTOFF + seconds) * 1_000_000, kind, *metadata


def request(user, anchor, seconds):
    return f"r_{user}_{anchor}", user, anchor, seconds * 1_000_000


PREFIX = (
    event(ANCHOR, USER, -120),
    event(ANCHOR, 12, -1_000),
    event(TARGET, 12, -900),
    event(TARGET, 12, -800, FAVORITE),
    event(TARGET, 12, -700, CONTACT),
    event(ANCHOR, 13, -600),
    event(ALTERNATIVE, 15, -35_000),
    event(MOVING, 16, -36_000),
    event(LATE, 17, -37_000),
)
BASE_LABEL = (event(TARGET, USER, 0, CONTACT),)
CATALOG = tuple((item, *GROUP) for item in (ANCHOR, TARGET, ALTERNATIVE, MOVING, LATE))
REQUESTS = (request(USER, ANCHOR, -60),)


@dataclass(frozen=True)
class Candidate:
    item: int
    label: int
    features: tuple[float, ...]


@dataclass(frozen=True)
class Query:
    user: int
    anchor: int
    index: int
    relevant: int
    candidates: tuple[Candidate, ...]

    @property
    def labels(self):
        return {candidate.item for candidate in self.candidates if candidate.label}

    @property
    def items(self):
        return {candidate.item for candidate in self.candidates}

    @property
    def ranked_features(self):
        return tuple((candidate.item, candidate.features) for candidate in self.candidates)

    def features_for(self, item):
        return next(candidate.features for candidate in self.candidates if candidate.item == item)


def read_queries(path):
    with path.open("rb") as stream:
        while header := stream.read(REQUEST_RECORD.size):
            user, anchor, index, relevant, size = REQUEST_RECORD.unpack(header)
            candidates = []
            for _ in range(size):
                item, label, *features = CANDIDATE_RECORD.unpack(stream.read(CANDIDATE_RECORD.size))
                candidates.append(Candidate(item, label, tuple(features)))
            yield Query(user, anchor, index, relevant, tuple(candidates))


class TemporalLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.engine = cls.root / "engine"
        with patch.multiple(build, ROOT=cls.root, ENGINE=cls.engine):
            build.compile_engine()

    def run_snapshots(self, history, *, catalog=CATALOG, requests=REQUESTS, days=(FOLD, FOLD)):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            for name, rows, schema in (
                ("history", history, HISTORY_SCHEMA),
                ("catalog", catalog, CATALOG_SCHEMA),
                ("requests_extra", requests, REQUEST_SCHEMA),
            ):
                pl.DataFrame(rows, schema=schema, orient="row").write_parquet(root / f"{name}.parquet")

            packed = root / "packed"
            with contextlib.redirect_stdout(io.StringIO()):
                pack(root, packed)

            queries = {day: {} for day in range(days[0], days[1] + 1)}
            counts = {day: (0, 0, 0, 0, 0) for day in queries}
            for shard in sorted(packed.glob("g*.bin")):
                if not shard.stat().st_size:
                    continue
                output = root / shard.stem
                result = subprocess.run(
                    [str(self.engine), str(shard), str(output), *map(str, days), "20"],
                    check=True, capture_output=True, text=True, timeout=15,
                )
                for line in result.stdout.splitlines():
                    day, *values = map(int, line.split())
                    counts[day] = tuple(a + b for a, b in zip(counts[day], values, strict=True))
                for day, records in queries.items():
                    for query in read_queries(Path(f"{output}.{day}")):
                        key = (query.user, query.anchor)
                        self.assertNotIn(key, records)
                        records[key] = query
            return queries, counts

    def test_future_events_can_be_injected_or_deleted_without_changing_prefix(self):
        future = (
            event(ALTERNATIVE, USER, 0),
            event(ALTERNATIVE, 13, 0, CONTACT),
            event(UNSEEN, USER, 1, CONTACT),
            event(ANCHOR, 13, 60, FAVORITE),
            event(TARGET, USER, DAY + 600),
            event(TARGET, 30, DAY + 900, CONTACT, MOVED_GROUP),
        )
        with_future, future_counts = self.run_snapshots(PREFIX + BASE_LABEL + future)
        without_future, base_counts = self.run_snapshots(PREFIX + BASE_LABEL)
        query = without_future[FOLD][USER, ANCHOR]
        self.assertEqual(query.labels, {TARGET})
        self.assertEqual(query.features_for(ALTERNATIVE)[USER_VIEWS], 0)
        self.assertNotIn(UNSEEN, query.items)
        self.assertEqual(with_future[FOLD][USER, ANCHOR], query)
        self.assertEqual(with_future[FOLD][13, ANCHOR].labels, {ALTERNATIVE})
        self.assertNotIn((13, ANCHOR), without_future[FOLD])
        self.assertEqual(future_counts[FOLD][0], base_counts[FOLD][0])

    def test_changing_labels_preserves_candidate_order_and_all_features(self):
        first, first_counts = self.run_snapshots(PREFIX + BASE_LABEL)
        second, second_counts = self.run_snapshots(PREFIX + (event(ALTERNATIVE, USER, 45, CONTACT),))
        before, after = first[FOLD][USER, ANCHOR], second[FOLD][USER, ANCHOR]
        self.assertEqual(before.labels, {TARGET})
        self.assertEqual(after.labels, {ALTERNATIVE})
        self.assertEqual((before.relevant, after.relevant), (1, 1))
        self.assertEqual(before.ranked_features, after.ranked_features)
        self.assertEqual(first_counts, second_counts)

    def test_catalog_and_supplied_requests_are_isolated_from_historical_folds(self):
        history = PREFIX + BASE_LABEL
        catalog = (
            (ANCHOR, 11, 7, 99), (TARGET, *GROUP), (ALTERNATIVE, *MOVED_GROUP),
            (MOVING, *GROUP), (CATALOG_ONLY, 11, 7, 99),
        )
        requests = (request(99, CATALOG_ONLY, -60), request(USER, ANCHOR, -7_200))
        original = self.run_snapshots(history)
        self.assertEqual(original[0][FOLD][USER, ANCHOR].labels, {TARGET})
        self.assertEqual(original, self.run_snapshots(history, catalog=catalog, requests=requests))

        old_serving, _ = self.run_snapshots(history, days=(0, 0))
        new_serving, _ = self.run_snapshots(history, catalog=catalog, requests=requests, days=(0, 0))
        old_query = old_serving[0][USER, ANCHOR]
        new_query = new_serving[0][USER, ANCHOR]
        self.assertEqual(old_query.index, 0)
        self.assertEqual(new_query.index, 1)
        self.assertIn((99, CATALOG_ONLY), new_serving[0])
        self.assertIn(ALTERNATIVE, old_query.items)
        self.assertNotIn(ALTERNATIVE, new_query.items)
        self.assertNotIn(TARGET, new_query.items)
        features = new_query.features_for(CATALOG_ONLY)
        self.assertEqual(features[ANCHOR_LOCATION_MATCH], 1)
        self.assertEqual(features[ITEM_VIEWS], 0)

    def test_graph_uses_only_prefix_contacts(self):
        baseline, _ = self.run_snapshots(PREFIX + BASE_LABEL)
        future, _ = self.run_snapshots(PREFIX + BASE_LABEL + (event(ALTERNATIVE, 13, 0, CONTACT),))
        past, _ = self.run_snapshots(PREFIX + BASE_LABEL + (event(ALTERNATIVE, 13, -1, CONTACT),))
        base = baseline[FOLD][USER, ANCHOR]
        self.assertGreater(base.features_for(TARGET)[GRAPH_CONTACT], 0)
        self.assertEqual(base.features_for(ALTERNATIVE)[GRAPH_CONTACT], 0)
        self.assertEqual(base.ranked_features, future[FOLD][USER, ANCHOR].ranked_features)
        alt = past[FOLD][USER, ANCHOR].features_for(ALTERNATIVE)
        self.assertGreater(alt[ANCHOR_GRAPH], 0)
        self.assertGreater(alt[GRAPH_CONTACT], 0)
        self.assertEqual(alt[ITEM_CONTACTS], 1)

    def test_strict_cutoff_for_features_candidates_anchors_and_labels(self):
        history = PREFIX + BASE_LABEL + (
            event(ALTERNATIVE, USER, 0),
            event(ALTERNATIVE, USER, DAY - 1, CONTACT),
            event(ALTERNATIVE, USER, DAY - 2, CONTACT),
            event(LATE, USER, DAY, CONTACT),
            event(UNSEEN, USER, 0),
            event(UNSEEN, USER, 1, CONTACT),
            event(BLOCKED, USER, -4_000, CONTACT),
            event(BLOCKED, USER, 50, CONTACT),
            event(ANCHOR, USER, 100, CONTACT),
            event(ANCHOR, LOWER_BOUND_USER, -6 * 3_600),
            event(ALTERNATIVE, LOWER_BOUND_USER, 0, CONTACT),
            event(ANCHOR, 9, -6 * 3_600 - 1),
            event(ALTERNATIVE, 9, 0, CONTACT),
        )
        snapshots, counts = self.run_snapshots(history)
        query = snapshots[FOLD][USER, ANCHOR]
        self.assertEqual(query.labels, {TARGET, ALTERNATIVE})
        self.assertEqual(query.relevant, 2)
        self.assertEqual(query.features_for(ALTERNATIVE)[ANCHOR_AGE], 120)
        self.assertEqual(query.features_for(ALTERNATIVE)[USER_VIEWS], 0)
        self.assertEqual(query.features_for(ALTERNATIVE)[ITEM_VIEWS], 1)
        self.assertEqual(query.features_for(ALTERNATIVE)[ITEM_CONTACTS], 0)
        self.assertTrue({BLOCKED, UNSEEN}.isdisjoint(query.items))
        self.assertEqual(snapshots[FOLD][LOWER_BOUND_USER, ANCHOR].labels, {ALTERNATIVE})
        self.assertNotIn((9, ANCHOR), snapshots[FOLD])
        self.assertEqual(counts[FOLD][1:3], (2, 3))

    def test_metadata_changes_take_effect_only_in_later_snapshots(self):
        common = PREFIX + BASE_LABEL + (
            event(ANCHOR, USER, DAY - 120),
            event(ALTERNATIVE, USER, DAY, CONTACT),
            event(NEW_ANCHOR, NEXT_USER, DAY - 100, metadata=MOVED_GROUP),
            event(MOVING, NEXT_USER, DAY, CONTACT, MOVED_GROUP),
        )
        changed = common + (event(MOVING, 16, 0, metadata=MOVED_GROUP),)
        before, _ = self.run_snapshots(common, days=(FOLD - 1, FOLD))
        after, after_counts = self.run_snapshots(changed, days=(FOLD - 1, FOLD))
        self.assertEqual(before[FOLD], after[FOLD])
        earlier = after[FOLD][USER, ANCHOR]
        self.assertEqual(earlier.labels, {TARGET})
        self.assertEqual(earlier.features_for(MOVING)[ANCHOR_LOCATION_MATCH], 1)
        later = after[FOLD - 1][USER, ANCHOR]
        self.assertEqual(later.labels, {ALTERNATIVE})
        self.assertIn(MOVING, before[FOLD - 1][USER, ANCHOR].items)
        self.assertNotIn(MOVING, later.items)
        self.assertNotIn((NEXT_USER, NEW_ANCHOR), before[FOLD - 1])
        moved_query = after[FOLD - 1][NEXT_USER, NEW_ANCHOR]
        self.assertEqual(moved_query.labels, {MOVING})
        self.assertEqual(moved_query.features_for(MOVING)[ITEM_VIEWS], 2)
        for day in (FOLD - 1, FOLD):
            with self.subTest(day=day):
                single, single_counts = self.run_snapshots(changed, days=(day, day))
                self.assertEqual(single[day], after[day])
                self.assertEqual(single_counts[day], after_counts[day])
