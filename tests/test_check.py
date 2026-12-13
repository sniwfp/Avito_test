import polars as pl
import pytest

from avito_i2i.check import validate


@pytest.fixture
def challenge(tmp_path):
    requests = pl.DataFrame({
        "request_id": ["r_-1_2", "r_4_9"],
        "user_id": [-1, 4],
        "anchor_item_id": [2, 9],
    })
    requests.head(1).write_parquet(tmp_path / "requests.parquet")
    requests.write_parquet(tmp_path / "requests_extra.parquet")
    pl.DataFrame({
        "item_id": [2, 9, -3, 5, 6, 7],
        "microcat_id": [11, 11, 11, 11, 20, 11],
        "region_id": [30, 30, 30, 30, 30, 31],
    }).write_parquet(tmp_path / "catalog.parquet")
    pl.DataFrame({
        "item_id": [-3, 5],
        "user_id": [-1, -1],
        "event_type": ["view", "first_text_message"],
    }).write_parquet(tmp_path / "history.parquet")
    return tmp_path


def _write_answers(challenge, small_ids, extra_ids, extra_row="r_4_9,\n"):
    small, extra = challenge / "answer.csv", challenge / "answer_extra.csv"
    small.write_text(f"request_id,item_ids\nr_-1_2,{small_ids}\n", encoding="utf-8")
    extra.write_text(f"request_id,item_ids\n{extra_row}r_-1_2,{extra_ids}\n", encoding="utf-8")
    return small, extra


def test_validates_signed_ids_and_empty_answer_in_any_row_order(challenge):
    small, extra = _write_answers(challenge, "-3", "-3")
    assert validate(challenge, small, extra) == (1, 2)


@pytest.mark.parametrize(("ids", "message"), [
    ("-3 -3", "повтор item_id"),
    ("-3  5", "одиночный пробел"),
    ("2", "совпадает с опорой"),
    ("5", "уже писал"),
    ("6", "не подходит по каталогу"),
    ("7", "не подходит по каталогу"),
    ("99", "не подходит по каталогу"),
])
def test_rejects_invalid_items(challenge, ids, message):
    small, extra = _write_answers(challenge, ids, ids)
    with pytest.raises(ValueError, match=message):
        validate(challenge, small, extra)


def test_rejects_incomplete_or_conflicting_answers(challenge):
    small, extra = _write_answers(challenge, "-3", "", extra_row="")
    with pytest.raises(ValueError, match="пропущенных 1"):
        validate(challenge, small, extra)
    small, extra = _write_answers(challenge, "-3", "")
    with pytest.raises(ValueError, match="различаются"):
        validate(challenge, small, extra)


def test_rejects_duplicate_requests(challenge):
    small, extra = _write_answers(challenge, "-3", "-3", extra_row="r_-1_2,-3\nr_4_9,\n")
    with pytest.raises(ValueError, match="повтор запроса"):
        validate(challenge, small, extra)


def test_rejects_small_file_above_limit(challenge):
    small, extra = _write_answers(challenge, "", "")
    with small.open("wb") as stream:
        stream.truncate(5_000_001)
    with pytest.raises(ValueError, match="превышает 5000000 байт"):
        validate(challenge, small, extra)
