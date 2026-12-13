"""Проверка файлов рекомендаций по публичным данным задания."""

import argparse
import re
from pathlib import Path

import polars as pl


_HEADER = "request_id,item_ids"
_ITEM_ID = re.compile(r"-?[0-9]{1,19}")
_MAX_SMALL_BYTES = 5_000_000


def _without_line_ending(line):
    if line.endswith("\n"):
        return line[:-1].removesuffix("\r")
    return line


def _read_answer(path):
    request_ids = []
    item_lists = []
    with path.open(encoding="utf-8", newline="\n") as stream:
        if _without_line_ending(stream.readline()) != _HEADER:
            raise ValueError(f"{path}: ожидается заголовок {_HEADER}")
        seen = set()
        for line_number, line in enumerate(stream, 2):
            request, comma, items = _without_line_ending(line).partition(",")
            if not comma or not request or any(char in request for char in '\r\n"'):
                raise ValueError(f"{path}:{line_number}: ожидаются request_id и item_ids через запятую")
            if request in seen:
                raise ValueError(f"{path}:{line_number}: повтор запроса {request}")
            fields = items.split(" ") if items else []
            if len(fields) > 10 or any(_ITEM_ID.fullmatch(field) is None for field in fields):
                raise ValueError(f"{path}:{line_number}: ожидается до 10 целых item_id через одиночный пробел")
            ids = [int(field) for field in fields]
            if any(item < -(2**63) or item >= 2**63 for item in ids):
                raise ValueError(f"{path}:{line_number}: item_id за пределами знакового Int64")
            if len(ids) != len(set(ids)):
                raise ValueError(f"{path}:{line_number}: повтор item_id в запросе {request}")
            seen.add(request)
            request_ids.append(request)
            item_lists.append(ids)
    return pl.DataFrame(
        {"request_id": request_ids, "item_ids": item_lists},
        schema={"request_id": pl.String, "item_ids": pl.List(pl.Int64)},
    )


def _check_coverage(answers, requests, path):
    extra = answers.join(requests, on="request_id", how="anti")
    missing = requests.join(answers, on="request_id", how="anti")
    if extra.height or missing.height:
        raise ValueError(
            f"{path}: неизвестных запросов {extra.height}, пропущенных {missing.height}. "
            f"Примеры неизвестных {extra['request_id'].head(3).to_list()}, "
            f"пропущенных {missing['request_id'].head(3).to_list()}"
        )


def validate(data, small, extra):
    """Проверяет оба CSV, возвращает число строк без заголовка в каждом файле."""
    data, small, extra = Path(data), Path(small), Path(extra)
    if small.stat().st_size > _MAX_SMALL_BYTES:
        raise ValueError(f"{small}: размер файла превышает {_MAX_SMALL_BYTES} байт")
    small_answers, extra_answers = _read_answer(small), _read_answer(extra)
    small_requests = pl.read_parquet(data / "requests.parquet", columns=["request_id"])
    extra_requests = pl.read_parquet(
        data / "requests_extra.parquet", columns=["request_id", "user_id", "anchor_item_id"]
    ).with_columns(pl.col("anchor_item_id").cast(pl.Int64))
    _check_coverage(small_answers, small_requests, small)
    _check_coverage(extra_answers, extra_requests, extra)

    mismatches = small_answers.join(extra_answers, on="request_id", how="left", suffix="_extra").filter(
        pl.col("item_ids_extra").is_null() | (pl.col("item_ids") != pl.col("item_ids_extra"))
    )
    if mismatches.height:
        raise ValueError(f"Ответы в двух файлах различаются для запроса {mismatches['request_id'][0]}")

    choices = extra_answers.explode("item_ids").rename({"item_ids": "item_id"}).drop_nulls("item_id")
    known_ids = pl.concat([
        choices.select("item_id"),
        extra_requests.select(pl.col("anchor_item_id").alias("item_id")),
    ]).unique()
    catalog = (
        pl.scan_parquet(data / "catalog.parquet")
        .select(pl.col("item_id").cast(pl.Int64), "microcat_id", "region_id")
        .join(known_ids.lazy(), on="item_id", how="semi")
        .collect(engine="streaming")
    )
    anchors = extra_requests.join(
        catalog.rename({"item_id": "anchor_item_id"}), on="anchor_item_id", how="left"
    )
    missing_anchors = anchors.filter(pl.col("microcat_id").is_null() | pl.col("region_id").is_null())
    if missing_anchors.height:
        raise ValueError(f"Нет категории или региона опоры для запроса {missing_anchors['request_id'][0]}")
    if not choices.height:
        return small_answers.height, extra_answers.height

    checked = choices.join(anchors, on="request_id").join(catalog, on="item_id", how="left", suffix="_item")
    invalid = checked.filter(
        (pl.col("item_id") == pl.col("anchor_item_id"))
        | pl.col("microcat_id_item").is_null()
        | pl.col("region_id_item").is_null()
        | (pl.col("microcat_id") != pl.col("microcat_id_item"))
        | (pl.col("region_id") != pl.col("region_id_item"))
    )
    if invalid.height:
        request, item = invalid.select("request_id", "item_id").row(0)
        raise ValueError(f"Запрос {request}: объявление {item} не подходит по каталогу или совпадает с опорой")

    pairs = checked.select("user_id", "item_id").unique()
    previous_messages = (
        pl.scan_parquet(data / "history.parquet")
        .filter(pl.col("event_type") == "first_text_message")
        .select(pl.col("user_id").cast(pairs.schema["user_id"]), pl.col("item_id").cast(pl.Int64))
        .join(pairs.lazy(), on=["user_id", "item_id"], how="semi")
        .limit(1)
        .collect(engine="streaming")
    )
    if previous_messages.height:
        user, item = previous_messages.row(0)
        request = checked.filter((pl.col("user_id") == user) & (pl.col("item_id") == item))["request_id"][0]
        raise ValueError(f"Запрос {request}: пользователь уже писал по объявлению {item}")
    return small_answers.height, extra_answers.height


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверить файлы рекомендаций")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        small_count, extra_count = validate(args.data, args.small, args.extra)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        parser.exit(1, f"Проверка не пройдена. {exc}\n")
    print(f"Проверка пройдена. Запросов в answer.csv {small_count}, в answer_extra.csv {extra_count}.")


if __name__ == "__main__":
    main()
