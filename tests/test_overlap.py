"""toolace-overlap's pure helpers (src/tinytools/overlap.py), on small fixtures."""

import json

from tinytools import overlap, tools
from tinytools.overlap import (bfcl_name, index, items_sharing, items_with_verbatim,
                               kind_count, norm_name, norm_text, read_jsonl, shared_names,
                               user_texts, verbatim_hits)


def _row(names, *users):
    msgs = []
    for u in users:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": "ok"}]
    return {"tools": [{"type": "function", "function": {"name": n}} for n in names],
            "messages": msgs}


ROWS = [
    _row(["Get Stock Price", "stockQuote"], "What is AAPL at?"),
    _row(["get_stock_price", "Economic Events Calendar"], "what  is AAPL\tat?", "thanks"),
    _row(["Weather Forecast"], "Rain in Paris?"),
    _row([], "Hello"),
]


def test_norm_name():
    assert norm_name("Get Stock Price") == "getstockprice"
    assert norm_name("get_stock_price") == "getstockprice"
    assert norm_name("contact/save") == "contactsave"
    assert norm_name("HydrationReminder.setReminder") == "hydrationremindersetreminder"


def test_bfcl_name_takes_the_last_dotted_part():
    assert bfcl_name("math.factorial") == "factorial"
    assert bfcl_name("a.b.Get_Weather") == "getweather"
    assert bfcl_name("calculate_bmi") == "calculatebmi"


def test_norm_text_collapses_whitespace_and_case():
    assert norm_text("  What  is\tAAPL\nat? ") == "what is aapl at?"


def test_read_jsonl_does_not_split_on_u0085(tmp_path):
    p = tmp_path / "x.jsonl"
    recs = [{"t": "a\u0085b"}, {"t": "c"}]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
                 encoding="utf-8")
    assert read_jsonl(p) == recs


def test_user_texts_skips_other_roles_and_non_strings():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "A  B"},
            {"role": "user", "content": None}, {"role": "assistant", "content": "C"}]
    assert user_texts(msgs) == ["a b"]


def test_index_counts_rows_names_and_repeats():
    t = index(ROWS)
    assert t.rows == 4
    # a row with two spellings of one name counts once for it
    assert t.name_rows["getstockprice"] == 2
    assert t.name_rows["stockquote"] == 1
    assert len(t.name_rows) == 4
    assert t.spelling["getstockprice"] == "Get Stock Price"  # tie: alphabetical
    assert "thanks" in t.users and "what is aapl at?" in t.users
    assert (t.repeated_firsts, t.repeated_texts) == (2, 1)


def test_verbatim_matching():
    t = index(ROWS)
    assert verbatim_hits(["WHAT IS AAPL AT?", "what is aapl", "Rain in  Paris?"], t.users) == 2
    assert items_with_verbatim([["nope", "hello"], ["nope"], []], t.users) == 1


def test_kind_count_counts_rows_once():
    t = index(ROWS)
    k = kind_count(t, "stock")
    assert k.names == ("getstockprice", "stockquote")  # most-offered first
    assert k.rows == 2  # row 0 offers two stock names but counts once
    assert kind_count(t, "calendar").rows == 1
    assert kind_count(t, "reminder") == overlap.KindCount("reminder", (), 0)


def test_items_sharing_and_shared_names():
    t = index(ROWS)
    items = [["finance.get_stock_price", "x"], ["weather_forecast"], ["foo"],
             ["getStockPrice", "get_stock_price"]]
    assert items_sharing(items, t.name_rows) == 3
    # the last item offers the name twice and counts once for it
    assert shared_names(items, t.name_rows) == [("getstockprice", 2), ("weatherforecast", 1)]


def test_every_tool_has_a_keyword_in_its_name():
    ours = list(tools.TOOL_NAMES) + list(tools.DISTRACTOR_NAMES)
    assert sorted(overlap.KEYWORDS) == sorted(ours)
    for name, kw in overlap.KEYWORDS.items():
        assert kw in norm_name(name)


def test_run_stops_before_writing_when_the_training_set_is_not_sft_datas(tmp_path):
    """A different data/sft/real.jsonl stops the command with a non-zero exit, and no
    capture is written (the counts would describe another set)."""
    import pytest

    real = tmp_path / "data" / "sft" / "real.jsonl"
    real.parent.mkdir(parents=True)
    real.write_text('{"messages": []}\n', encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        overlap.run(tmp_path)
    assert e.value.code not in (0, None)
    assert not (tmp_path / "outputs").exists()
    overlap.check_real_set("ab" * 32, "ab" * 32, real)  # the same sha: no exit
