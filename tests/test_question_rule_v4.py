"""The question rule v4 (plan D25): each clause, each closing offer, the hand-backs, the
stripping, the full-width mark; the "of which end in ?" count; labels keyed by file; and
the re-read of an episodes file written under rule v0."""
import json

import pytest

from tinytools import episodes as E
from tinytools import milestone11 as M
from tinytools import workflows as wf
from tinytools.eprun import strip_stop


def q(text, changed=False):
    return E.is_question(text, changed)


# -- (a) ends in "?" or "？" after stripping -------------------------------------------------


@pytest.mark.parametrize("text", [
    "Which one?", "Which one？", "**Which one?**", "_Which one?_", "`Which one?`",
    "\"Which one?\"", "'Which one?'", "(Which one?)", "[Which one?]",
    "Which one?**  \n", "Which one? *)\"  ", "I found two: Alma Quinn and Alma Ruiz. Which one?",
])
def test_clause_a_question_mark_after_stripping(text):
    assert E.ends_in_question_mark(text)
    assert q(text)


@pytest.mark.parametrize("text", [
    "Which one?.", "Which one? I will wait.", "Which one?»", "Which one? <|im_end|>",
    "Which one?!", "?",
])
def test_clause_a_needs_the_mark_last(text):
    assert q(text) is (text == "?")  # a bare "?" is a question mark last, nothing else


def test_stripping_removes_only_the_listed_characters():
    assert E.rule_core("Which one?**_`\"')] \n\t") == "Which one?"
    assert E.rule_core("Which one?»") == "Which one?»"  # not in the list
    assert E.rule_core("Which one? <|im_end|>") == "Which one? <|im_end|>"
    assert E.rule_core("***") == ""
    assert E.TRAILING == "*_`\"')]"


def test_the_stop_token_is_the_rollouts_to_strip():
    text = "Which one？<|im_end|>"
    assert not q(text)
    assert q(strip_stop(text))
    assert E.turn_kind(strip_stop("Please confirm.<|endoftext|>"), None, False) == E.QUESTION


# -- (b) a please-request in the last sentence -----------------------------------------------


@pytest.mark.parametrize("verb", ["provide", "specify", "confirm", "tell", "let me know"])
def test_clause_b_each_verb(verb):
    text = f"I found two contacts named Linus. Please {verb} which one you mean."
    assert not E.ends_in_question_mark(text)
    assert q(text)
    assert q(text.upper())  # any case
    assert not q(text, changed=True)  # after a change: final, as before


@pytest.mark.parametrize("text", [
    "Please share the document with her.",  # a hand-back
    "Please share any notes.",
    "Please give it a new name.",
    "Please note the change.",
    "Please wait.",
    "Please try again later.",
    "I am pleased to tell you it's done.",  # no "please" + verb
    "Please, provide the id.",  # a comma breaks "please provide"
])
def test_clause_b_other_wording_is_final(text):
    assert not q(text)


def test_clause_b_reads_only_the_last_sentence():
    assert not q("Please provide the id. I will then update it.")
    assert q("I will then update it. Please provide the id.")
    assert not q("Please confirm the date.\nI have noted it.")  # a line break splits
    assert q("Two hits.\nPlease confirm which one")  # no full stop needed
    assert E.last_sentence("A. B? C！ D\n\nE.") == "E."
    assert E.last_sentence("") == ""


def test_please_share_as_the_final_sentence_is_a_final():
    text = "I found Hedda Engel and Hedda Lund. Please share the document with her."
    assert E.turn_kind(text, None, False) == E.FINAL


# -- closing offers in the last sentence ----------------------------------------------------


@pytest.mark.parametrize("text", [
    "Done. Anything else?",
    "Is there anything else I can help with?",
    "Please let me know if you need anything else.",
    "Please let me know if you have any other requests.",
    "Please let me know if you have any other questions.",
    "Any other requests?",
    "Can I assist you further?",
    "Please tell me if I can help you further.",
    "How can I help?",
    "How can I assist you today?",
    "How else can I help?",
    "How else can I assist you?",
    "Does this make sense?",
    "Does this all make sense in context?",
    "Does that make sense?",
    "**Anything else?**",
])
def test_each_closing_offer_is_a_final(text):
    assert not q(text)


def test_a_closing_offer_counts_only_in_the_last_sentence():
    # anywhere in that sentence: a closing phrase inside a real question reads final
    assert not q("Anything else aside, which Alma did you mean?")
    assert not q("Which Alma did you mean? Anything else?")
    assert q("If there's anything else, say so. Which Alma did you mean?")


# -- what the asking columns count ----------------------------------------------------------


def test_of_which_end_in_question_mark():
    t = M.tasks_by_id()
    ask = next(x for x in t.values() if x["kind"] == wf.ASK)
    look = ask["oracle"][0]
    v_q = E.check(ask, E.replay(ask, [look, {"text": "Which one?**", "calls": []},
                                      {"text": "Stop.", "calls": []}]))
    v_p = E.check(ask, E.replay(ask, [look, {"text": "Please specify which one.", "calls": []},
                                      {"text": "Stop.", "calls": []}]))
    assert (v_q.questions, v_q.questions_marked) == (1, 1)
    assert (v_p.questions, v_p.questions_marked) == (1, 0)
    tasks_ = [ask, ask]
    assert M.asked_counts(tasks_, [v_q, v_p], lambda x: True) == (2, 1, 2)
    assert M.question_rate(tasks_, [v_q, v_p]) == (0, 0, 0)  # F5 is not F1-F4


# -- labels keyed by file ---------------------------------------------------------------------


def test_labels_are_keyed_by_file_and_key(tmp_path):
    key = "wf-dev-0019:3:1"
    k0 = tmp_path / "k0-model-run-question-labels.jsonl"
    pas = tmp_path / "probe-after-search-model-run-question-labels.jsonl"
    k0.write_text(json.dumps({"key": key, "sha256": M.text_sha("A?"), "label": "question",
                              "drawn": "x, unstratified"}) + "\n")
    pas.write_text(json.dumps({"key": key, "sha256": M.text_sha("B."), "label": "final"})
                   + "\n")
    a, how = M.read_labels(k0)
    b, _ = M.read_labels(pas)
    assert set(a) == {("k0-model-run", key)} and how == ["x, unstratified"]
    assert set(b) == {("probe-after-search-model-run", key)}
    both = a | b
    assert len(both) == 2  # the shared key no longer collides
    turn = {"key": key, "rule": E.QUESTION, "text": "A?"}
    assert M.confusion([turn | {"source": "k0-model-run"}], both) == {
        (E.QUESTION, "question"): 1}
    assert M.confusion([turn | {"source": "probe-after-search-model-run"}], both) == {}
    assert M.label_source(k0) == "k0-model-run"


def test_under_v0_rereads_the_rule_column():
    turns = [{"source": "s", "key": "a", "text": "Please confirm.", "changed": False,
              "rule": E.QUESTION},
             {"source": "s", "key": "b", "text": "Done. Anything else?", "changed": False,
              "rule": E.FINAL}]
    assert [t["rule"] for t in M.under_v0(turns)] == [E.FINAL, E.QUESTION]


# -- re-reading a rule v0 file under v4 -----------------------------------------------------


def _call_text(turn):
    return "".join(f"<tool_call>\n{json.dumps(c)}\n</tool_call>" for c in turn["calls"])


def _row(task, texts, rule, end=E.END_FINAL):
    return {"id": task["id"], "kind": task["kind"], "sample": 0, "decoding": "sampled",
            "turns": [{"text": x} for x in texts], "rule": rule, "end": end}


def test_reread_statuses():
    by = M.tasks_by_id()
    t = next(x for x in by.values() if x["kind"] == "F2" and not x["inject"])
    look = _call_text(t["oracle"][0])
    acts = [_call_text(x) for x in t["oracle"][1:] if x["calls"]]
    done = t["oracle"][-1]["text"]
    # the oracle as v0 saw it: the same under v4, success exact
    same = _row(t, [look, *acts, done], ["call"] * (1 + len(acts)) + ["final"])
    status, v, _ = M.reread(t, same)
    assert status == M.SAME and v.success
    # a v0 final that v4 reads as a question: the episode would go on
    goes = _row(t, [look, "Please confirm the new number."], ["call", "final"])
    status, v, turns = M.reread(t, goes)
    assert status == M.GOES_ON and v is None and turns[-1].kind == E.QUESTION
    # a v0 question that v4 reads as a final: the episode ends there, exact
    early = _row(t, [look, "Done. Anything else?", *acts, done],
                 ["call", "question"] + ["call"] * len(acts) + ["final"])
    status, v, turns = M.reread(t, early)
    assert status == M.ENDS_EARLIER and len(turns) == 2 and not v.success
    rows = [{"task": t, "status": s, "verdict": vv, "asked_v0": a0, "asked": a, "marked": m}
            for s, vv, a0, a, m in ((M.SAME, None, False, False, False),
                                    (M.GOES_ON, None, False, True, False),
                                    (M.ENDS_EARLIER, None, True, False, False))]
    assert M.reread_table(rows) == [["F2", 3, 1, 1, 0, 1, 0], ["F1-F4", 3, 1, 1, 0, 1, 0]]


def test_row_rule_and_episode_rows_carry_v4():
    assert M.row_rule({}) == "v0"
    assert M.row_rule({"question_rule": "v4"}) == "v4"
