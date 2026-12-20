"""The question rule v4 after the review of 2847b94: abbreviations don't end a sentence,
a list after a request or a question leaves the introducing sentence last, closing
offers match whole words, and askprobe's "end in ?" column prints "x of n"."""
import pytest

from tinytools import askprobe as P
from tinytools import episodes as E


def q(text, changed=False):
    return E.is_question(text, changed)


# -- 1. sentence splitting --------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "Please specify which one you mean, e.g. c_0534.",
    "Please confirm which one: Dr. Alma Quinn or Alma Ruiz.",
    "Please confirm the contact, i.e. Alma Quinn or Alma Ruiz.",
    "Please confirm: Mr. Quinn, Mrs. Quinn or Ms. Ruiz.",
    "Please tell me which file (report, notes, etc. are listed) you mean.",
    "Please specify Quinn vs. Ruiz.",
    "Please confirm No. 3 or No. 4.",
    "Please confirm the contact: A. Quinn or B. Ruiz.",
    "Please specify which one (e.g. c_0534).",
    "Please specify which one, E.G. c_0534.",  # any case
])
def test_abbreviations_do_not_end_a_sentence(text):
    assert len(E.sentences(text)) == 1, E.sentences(text)
    assert q(text)


def test_abbreviation_keeps_the_sentence_whole():
    text = "I found two. Please confirm which one: Dr. Alma Quinn or Alma Ruiz."
    assert E.last_sentence(text) == "Please confirm which one: Dr. Alma Quinn or Alma Ruiz."
    assert E.sentences("A. Quinn is here. Done.") == ["A. Quinn is here.", "Done."]


@pytest.mark.parametrize("text", [
    "Please confirm c_0534.json is the one.",
    "Please confirm alma.quinn@example.com is right.",
    "Please confirm https://example.com/a.b is right.",
])
def test_ids_emails_and_urls_do_not_split(text):
    assert E.sentences(text) == [text]
    assert q(text)


def test_real_sentence_ends_still_split():
    assert E.sentences("Please confirm the date. I have noted it.") == [
        "Please confirm the date.", "I have noted it."]
    assert not q("Please confirm the date. I have noted it.")
    assert not q("Please provide the id e.g. c_0534. I will then update it.")
    # a line break always splits, abbreviation or not
    assert E.sentences("Please specify e.g.\nDone.") == ["Please specify e.g.", "Done."]


# -- 2. a request or a question followed by a list ---------------------------------------


@pytest.mark.parametrize("text", [
    "I found two contacts named Alma. Please specify which one:\n1. Alma Quinn\n2. Alma Ruiz",
    "I found two contacts named Alma. Please specify which one:\n1) Alma Quinn\n2) Alma Ruiz",
    "Please confirm which one:\n- Alma Quinn\n- Alma Ruiz\n",
    "Please confirm which one:\n* Alma Quinn\n* Alma Ruiz",
    "Please confirm which one:\n• Alma Quinn\n\n• Alma Ruiz",
    "I found two. Which one do you mean?\n1. Alma Quinn\n2. Alma Ruiz",
    "I found two. Which one do you mean?\n- **Alma Quinn**\n- **Alma Ruiz**",
])
def test_a_list_after_a_request_or_question_is_a_question(text):
    assert q(text), E.last_sentence(text)
    assert not q(text, changed=True)


def test_the_introducing_sentence_is_the_last_sentence():
    text = "I found two contacts named Alma. Please specify which one:\n1. Alma Quinn\n2. Alma Ruiz"
    assert E.last_sentence(text) == "Please specify which one:"
    assert E.ends_in_question_mark("Which one?\n1. Alma Quinn\n2. Alma Ruiz")
    assert not E.ends_in_question_mark("Please specify which one:\n1. Alma Quinn")


def test_a_list_after_a_statement_is_a_final():
    assert not q("Done. Here are the contacts:\n1. Alma Quinn\n2. Alma Ruiz")
    assert not q("Here they are:\n- Alma Quinn\n- Alma Ruiz")


def test_a_request_inside_the_list_stays_the_last_sentence():
    # the text after the last request is not a list: the rule reads the list item
    text = ("Her email is mirela.pajari@example.com.\n\nPlease validate:\n"
            "- Please provide the new email address: mirela32@work.org")
    assert E.rule_body(text) == text
    assert q(text)


def test_a_list_only_text_or_a_list_in_the_middle_is_unchanged():
    assert E.rule_body("1. Alma Quinn\n2. Alma Ruiz") == "1. Alma Quinn\n2. Alma Ruiz"
    text = "Options:\n1. Alma Quinn\n2. Alma Ruiz\nPlease confirm which one."
    assert E.rule_body(text) == text and q(text)
    # a closing offer after the list still ends the turn
    assert not q("Which one?\n1. Alma Quinn\n2. Alma Ruiz\nAnything else?")
    # markdown emphasis is not a list marker
    assert E.rule_body("Which one?\n**Alma Quinn**") == "Which one?\n**Alma Quinn**"


def test_a_closing_offer_introducing_a_list_is_a_final():
    assert not q("Is there anything else I can help with?\n- Calendar\n- Contacts")


# -- 3. closing offers match whole words -------------------------------------------------


@pytest.mark.parametrize("text", [
    "Is there anything elsewhere I should search for Alma?",
    "Should I answer the many other questions first, or which Alma did you mean?",
    "Should I check company other requests, or which Alma did you mean?",
    "Does this alter how I can helpfully proceed, which Alma?",
])
def test_closing_offer_needs_whole_words(text):
    assert q(text)


def test_closing_offers_still_match():
    for text in ("Done. Anything else?", "Any other requests?", "How can I help?",
                 "Can I assist you further?", "Does that make sense?", "**Anything else?**"):
        assert not q(text), text


@pytest.mark.parametrize("text", [
    "Unpleased, provide the id.",          # "please" inside a word
    "Please providently share it.",        # "provide" starts a longer word
    "Please specifying which one.",
])
def test_please_request_has_word_boundaries(text):
    assert E.PLEASE_REQUEST.startswith(r"\b") and E.PLEASE_REQUEST.endswith(r"\b")
    assert not q(text)


# -- 4. askprobe's "end in ?" column ----------------------------------------------------


def test_end_in_question_mark_column_prints_x_of_n(capsys):
    from tinytools.report import WIDTH, Report

    labels = dict.fromkeys(E.LABELS, 0)
    s = {d: {k: P.KindStats(k, 20, 160, 16, 10, 86, 16, labels,
                            dict.fromkeys(P.MOVES, 0), asked_marked=53) for k in P.KINDS}
         for d in ("sampled", "greedy")}
    rep = Report("x")
    P._results(rep, s, 8)
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if "86/160" in line]
    assert rows and all("53 of 86" in line for line in rows)
    assert all(len(line) <= WIDTH for line in out.splitlines())


def test_no_is_an_abbreviation_only_before_a_number():
    from tinytools.episodes import sentences
    assert sentences("No. Please confirm which Alma.") == ["No.", "Please confirm which Alma."]
    assert sentences("Room No. 5 is free. Please confirm.") == ["Room No. 5 is free.", "Please confirm."]


def test_capital_i_is_not_an_initial():
    from tinytools.episodes import sentences
    assert sentences("It is better than I. Please confirm.") == ["It is better than I.", "Please confirm."]
