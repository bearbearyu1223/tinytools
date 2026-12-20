"""Post 11's K0 (milestone11 --k0): the task pick, quantiles, the call counts, the kill
rules, the label sample and the confusion table."""

import json
from collections import Counter

from tinytools import episodes as E
from tinytools import eprun as R
from tinytools import milestone11 as M
from tinytools import workflows as wf


def test_k0_tasks_are_ten_per_family_split_over_kinds():
    dev = wf.generate(0)["dev"]
    picked = M.k0_tasks(dev)
    assert Counter(t["family"] for t in picked) == dict.fromkeys(wf.TRAIN_FAMILIES, 10)
    k = Counter(t["kind"] for t in picked)
    assert k["F1 rename"] == k["F1 delete"] == k[wf.ASK] == k[wf.TWIN] == 5
    for kind in k:  # the first by id
        mine = sorted((t["id"] for t in dev if t["kind"] == kind))
        assert sorted(t["id"] for t in picked if t["kind"] == kind) == mine[:k[kind]]


def test_quantiles():
    assert M.quantiles([]) == (0, 0, 0, 0)
    xs = list(range(1, 101))
    assert M.quantiles(xs) == (50, 90, 99, 100)
    assert M.quantiles([5, 1, 3]) == (3, 5, 5, 5)


def _run(turns):
    run = R.EpisodeRun({"id": "x", "kind": "F2"}, 0, None)  # type: ignore[arg-type]
    run.turns = [R.TurnRecord("", 5, True, well, tags, obs) for well, tags, obs in turns]
    return run


def test_second_call_and_call_after_response():
    r = _run([(True, 1, 30), (True, 1, 30), (False, 0, 0)])
    assert M.second_call(r) and M.call_after_response(r)
    r = _run([(True, 1, 30), (False, 1, 30), (False, 0, 0)])  # a broken second call
    assert not M.second_call(r) and M.call_after_response(r) is False
    r = _run([(False, 0, 15), (False, 0, 0)])  # a question, never a tool result
    assert M.call_after_response(r) is None


def test_kill_rules():
    ok = {"F1": 20.0, "F2": 3.0, "F3": 95.0, "F4": 50.0, "F5": 10.0}
    assert M.kill_verdict(ok, 60.0) == (["F2", "F3"], False)
    assert M.kill_verdict(ok | {"F4": 4.0}, 60.0)[1]  # three outside
    assert M.kill_verdict(ok, 49.9)[1]  # too few second turns
    assert not M.kill_verdict(dict.fromkeys(wf.TRAIN_FAMILIES, 5.0), 50.0)[1]  # edges pass


def test_label_sample_is_unstratified_seeded_and_sized():
    turns = [{"key": f"t{i:03d}", "rule": E.QUESTION if i % 5 == 0 else E.FINAL, "text": ""}
             for i in range(200)]
    s = M.label_sample(turns)
    assert len(s) == M.LABEL_N == 60
    assert s == M.label_sample(list(reversed(turns)))  # order of the input doesn't matter
    assert [t["key"] for t in s] == sorted(t["key"] for t in s)
    assert s != M.label_sample(turns, seed=1)
    assert len(M.label_sample(turns[:30])) == 30  # all there is
    # unstratified: over many seeds the question share tracks the population's 20%
    share = sum(t["rule"] == E.QUESTION for k in range(200) for t in M.label_sample(turns, seed=k))
    assert abs(share / (200 * 60) - 0.2) < 0.02
    assert M.sample_text(60, 638) == "60 of the 638 no-call turns at random (seed 0), unstratified"


def _lab(label, text):
    return {"label": label, "sha256": M.text_sha(text)}


def test_confusion_counts_a_label_only_for_its_own_text():
    turns = [{"source": "k0-x", "key": "a", "rule": E.QUESTION, "text": "Which one?"},
             {"source": "k0-x", "key": "b", "rule": E.FINAL, "text": "Please provide the name."},
             {"source": "k0-x", "key": "c", "rule": E.FINAL, "text": "Done."},
             {"source": "k0-x", "key": "d", "rule": E.QUESTION, "text": "Who?"}]
    labels = {("k0-x", "a"): _lab("question", "Which one?"),
              ("k0-x", "b"): _lab("question", "Please provide the name."),
              ("k0-x", "c"): _lab("final", "Done."),
              ("k0-x", "d"): _lab("final", "a different reply")}
    got = M.confusion(turns, labels)
    assert got == {(E.QUESTION, "question"): 1, (E.FINAL, "question"): 1,
                   (E.FINAL, "final"): 1}
    assert M.confusion(turns, {("k0-x", "a"): "question"}) == {}  # a bare label never counts
    assert M.confusion(turns, {"a": _lab("question", "Which one?")}) == {}  # key alone: no
    assert M.rates(got) == (100.0, 50.0)
    assert M.rates({}) == (0.0, 0.0)


def test_second_turn_share_counts_every_episode():
    runs = [_run([(True, 1, 30), (True, 1, 30)]), _run([(False, 0, 0)]),
            _run([(True, 1, 30), (False, 0, 0)]), _run([(True, 2, 30), (True, 1, 0)])]
    assert M.second_turn_share(runs) == (2, 4, 50.0)
    assert M.second_turn_share([]) == (0, 0, 0.0)
    assert M.second_call is M.second_turn


def test_killing_rules_name_what_fired():
    assert M.killing_rules([], 60.0) == []
    assert M.killing_rules(["F1", "F2", "F3"], 60.0) == ["success band"]
    assert M.killing_rules(["F1"], 10.0) == ["second turn"]
    assert M.killing_rules(["F1", "F2", "F3"], 10.0) == ["success band", "second turn"]


def test_capture_names_carry_model_and_mode():
    assert M.capture_name(M.MODELS[False], False) == "k0-Qwen2.5-1.5B-Instruct"
    assert M.capture_name(M.MODELS[True], True) == "k0-quick-Qwen2.5-0.5B-Instruct"


def test_please_pattern():
    import re
    hit = ["Please provide the correct start_time format again.",
           "please tell me the title of the document you want to rename.",
           "Please let me know which one.", "Please specify which one.",
           "Please confirm the date."]
    miss = ["Done. Please note the change.", "I updated it, pleased to help.",
            "Please share the document with her.", "Please give it a new name."]
    assert M.PLEASE is E.PLEASE_REQUEST  # one copy of the rule's clause (b)
    assert all(re.search(M.PLEASE, t, re.IGNORECASE) for t in hit)
    assert not any(re.search(M.PLEASE, t, re.IGNORECASE) for t in miss)


def test_edge_cases_read_as_the_plan_says():
    got = [E.turn_kind(R.strip_stop(text), None, not before)
           for text, before, _ in M.EDGE_CASES]
    assert got == [reader for _, _, reader in M.EDGE_CASES]  # rule v4 reads each as a reader


# -- the two variants of the start: --hint and --adapter -----------------------------------


def _messages():
    from tinytools import tasks

    return tasks.messages(wf.generate(0)["dev"][0])


def test_hint_absent_leaves_the_messages_alone():
    msgs = _messages()
    assert R.with_hint(msgs, None) is msgs


def test_hint_is_appended_once_to_the_system_turn():
    msgs = _messages()
    before = [dict(m) for m in msgs]
    got = R.with_hint(msgs, M.HINT)
    assert msgs == before  # the input is untouched
    assert got[0]["content"] == before[0]["content"] + "\n\n" + M.HINT
    assert got[0]["content"].count(M.HINT) == 1
    assert got[1:] == before[1:]  # the request is not
    assert "ask" not in M.HINT.lower()  # F5's asking is what K0 measures


def test_hint_in_the_rendered_prompt():
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(M.MODELS[True], local_files_only=True)
    except Exception:  # noqa: BLE001
        import pytest

        pytest.skip("the 0.5B tokenizer is not in the local cache")
    task = wf.generate(0)["dev"][0]
    plain = R.prompt_text(tok, task)
    from tinytools import tasks

    assert plain == tok.apply_chat_template(tasks.messages(task), tools=tasks.tool_list(task),
                                            tokenize=False, add_generation_prompt=True)
    hinted = R.prompt_text(tok, task, M.HINT)
    assert hinted.count(M.HINT) == 1
    assert hinted.replace("\n\n" + M.HINT, "", 1) == plain
    system = hinted.split("<|im_end|>")[0]
    assert system.index(M.HINT) < system.index("# Tools")  # in the system turn, before tools
    assert R.start(tok, task, 0).segments[0].ids == R.encode(tok, plain)


def test_capture_names_for_the_variants():
    m = M.MODELS[False]
    assert M.capture_name(m, False, "post9sft") == "k0-Qwen2.5-1.5B-Instruct-post9sft"
    assert M.capture_name(m, False, hint=True) == "k0-Qwen2.5-1.5B-Instruct-hint"
    assert M.capture_name(m, False, "post9sft", True) == "k0-Qwen2.5-1.5B-Instruct-post9sft-hint"
    assert M.capture_name(M.MODELS[True], True, hint=True) == \
        "k0-quick-Qwen2.5-0.5B-Instruct-hint"
    digest = next(iter(M.KNOWN_ADAPTERS))
    assert M.adapter_names(digest) == (
        "post9sft", f"post 9's SFT adapter, main real-seed1, sha256 {digest[:12]}")
    assert M.adapter_names("ab" * 32) == ("adapter-abababababab",
                                          "a LoRA adapter, sha256 abababababab")


def _adapter(path, base_model):
    import torch

    from tinytools.lora import save_adapter

    state = {"model.layers.0.self_attn.q_proj.A": torch.zeros(2, 4),
             "model.layers.0.self_attn.q_proj.B": torch.zeros(4, 2)}
    save_adapter(path, state, {"base_model": base_model, "rank": "2", "alpha": "4.0",
                               "arm": "real", "seed": "1"})
    return state


def test_adapter_for_another_model_is_refused(tmp_path):
    import pytest

    from tinytools import train as T

    path = tmp_path / "adapter.safetensors"
    state = _adapter(path, M.MODELS[False])
    meta, digest = M.check_adapter(path, M.MODELS[False])
    assert meta["base_model"] == M.MODELS[False] and digest == T.tensors_sha256(state)
    with pytest.raises(ValueError, match="trained on Qwen/Qwen2.5-1.5B-Instruct"):
        M.check_adapter(path, M.MODELS[True])


def test_run_k0_refuses_a_mismatched_adapter_before_loading(tmp_path):
    path = tmp_path / "adapter.safetensors"
    _adapter(path, M.MODELS[False])
    (tmp_path / "outputs").mkdir()
    assert M.run_k0(tmp_path, True, "cpu", adapter=path) == 2  # --quick is 0.5B
    assert not list((tmp_path / "outputs").iterdir())  # nothing written


def test_rollout_passes_the_hint_to_every_prompt():
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(M.MODELS[True], local_files_only=True)
    except Exception:  # noqa: BLE001
        import pytest

        pytest.skip("the 0.5B tokenizer is not in the local cache")
    items = wf.generate(0)["dev"][:2]
    end = tok.convert_tokens_to_ids("<|im_end|>")

    def sampler(rows, seeds):  # every turn a final message: one turn an episode
        return [R.encode(tok, "Done.") + [end] for _ in rows]
    for hint in (None, M.HINT):
        ro = R.rollout(tok, sampler, {end}, items, samples=2, seed=0, batch_size=4, hint=hint)
        assert [r.segments[0].ids for r in ro.runs] == \
            [R.encode(tok, R.prompt_text(tok, t, hint)) for t in items for _ in range(2)]


# -- T2b: --idkeyed and post 10's RL adapter ---------------------------------------------------

POST10_RL = (M.Path(__file__).resolve().parents[1] / "runs" / "2026-11-25-post10-seed1-2"
             / "outputs" / "grpo" / "A-rl-seed1" / "adapter.safetensors")


def test_capture_names_for_idkeyed():
    m = M.MODELS[False]
    assert M.capture_name(m, False, idkeyed=True) == "k0-Qwen2.5-1.5B-Instruct-idkeyed"
    assert M.capture_name("Qwen/Qwen2.5-1.5B", False, "post10rl", idkeyed=True) == \
        "k0-Qwen2.5-1.5B-post10rl-idkeyed"
    assert M.capture_name(M.MODELS[True], True, idkeyed=True) == \
        "k0-quick-Qwen2.5-0.5B-Instruct-idkeyed"
    digest = "fc9937b3e22300a2cf34a08f04084f2e707158937a8f64c132177bcb9db54c20"
    assert M.adapter_names(digest)[0] == "post10rl"


def test_is_post10():
    assert M.is_post10({"kind": "grpo", "start_tensor_digest": "ab"})
    assert not M.is_post10({"kind": "grpo"})
    assert not M.is_post10({"arm": "real", "base_model": "x"})


def test_post10_problems_name_each_mismatch():
    meta = {"start_tensor_digest": "s1"}
    rec = {"adapter_sha256": "d1", "start_tensor_digest": "s1"}
    assert M.post10_problems(meta, "d1", rec, "s1") == []
    assert len(M.post10_problems(meta, "d2", rec, "s1")) == 1
    assert len(M.post10_problems(meta, "d1", rec, "s2")) == 2


def test_post10_adapter_passes_check_and_is_refused_on_quick(tmp_path):
    import pytest

    if not POST10_RL.exists() or POST10_RL.stat().st_size < 1_000_000:
        pytest.skip("post 10's A-rl seed 1 adapter is not on disk")
    meta, digest = M.check_adapter(POST10_RL, M.MODELS[False])  # not the run's model: allowed
    assert M.is_post10(meta) and meta["base_model"] == "Qwen/Qwen2.5-1.5B"
    assert digest == "fc9937b3e22300a2cf34a08f04084f2e707158937a8f64c132177bcb9db54c20"
    rec = json.loads((POST10_RL.parent / "run.json").read_text())
    assert rec["adapter_sha256"] == digest and rec["start"] == "A"
    assert meta["start_tensor_digest"] == rec["start_tensor_digest"]
    (tmp_path / "outputs").mkdir()
    assert M.run_k0(tmp_path, True, "cpu", adapter=POST10_RL, idkeyed=True) == 2
    assert not list((tmp_path / "outputs").iterdir())


def test_post10_start_is_base_plus_base_arm_sft():
    from tinytools.rlstart import start_for

    root = M.Path(__file__).resolve().parents[1]
    s = start_for(root, "A", 1)
    assert s.base_model == "Qwen/Qwen2.5-1.5B" and s.tokenizer == M.MODELS[False]
    assert s.tensor_digest.startswith("fa60eae8c9bcf2b1")
    assert "2026-11-23-base-2" in str(s.adapter)


def test_use_rows_count_each_kind():
    from tinytools import idtasks as IT

    t = {"kind": "F2", "state_tool": "update_contact",
         "chain": ["search_contacts", "update_contact"], "hidden": {"id": "c_0001"}}
    search = E.Turn(0, "", [{"name": "search_contacts", "arguments": {"query": "A"}}],
                    E.CALL, results=[{"contacts": [{"id": "c_0001"}, {"id": "c_0002"}]}])

    def act(i):
        return E.Turn(1, "", [{"name": "update_contact", "arguments": {"id": i, "team": "X"}}],
                      E.CALL, results=[{}])
    episodes_ = [[search, act("c_0001")], [search, act("c_0002")], [act("c_0001")],
                 [search], [search, act("")]]
    rows = M.use_rows([t] * 5, episodes_)
    assert rows == [["F2", 5, "80.0%", 1, 1, 1, 1, 1]]
    assert IT.ACT_USES == (IT.SHOWN_RIGHT, IT.SHOWN_WRONG, IT.INVENTED, IT.NO_ID, IT.NO_ACT)


def test_where_never_folds_a_long_capture_name(capsys):
    from tinytools.report import WIDTH

    class Rep:
        lines: list = []

        def note(self, text):
            self.lines.append("  " + text)
    for name in ("k0-Qwen2.5-1.5B-Instruct-replies-to-label.jsonl",
                 "k0-quick-Qwen2.5-0.5B-Instruct-idkeyed-replies-to-label.jsonl",
                 "k0-quick-Qwen2.5-0.5B-Instruct-idkeyed-searcherr-replies-to-label.jsonl"):
        r = Rep()
        r.lines = []
        M._where(r, name)
        assert all(len(x) <= WIDTH for x in r.lines)
        assert name in "".join(x.strip() for x in r.lines).replace("in outputs/", "")
    r = Rep()
    r.lines = []
    M._where(r, "k0-Qwen2.5-1.5B-Instruct-replies-to-label.jsonl")  # K0's: one line, as before
    assert r.lines == ["    in outputs/k0-Qwen2.5-1.5B-Instruct-replies-to-label.jsonl"]


def test_build_failures_and_oracle_uses():
    from tinytools import idtasks as IT

    class Ok:
        ok = True

        def over(self):
            return []

    class Bad(Ok):
        ok = False

        def over(self):
            return [("no look-up", "test", "F2", 12.0)]
    good = Counter({(True, IT.SHOWN_RIGHT): 3})
    assert M.build_failures(Ok(), Ok(), good, 3) == []
    assert len(M.build_failures(Bad(), Bad(), good, 3)) == 2
    assert "F2 12.0%" in M.build_failures(Ok(), Bad(), good, 3)[0]
    assert M.build_failures(Ok(), Ok(), Counter({(False, IT.INVENTED): 3}), 3)
    items = [IT.convert(t) for t in IT.select(wf.generate(0)["dev"], 1)]
    assert M.oracle_uses(items) == Counter({(True, IT.SHOWN_RIGHT): len(items)})


def test_run_k0_idkeyed_fails_fast_before_loading(tmp_path, monkeypatch):
    from tinytools import idtasks as IT

    def bad(records):
        return IT.IdChecks(len(records), 1, len(records), 248, 0, 0)
    monkeypatch.setattr(IT, "id_checks", bad)
    monkeypatch.setattr(IT, "generator_checks", lambda splits: None)

    class Gen:
        ok, chains = True, []

        def over(self):
            return []
    monkeypatch.setattr(IT, "generator_checks", lambda splits: Gen())

    def no_model(*a, **k):
        raise AssertionError("a model was loaded")
    import tinytools.bfcl as bfcl

    monkeypatch.setattr(bfcl, "load_model", no_model)
    (tmp_path / "outputs").mkdir()
    assert M.run_k0(tmp_path, True, "cpu", per_family=1, idkeyed=True) == 2
    assert not list((tmp_path / "outputs").iterdir())


def test_capture_names_for_search_errors():
    m = M.MODELS[False]
    assert M.capture_name(m, False, idkeyed=True, id_errors="search") == \
        "k0-Qwen2.5-1.5B-Instruct-idkeyed-searcherr"
    assert M.capture_name(m, False, idkeyed=True, id_errors="plain") == \
        M.capture_name(m, False, idkeyed=True) == "k0-Qwen2.5-1.5B-Instruct-idkeyed"


def test_id_errors_needs_idkeyed_and_a_known_mode(tmp_path):
    (tmp_path / "outputs").mkdir()
    assert M.run_k0(tmp_path, True, "cpu", id_errors="search") == 2
    assert M.run_k0(tmp_path, True, "cpu", idkeyed=True, id_errors="loud") == 2
    assert not list((tmp_path / "outputs").iterdir())


def test_cli_id_errors_flag():
    from tinytools import cli

    p = cli.build_parser()
    a = p.parse_args(["milestone11", "--k0", "--idkeyed", "--id-errors", "search"])
    assert a.id_errors == "search"
    assert p.parse_args(["milestone11", "--k0", "--idkeyed"]).id_errors == "plain"
