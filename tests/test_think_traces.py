import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import collect_think_traces as ct  # noqa: E402
import train_py_sft as sft  # noqa: E402


def test_split_trace_requires_closed_think():
    reasoning, closed = ct._split_trace("x moves right by 1\n</think>\n\n```python\nclass StateModel: ...\n```")
    assert closed and reasoning == "x moves right by 1"
    assert ct._split_trace("still thinking without close") == ("", False)


def test_hint_message_names_phase_class():
    task = {"phase": "B", "ref_state_code": "S", "plan": {"ref_outcome_code": "class OutcomeModel: pass"}}
    msg = ct._hint_message(task)
    assert "OutcomeModel" in msg and "class OutcomeModel: pass" in msg
    assert any(w in msg.lower() for w in ct.HINT_LEAK_WORDS)


class _Tok:
    """Minimal Qwen-style chat template: thinking prompts open `<think>`, non-thinking add an empty block."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
        out = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages if m["role"] != "assistant")
        out += "<assistant>"
        out += "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        if messages[-1]["role"] == "assistant":
            content = messages[-1]["content"]
            if enable_thinking and content.startswith("<think>\n"):
                content = content[len("<think>\n") :]
            out += content + "</assistant>"
        return out

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode())}


def test_encode_thinking_targets_include_reasoning():
    msgs = [
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "<think>\nR\n</think>\n\n```python\nX\n```"},
    ]
    enc = sft.encode(_Tok(), msgs, 10_000, thinking=True)
    answer = bytes(enc["input_ids"][-enc["n_ans"] :]).decode()
    assert answer.startswith("R\n</think>") and answer.endswith("</assistant>")
    plain = sft.encode(_Tok(), [msgs[0], {"role": "assistant", "content": "```python\nX\n```"}], 10_000)
    assert bytes(plain["input_ids"][-plain["n_ans"] :]).decode().startswith("```python")


def test_load_hint_bank_groups_real_programs_by_spec_and_phase(tmp_path):
    import json

    def row(wid, phase, code):
        return json.dumps({"world_id": wid, "phase": phase, "messages": [{"role": "assistant", "content": f"```python\n{code}\n```"}]})

    p = tmp_path / "bank.jsonl"
    p.write_text("\n".join([
        row("real:minigrid:MiniGrid-Unlock-v0#3", "A", "x = 1"),
        row("real:minigrid:MiniGrid-Unlock-v0@s7#4", "A", "x = 1"),
        row("real:minigrid:MiniGrid-Unlock-v0#5", "B", "y = 2"),
        row("proc:grid#1", "A", "z = 3"),
    ]))
    bank = ct.load_hint_bank(p)
    assert bank == {("minigrid:MiniGrid-Unlock-v0", "A"): ["x = 1"], ("minigrid:MiniGrid-Unlock-v0", "B"): ["y = 2"]}


def test_bank_hint_returns_first_exact_program(monkeypatch):
    monkeypatch.setattr(ct, "_score", lambda task, text, trunc, cpf: {"exact": "good" in text})
    bank = {("s", "A"): ["bad = 0", "good = 1", "good = 2"]}
    assert ct._bank_hint({"_spec": "s", "phase": "A"}, bank, False) == "good = 1"
    assert ct._bank_hint({"_spec": "other", "phase": "A"}, bank, False) is None


def test_coldstart_outcome_scoring_passes_missing_state_code_as_none(monkeypatch):
    seen = {}
    monkeypatch.setattr(ct.tg, "score_outcome_candidate", lambda state, *a, **k: seen.setdefault("state", state) or {})
    ct._score({"phase": "B", "ref_state_code": None, "fit": [], "kind": "disc", "scales": None, "fresh": []}, "t", False, False)
    assert seen["state"] is None


def test_build_think_sft_mix_upsamples_traces(tmp_path):
    import json
    import subprocess

    base = tmp_path / "base.jsonl"
    tr = tmp_path / "tr.jsonl"
    base.write_text("\n".join(json.dumps({"messages": [], "i": i}) for i in range(5)) + "\n")
    tr.write_text(json.dumps({"messages": [], "thinking": True}) + "\n")
    out = tmp_path / "out.jsonl"
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_think_sft_mix.py"
    subprocess.run([sys.executable, str(script), "--base", str(base), "--traces", str(tr), "--out", str(out), "--repeat", "3"], check=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 8 and sum(bool(r.get("thinking")) for r in rows) == 3
