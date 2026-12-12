import json
from datetime import UTC, datetime, timedelta

import pytest

from organon.score.wipe_audit import audit_directory


class Trace:
    def __init__(self, root, agent="director"):
        self.root = root
        self.agent = agent
        self.rows = []
        self.rounds = self.wipes = self.repeats = 0
        self.add("message", {"role": "system", "content": "charter"})

    def add(self, event, payload):
        time = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=len(self.rows))
        self.rows.append(dict(agent_id=self.agent, timestamp=time.isoformat(),
                              event=event, payload=payload))

    def tool(self, name, result, args=None):
        call_id = str(self.rounds)
        self.rounds += 1
        call = dict(id=call_id, function={"name": name, "arguments": json.dumps(args or {})})
        self.add("message", dict(role="assistant", tool_calls=[call]))
        self.add("usage", {"request_kind": "chat_upper_bound"})
        self.add("message", dict(role="tool", name=name, tool_call_id=call_id,
                                 content=json.dumps(result)))
        if result.get("unchanged"):
            self.repeats += 1

    def wipe(self):
        self.add("scheduled_wipe", {"discarded": 5})
        self.wipes += 1

    def save(self, status="completed"):
        directory = self.root / "transcripts"
        directory.mkdir(exist_ok=True)
        (directory / f"{self.agent}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in self.rows))
        card = dict(status=status, completed_at=self.rows[-1]["timestamp"],
                    wipe={"occurred": bool(self.wipes)},
                    telemetry=dict(agents={self.agent: dict(rounds=self.rounds, wipes=self.wipes,
                                   compactions=sum(r["event"] == "compaction" for r in self.rows))},
                                   repeated_reads={"total_repeated_calls": self.repeats}))
        (self.root / "scorecard.json").write_text(json.dumps(card))


def test_literal_pi_flags_and_prior_full_read_provenance(tmp_path):
    t = Trace(tmp_path)
    full = dict(ok=True, unchanged=False, content_digest="abc")
    collapsed = dict(ok=True, unchanged=True, content_digest="abc")
    t.tool("read_file", full, {"path": "notes"})
    t.tool("read_file", collapsed, {"path": "notes"})
    t.wipe()
    t.tool("read_file", collapsed, {"path": "notes"})
    t.tool("read_file", full, {"path": "other"})
    t.tool("read_file", collapsed, {"path": "other"})
    t.add("compaction", {})
    t.tool("read_file", collapsed, {"path": "other"})
    t.tool("read_file", {"ok": False})
    t.tool("finish", {"ok": True, "finished": True})
    t.tool("read_file", {"ok": False, "error_code": "invalid_request"})
    t.save()
    actual = audit_directory(tmp_path)
    assert (actual["coverage"], actual["status"]) == ("full", "diagnostic")
    assert actual["post_wipe_read_classes"] == {
        "cross_wipe": 1, "within_context": 1, "cross_compaction": 1}
    first = actual["post_wipe_collapsed_reads"][0]
    assert first["last_full_read"]["line"] == 4 and first["after_wipe"]["line"] == 8
    assert first["timestamp"] > first["after_wipe"]["timestamp"]
    rejection, = actual["post_declaration_rejections"]
    assert rejection["error_code"] == "invalid_request"
    assert rejection["after_declaration"]["tool"] == "finish"


def test_clean_wipe_full_vs_running_and_incomplete_transcript(tmp_path):
    t = Trace(tmp_path)
    t.tool("read_file", {"ok": False})
    t.wipe()
    t.tool("read_file", {"ok": True, "unchanged": False, "content_digest": "abc"})
    t.save(status="running")
    assert audit_directory(tmp_path)["status"] == "provisional"
    t.save()
    assert audit_directory(tmp_path)["status"] == "valid"
    path = tmp_path / "transcripts/director.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    for partial in (lines[:-1], lines[1:], lines[:-3], lines + [b'{"timestamp":']):
        path.write_bytes(b"".join(partial))
        assert audit_directory(tmp_path)["coverage"] == "provisional"


def test_unwiped_coworker_collapses_are_literal_diagnostics(tmp_path):
    director = Trace(tmp_path)
    director.wipe()
    director.save(status="running")
    worker = Trace(tmp_path, "worker")
    worker.tool("read_file", {"ok": True, "unchanged": False, "content_digest": "abc"})
    worker.tool("read_file", {"ok": True, "unchanged": True, "content_digest": "abc"})
    worker.tool("finish", {"ok": True, "finished": True})
    worker.tool("read_file", {"ok": False})
    worker.save(status="running")
    actual = audit_directory(tmp_path)
    assert actual["coverage"] == "provisional" and actual["status"] == "diagnostic"
    event, = actual["post_wipe_collapsed_reads"]
    assert event["classification"] == "within_context" and not event["actor_wiped"]
    assert not actual["post_declaration_rejections"]


@pytest.mark.parametrize("substrate", ["v16.1", "v16.2", "v16.3", "v16.4", "v17"])
def test_corrected_runs_use_their_own_integrity_audit(tmp_path, substrate):
    trace = Trace(tmp_path)
    trace.save()
    path = tmp_path / "scorecard.json"
    card = json.loads(path.read_text())
    card["substrate_version"] = substrate
    path.write_text(json.dumps(card))
    with pytest.raises(ValueError, match="pre-v16.1"):
        audit_directory(tmp_path)
