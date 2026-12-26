import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_gifmcts_and_worldcoder_mock_end_to_end(tmp_path):
    for method in ("gifmcts", "worldcoder"):
        out = tmp_path / method
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "search_py_baseline.py"),
            "--method",
            method,
            "--backend",
            "fake",
            "--env",
            "game:pong",
            "--budget-state",
            "4",
            "--budget-outcome",
            "3",
            "--out",
            str(out),
        ]
        subprocess.run(cmd, check=True, cwd=str(ROOT))
        rec_path = out / "envs" / "game__pong__s0.json"
        assert rec_path.exists()
        rec = json.loads(rec_path.read_text())
        assert rec["search_method"] == method
        assert rec["search_meta"]["calls_state"] == 4
        assert rec["search_meta"]["calls_outcome"] == 3
        assert rec["final"] is not None
        assert "hard_all_match" in rec["final"]
        assert (out / "report.md").exists()
