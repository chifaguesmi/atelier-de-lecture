import csv
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "annotation_tools.py"


def _run(tmp_path, *args):
    import os
    env = {**os.environ, "DATA_DIR": str(tmp_path)}
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env)


def _setup(tmp_path, rows):
    d = tmp_path / "evaluation"
    d.mkdir(parents=True)
    ds = {"name": "t", "questions": [{"id": "q1", "question": "a?", "type": "single", "relevant_paper_ids": ["1"]},
                                     {"id": "q2", "question": "b?", "type": "single", "relevant_paper_ids": []}], "pairs": []}
    (d / "t.json").write_text(json.dumps(ds))
    with (d / "t_pairs_to_annotate.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["paper_a", "paper_b", "title_a", "title_b", "via", "annotator1", "annotator2", "final", "note"])
        w.writerows(rows)
    return d


def test_merge_agreement_and_kappa(tmp_path):
    d = _setup(tmp_path, [["1", "2", "", "", "", "convergent", "convergent", "", ""],
                          ["1", "3", "", "", "", "contradictory", "unrelated", "contradictory", "arbitré"]])
    r = _run(tmp_path, "merge", "--name", "t")
    assert r.returncode == 0, r.stdout + r.stderr
    pairs = json.loads((d / "t.json").read_text())["pairs"]
    assert [p["final"] for p in pairs] == ["CONVERGENT", "CONTRADICTORY"]
    assert "kappa" in r.stdout


def test_merge_refuses_unresolved_disagreement(tmp_path):
    d = _setup(tmp_path, [["1", "2", "", "", "", "contradictory", "unrelated", "", ""]])
    r = _run(tmp_path, "merge", "--name", "t")
    assert r.returncode == 1 and "désaccord" in r.stdout
    assert json.loads((d / "t.json").read_text())["pairs"] == []


def test_validate_refuses_question_without_relevant_papers(tmp_path):
    d = _setup(tmp_path, [])
    r = _run(tmp_path, "validate", "--name", "t", "--ids", "q1,q2")
    qs = {q["id"]: q["annotation_status"] for q in json.loads((d / "t.json").read_text())["questions"]}
    assert qs == {"q1": "human_validated", "q2": "draft"} and "refusé" in r.stdout
