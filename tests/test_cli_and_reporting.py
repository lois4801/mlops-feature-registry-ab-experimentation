import json


from mlops_feature_registry_ab_experimentation.cli import main, run_lifecycle, to_markdown


def test_cli_reports_are_deterministic(tmp_path):
    j1, j2 = tmp_path / "a.json", tmp_path / "b.json"
    md = tmp_path / "r.md"
    card = tmp_path / "card.md"
    assert main(["--json-out", str(j1), "--markdown-out", str(md), "--model-card-out", str(card)]) == 0
    assert main(["--json-out", str(j2)]) == 0
    assert j1.read_text() == j2.read_text()
    report = json.loads(j1.read_text())
    assert report["model_registry"]["production_after_rollback"] == 2
    assert report["ab_experimentation"]["srm_skewed"]["mismatch"] is True
    assert "CUPED" in md.read_text() and "Model Card" in card.read_text()
    assert "Feature Store" in to_markdown(run_lifecycle())
