"""The trust layer and the audit product: known answers and broken inputs."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from afml import audit, models, questions, recall, register, schema, trials

# ------------------------------------------------------------------ trial ledger


@pytest.fixture
def ledger(tmp_path):
    return trials.TrialLedger(tmp_path / "trials.jsonl")


def test_ledger_chains_entries_and_counts_trials_per_claim(ledger):
    a = ledger.record("c1", "exp", metric="sharpe", value=0.1, n_trials=2)
    b = ledger.record("c1", "exp", metric="sharpe", value=0.2, n_trials=3)
    c = ledger.record("c2", "exp", metric="pbo", value=0.4)
    assert a["prev"] == trials.GENESIS and b["prev"] == a["hash"] and c["prev"] == b["hash"]
    assert trials.TrialLedger.verify(ledger.path) == []
    assert ledger.trial_sharpes("c1") == [0.1, 0.2]
    assert ledger.count("c1") == 3 and ledger.count("c3") == 0


def test_ledger_catches_editing_reordering_and_unknown_metric(ledger):
    ledger.record("c1", "exp", metric="sharpe", value=0.1)
    ledger.record("c1", "exp", metric="sharpe", value=0.2)
    rows = [json.loads(x) for x in ledger.path.read_text().splitlines()]
    rows[0]["value"] = 9.9  # tamper with the first entry
    tampered = ledger.path.with_suffix(".bad")
    tampered.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    bad = trials.TrialLedger.verify(tampered)
    assert any("hash does not match" in m for m in bad)
    with pytest.raises(ValueError, match="metric must be"):
        ledger.record("c1", "exp", metric="profit", value=1.0)
    with pytest.raises(ValueError, match="claim and experiment"):
        ledger.record("", "exp", metric="sharpe", value=1.0)


def test_ledger_catches_a_deleted_line_via_prev_hash(ledger):
    ledger.record("c1", "exp", metric="sharpe", value=0.1)
    ledger.record("c1", "exp", metric="sharpe", value=0.2)
    lines = ledger.path.read_text().splitlines()
    ledger.path.write_text(lines[1] + "\n")  # drop the first entry
    bad = trials.TrialLedger.verify(ledger.path)
    assert any("prev hash" in m for m in bad)


def test_environment_records_versions():
    env = trials.environment()
    assert set(env) == {"python", "numpy", "pandas", "scipy"}


# ------------------------------------------------------------------ experiment contract


def _write_notebook(tmp_path, text, name="03x_test.py"):
    p = tmp_path / name
    p.write_text(text)
    return p


GOOD_NOTEBOOK = """# # 03x · A test
# ## 1 · Introduction
# ## 2 · Background
# ## 3 · Hypotheses and research questions
# ## 4 · Method
# ### 🧭 Predict first
# ## 5 · Findings on one month
# placebo check: shuffled returns
# ## 6 · Findings beyond one month
# ## 7 · Future research and exercises
# tests research/claims.yml#c1
"""


def test_check_notebook_accepts_the_repo_shape_and_names_what_is_missing(tmp_path):
    good = _write_notebook(tmp_path, GOOD_NOTEBOOK)
    assert schema.check_notebook(good) == []
    missing = _write_notebook(tmp_path, GOOD_NOTEBOOK.replace("Predict first", "Results")
                              .replace("placebo", "check").replace("shuffled", "checked")
                              .replace("claims.yml", "notes"),
                              "04x_test.py")
    bad = " ".join(schema.check_notebook(missing))
    assert "Predict first" in bad and "placebo" in bad and "claims.yml" in bad
    no_hyp = _write_notebook(tmp_path, GOOD_NOTEBOOK.replace("Hypotheses", "Questions"),
                             "05x_test.py")
    assert "hypotheses" in " ".join(schema.check_notebook(no_hyp))


def test_check_claims_rejects_missing_rule_and_verdict_without_finding():
    base = {"id": "c1", "chapter": "03", "source": "s", "claim": "x", "quote": "q",
            "status": "established", "test": "rule", "experiment": "03x_test", "verdict": "not run"}
    assert schema.check_claims([base]) == []
    assert "decision rule" in " ".join(schema.check_claims([base | {"test": " "}]))
    assert "needs a finding" in " ".join(
        schema.check_claims([base | {"verdict": "supported"}]))
    assert "has a finding but no verdict" in " ".join(
        schema.check_claims([base | {"finding": "x"}]))
    assert "missing" in " ".join(schema.check_claims([{"id": "c1"}]))


def test_check_trials_rejects_a_trial_for_a_claim_not_in_claims_yml(tmp_path):
    path = tmp_path / "trials.jsonl"
    led = trials.TrialLedger(path)
    led.record("ch03-cusum-triple-barrier-wins", "03x_bars_and_labels", metric="sharpe", value=0.1)
    assert schema.check_trials(path) == []
    led.record("not-a-real-claim", "03x", metric="sharpe", value=0.1)
    assert any("not in claims.yml" in m for m in schema.check_trials(path))


def test_repo_itself_passes_the_contract():
    # This is the gate CI runs: existing notebooks and claims must keep the contract.
    assert schema.check_repo() == []


# ------------------------------------------------------------------ data register


def test_register_resolves_loaders_artefacts_notebooks_and_claims():
    datasets = register.load()
    data = yaml.safe_load((register.ROOT / "research" / "claims.yml").read_text())
    claims = {c["id"] for c in data}
    assert register.verify(datasets, claims=claims) == []
    broken = datasets + [{"id": "x", "title": "x", "source": "x", "url": "http://x",
                          "terms": "x", "loader": "afml.nope.missing", "artefacts": ["no/such.csv"],
                          "notebooks": ["99_missing"], "claims": ["nope"]}]
    bad = " ".join(register.verify(broken, claims=claims))
    for needle in ("does not resolve", "not found", "claim nope"):
        assert needle in bad


def test_register_render_has_table_mermaid_and_fingerprints():
    md = register.render(register.load(), fingerprints=True)
    assert "| **doge-usdt-2022-10**" in md and "```mermaid" in md
    assert "SHA-256" in md and "research/panel.csv" in md
    assert register.fingerprint(register.ROOT / "research" / "panel.csv") != \
        register.fingerprint(register.ROOT / "research" / "claims.yml")


# ------------------------------------------------------------------ model hub


def test_registry_pins_full_commit_shas_and_rejects_bad_pins():
    assert models.verify_registry() == []
    bad = models.verify_registry({"x": models.ModelSpec("wrong", "no-slash", "abc", "lib",
                                                       "maybe", "01")})
    text = " ".join(bad)
    for needle in ("spec name", "not a full commit SHA", "owner/name", "status must be"):
        assert needle in text
    assert models.pinned_kwargs("chronos-2")["revision"] == \
        models.REGISTRY["chronos-2"].revision


def test_forecast_uses_injected_loader_and_records_provenance():
    def fake(spec):
        def run(context, horizon, quantiles):
            return {q: [float(np.mean(context))] * horizon for q in quantiles}
        return run

    out = models.forecast("chronos-2", [1.0, 2.0, 3.0], horizon=4, loader=fake)
    assert set(out) == {"forecast", "provenance"}
    assert out["forecast"][0.5] == [2.0] * 4
    assert out["provenance"]["revision"] == models.REGISTRY["chronos-2"].revision
    assert models.forecast("timesfm-3.0", [1.0], 2, loader=fake)["provenance"]["status"] == "pinned"


def test_forecast_says_plainly_when_the_adapter_is_not_wired():
    with pytest.raises(NotImplementedError, match="adapter for 'timesfm'"):
        models.forecast("timesfm-3.0", [1.0, 2.0], horizon=2)
    with pytest.raises(KeyError, match="unknown model"):
        models.provenance("nope")


# ------------------------------------------------------------------ recall and question bank


def test_recall_finds_the_claim_behind_a_question():
    hits = recall.search("CUSUM triple barrier after costs", k=3)
    assert any(h["ref"] == "claims.yml#ch03-cusum-triple-barrier-wins" for h in hits)
    assert recall.search("", k=3) == []
    assert all(isinstance(h["score"], float) for h in hits)


def test_settled_returns_existing_claims_and_drops_unrelated():
    found = recall.settled("overlap in momentum t-statistics inflates apparent significance")
    assert any("ch04-overlap-inflates-momentum" in h["ref"] for h in found)
    assert recall.settled("zzzz qqqq") == []


def test_question_bank_is_well_formed_and_scored_honestly():
    bank = questions.load()
    assert questions.check_bank(bank) == []
    metrics = questions.evaluate(bank, k=3)
    assert metrics["n"] == len(bank) >= 10
    assert 0.0 <= metrics["source_recall_at_k"] <= 1.0
    assert 0.0 <= metrics["mrr"] <= 1.0
    # the bank must be able to fail: a wrong source makes a question fail
    broken = [dict(bank[0], source="docs/does-not-exist.md")]
    assert questions.check_bank(broken) != []


def test_question_bank_can_fail_on_a_wrong_expected_source():
    bank = questions.load()
    fake = [bank[0] | {"source": "docs/does-not-exist.md", "contains": "zzzz"}]
    metrics = questions.evaluate(fake, k=3)
    assert metrics["source_recall_at_k"] == 0.0 and metrics["answer_in_top_k"] == 0.0


# ------------------------------------------------------------------ the audit product


def test_noise_best_of_many_is_rejected_by_dsr_and_a_real_edge_passes():
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(0, 1, (2000, 100)))
    sharpes = noise.apply(audit.__dict__.get("pd", pd).get_dummies if False else
                          (lambda c: c.mean() / c.std(ddof=1)))
    best = noise[sharpes.idxmax()]
    looked = audit.audit_returns(best, n_trials=100)
    assert audit.audit_returns(best).psr > 0.95  # PSR alone is fooled
    assert looked.verdict == "fail" and looked.dsr < 0.95
    edge = pd.Series(rng.normal(0.25, 1, 2000))
    passed = audit.audit_returns(edge, n_trials=10)
    assert passed.verdict == "pass" and passed.dsr > 0.95


def test_trial_sharpes_and_count_agree_and_autocorr_changes_the_answer():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.08, 1, 1500))
    by_list = audit.audit_returns(r, trial_sharpes=[0.01, 0.02, 0.03, 0.04])
    by_count = audit.audit_returns(r, n_trials=4, sr_std=float(np.std(
        [0.01, 0.02, 0.03, 0.04], ddof=1)))
    assert by_list.dsr == pytest.approx(by_count.dsr)
    assert by_list.trials == 4 and by_list.trial_sharpe_std > 0
    assert audit.audit_returns(r, n_trials=4).dsr < by_list.dsr


def test_pbo_is_half_on_noise_and_a_stable_edge_beats_it():
    rng = np.random.default_rng(4)
    noise = pd.DataFrame(rng.normal(size=(600, 20)))
    assert audit.audit_returns(noise.iloc[:, 0], n_trials=20,
                               trials_matrix=noise).pbo == pytest.approx(0.5, abs=0.15)
    edge = pd.DataFrame(rng.normal(size=(600, 20)))
    edge[edge.columns[0]] += 0.3
    assert audit.audit_returns(edge.iloc[:, 0], n_trials=20,
                               trials_matrix=edge).pbo < 0.2


def test_audit_refuses_bad_inputs():
    with pytest.raises(ValueError, match="at least 10"):
        audit.audit_returns([0.1, 0.2], n_trials=5)
    with pytest.raises(ValueError, match="at least 2"):
        audit.audit_returns(np.random.default_rng(0).normal(size=100), n_trials=1)


def test_reports_are_standalone_and_carry_references_and_caveats():
    r = pd.Series(np.random.default_rng(5).normal(0.15, 1, 1000))
    result = audit.audit_returns(r, n_trials=5)
    md = audit.report_markdown(result, title="Demo", meta={"returns file": "demo.csv"})
    assert "Verdict:" in md and "SSRN 2460551" in md and "not investment advice" in md
    assert "demo.csv" in md and "| PSR |" in md
    html = audit.report_html(md, "Demo")
    assert html.startswith("<!doctype html>") and "background:transparent" in html
    assert "<table>" in html and "Demo" in html


def test_audit_cli_writes_reports_and_sets_exit_code(tmp_path):
    import sys

    from afml import __main__ as cli

    rng = np.random.default_rng(6)
    csv = tmp_path / "r.csv"
    pd.DataFrame({"ret": rng.normal(0.3, 1, 1200)}).to_csv(csv, index=False)
    out, page = tmp_path / "a.md", tmp_path / "a.html"
    code = cli.main(["audit", "--returns", str(csv), "--trials", "10",
                    "--out", str(out), "--html", str(page), "--title", "CLI audit"])
    assert code == 0 and out.exists() and page.exists()
    assert "CLI audit" in out.read_text()
    noise = tmp_path / "n.csv"
    pd.DataFrame({"ret": rng.normal(0, 1, 1200)}).to_csv(noise, index=False)
    assert cli.main(["audit", "--returns", str(noise), "--trials", "500",
                     "--out", str(tmp_path / "n.md")]) == 1
    assert cli.main(["audit", "--returns", str(csv), "--column", "nope",
                     "--out", str(tmp_path / "x.md")]) == 2
    del sys


# ------------------------------------------------------------------ foundries and docs


def test_every_foundry_stage_names_existing_scripts_and_skills():
    root = schema.ROOT
    doc = yaml.safe_load((root / "research" / "foundries.yml").read_text())
    assert len(doc["foundries"]) == 2
    for f in doc["foundries"]:
        assert f["id"] and f["title"]
        for s in f["stages"]:
            for k in ("id", "role", "uses", "produces", "gate"):
                assert s.get(k), f"{f['id']}/{s.get('id')}: missing {k}"
            for use in s["uses"]:
                assert (root / use).exists(), f"{f['id']}/{s['id']}: {use} does not exist"


def test_product_docs_exist_and_link_the_measured_commands():
    root = schema.ROOT
    for name in ("product.md", "trust-layer.md", "foundry.md", "models.md", "data-register.md"):
        assert (root / "docs" / name).exists(), name
    product = (root / "docs" / "product.md").read_text()
    assert "afml audit" in product and "Not built yet" in product
    register_md = (root / "docs" / "data-register.md").read_text()
    assert "Generated by" in register_md and "doge-usdt-2022-10" in register_md
    models_md = (root / "docs" / "models.md").read_text()
    for name in models.REGISTRY:
        assert f"`{name}`" in models_md
