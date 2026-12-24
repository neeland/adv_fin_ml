"""A pinned model hub for time-series foundation models (AFML ch. 17-19, frontier).

Borrowed from Benchling's Model Hub: domain models run from one interface, each pinned to an exact
Hugging Face revision so a forecast is reproducible months later, and every forecast can record the
model, revision and licence it came from. The models here are *baselines to beat after costs*, not
endorsed alpha: the repo's honest verdicts stand unless a model survives purged CV and fees.

Only the Chronos-2 family has an adapter wired (``chronos-forecasting``); the others are registered
and pinned, with an adapter listed as planned. ``forecast`` stays offline-testable by injecting a
loader function, so tests never download weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelSpec:
    """One pinned model. ``revision`` is the full commit SHA on the Hugging Face Hub."""

    name: str
    repo: str
    revision: str
    library: str
    status: str  # "adapter" = callable today, "pinned" = registered, adapter planned
    chapters: str
    licence: str = "see repo card"
    note: str = ""


# Revisions read from https://huggingface.co/api/models/<repo> on 2026-12-27.
REGISTRY: dict[str, ModelSpec] = {
    m.name: m for m in [
        ModelSpec("chronos-2", "amazon/chronos-2",
                  "915ec4364a8c2ad819c5cbfaf17fb092943969b0", "chronos-forecasting", "adapter",
                  "17-19", note="Chronos-2, 120M-family zero-shot forecaster (Amazon)."),
        ModelSpec("chronos-2-small", "autogluon/chronos-2-small",
                  "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a", "chronos-forecasting", "adapter",
                  "17-19", note="Smaller Chronos-2 for local smoke runs."),
        ModelSpec("timesfm-2.5", "google/timesfm-2.5-200m-pytorch",
                  "1d952420fba87f3c6dee4f240de0f1a0fbc790e3", "timesfm", "pinned", "17-19",
                  note="200M decoder, zero-shot."),
        ModelSpec("timesfm-3.0", "google/timesfm-3.0-pytorch",
                  "297aa8f81ab7e152fa70c00de64e2da596d50572", "timesfm", "pinned", "17-19",
                  note="Latest TimesFM generation."),
        ModelSpec("toto-2", "Datadog/Toto-2.0-313m",
                  "a7bab288f5e95f8606f8306f86659357e1c001ef", "pytorch", "pinned", "17-19",
                  note="Toto-2 observability forecaster."),
        ModelSpec("moirai-2", "Salesforce/moirai-2.0-R-small",
                  "30f43ff08c8494f4943ae1521e9d4e94a0fbb389", "pytorch", "pinned", "17-19",
                  note="Moirai 2.0 small, universal forecaster."),
        ModelSpec("kronos-base", "NeoQuasar/Kronos-base",
                  "2b554741eca47781b64468546e77fef3e85130e6", "kronos", "pinned", "17-19",
                  note="K-line foundation model (financial candlesticks)."),
        ModelSpec("kronos-small", "NeoQuasar/Kronos-small",
                  "901c26c1332695a2a8f243eb2f37243a37bea320", "kronos", "pinned", "17-19",
                  note="Small K-line model for local runs."),
    ]
}


def provenance(name: str) -> dict:
    """Everything a forecast must record: repo, revision, library, status, chapters."""
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(REGISTRY)}")
    return asdict(REGISTRY[name])


def verify_registry(registry: dict[str, ModelSpec] = REGISTRY) -> list[str]:
    """Pins must be full 40-hex revisions and names must match their key."""
    bad = []
    for key, spec in registry.items():
        if spec.name != key:
            bad.append(f"{key}: spec name is {spec.name}")
        rev = spec.revision
        if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
            bad.append(f"{key}: revision is not a full commit SHA")
        if "/" not in spec.repo:
            bad.append(f"{key}: repo must be owner/name")
        if spec.status not in {"adapter", "pinned"}:
            bad.append(f"{key}: status must be adapter or pinned")
    return bad


def pinned_kwargs(name: str) -> dict:
    """Call keyword arguments that pin a model to its revision."""
    spec = REGISTRY[name]
    return {"pretrained_model_name_or_path": spec.repo, "revision": spec.revision}


def _load_chronos(spec: ModelSpec):
    """Chronos-2 pipeline → callable(context, horizon) -> {quantile: list[float]}."""
    import torch
    from chronos import Chronos2Pipeline  # optional: uv pip install chronos-forecasting

    pipe = Chronos2Pipeline.from_pretrained(spec.repo, revision=spec.revision)

    def run(context, horizon: int, quantiles=(0.1, 0.5, 0.9)):
        ctx = torch.tensor(context, dtype=torch.float32).reshape(1, -1)
        q, _mean = pipe.predict_quantiles(
            [ctx], prediction_length=horizon, quantile_levels=list(quantiles))
        arr = q[0].detach().cpu().numpy()  # (horizon, len(quantiles))
        return {float(ql): arr[:, i].tolist() for i, ql in enumerate(quantiles)}

    return run


LOADERS = {"chronos-forecasting": _load_chronos}


def forecast(name: str, context, horizon: int, quantiles=(0.1, 0.5, 0.9), *,
             loader=None):
    """Zero-shot quantile forecast plus the provenance to record with it.

    ``loader`` is injectable so tests (and alternate backends) need no download.
    """
    spec = REGISTRY[name]
    load = loader or LOADERS.get(spec.library)
    if load is None:
        raise NotImplementedError(
            f"{name}: adapter for {spec.library!r} is not wired yet "
            f"(status={spec.status}); see docs/models.md to add one")
    return {"forecast": load(spec)(context, horizon, quantiles), "provenance": provenance(name)}


def render_markdown() -> str:
    """The model hub table for docs/models.md."""
    out = ["# Model hub", "",
           "<!-- Generated by `python -m afml models --write`. Edit src/afml/models.py. -->", "",
           "Time-series foundation models usable as baselines, each pinned to a Hugging Face "
           "revision so a forecast can be reproduced. **A pinned model is not a result**: it "
           "enters the repo only through an `NNx` notebook with a pre-registered decision "
           "rule, purged CV and fees (rule 9).", "",
           "| Name | Hugging Face repo | Revision (sha) | Library | Adapter | Chapters |",
           "|---|---|---|---|---|---|"]
    for spec in REGISTRY.values():
        out.append(f"| `{spec.name}` | [{spec.repo}](https://huggingface.co/{spec.repo}) | "
                   f"`{spec.revision[:12]}` | {spec.library} | {spec.status} | {spec.chapters} |")
    out += ["", "## Use", "", "```python", "from afml.models import forecast, provenance",
            "out = forecast('chronos-2', context, horizon=24)   # needs chronos-forecasting",
            "record = out['provenance']                        # repo + revision + licence",
            "```", "",
            "Tests inject `loader=` so the suite stays offline. To add a model: append a "
            "`ModelSpec` with the revision read from the Hub API, add a loader under "
            "`LOADERS[spec.library]`, and a test in `tests/test_models.py`.", ""]
    return "\n".join(out)
