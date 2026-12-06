"""The scenario catalogue as pytest tests (needs model access: the local stack, the Codex CLI or OPENAI_API_KEY).

    .venv/bin/python -m pytest scenarios -q -k "lost-parcel or injection"
"""
import asyncio

import pytest

from kartify import llm
from scenarios import runner
from scenarios.catalog import SCENARIOS

pytestmark = pytest.mark.skipif(llm.mode() == "none", reason="no model access configured")


@pytest.mark.parametrize("spec", SCENARIOS, ids=[s.id for s in SCENARIOS])
def test_scenario(spec):
    row = asyncio.run(runner.run_one(spec, runner.model_config()))
    assert row["passed"], {"judge_failed": row["criteria_failed"], "expectations": row["expectation_failures"],
                           "error": row["error"], "transcript": row["transcript"]}
