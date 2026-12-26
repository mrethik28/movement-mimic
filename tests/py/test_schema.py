import json
from pathlib import Path

import jsonschema
import pytest
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from pydantic import ValidationError as PydanticValidationError

from schema.models import Session

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "schema" / "session.schema.json").read_text())
SAMPLE = json.loads((ROOT / "schema" / "fixtures" / "sample-session.json").read_text())


def test_sample_validates_against_json_schema():
    jsonschema.validate(SAMPLE, SCHEMA)


def test_sample_parses_with_pydantic():
    session = Session.model_validate(SAMPLE)
    assert session.id == SAMPLE["id"]
    assert len(session.events) == len(SAMPLE["events"])


def test_unknown_event_kind_is_rejected():
    bad = {**SAMPLE, "events": [{**SAMPLE["events"][0], "kind": "teleport"}]}
    with pytest.raises(JsonSchemaValidationError):
        jsonschema.validate(bad, SCHEMA)
    with pytest.raises(PydanticValidationError):
        Session.model_validate(bad)


def test_unknown_root_field_is_rejected():
    bad = {**SAMPLE, "surprise": True}
    with pytest.raises(JsonSchemaValidationError):
        jsonschema.validate(bad, SCHEMA)
    with pytest.raises(PydanticValidationError):
        Session.model_validate(bad)


def test_viewport_is_optional_for_public_datasets():
    sample = dict(SAMPLE)
    sample.pop("viewport")
    jsonschema.validate(sample, SCHEMA)
    Session.model_validate(sample)


def test_pydantic_dump_roundtrips_through_json_schema():
    dumped = Session.model_validate(SAMPLE).model_dump(mode="json")
    jsonschema.validate(dumped, SCHEMA)
