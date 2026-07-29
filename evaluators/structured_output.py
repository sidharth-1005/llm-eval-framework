from __future__ import annotations
import json
import re
import jsonschema


def _extract_json(text):
    text = text.strip()
    match = re.search(r'```(?:json)?\s*([\[{].*?[\]}])\s*```', text, re.DOTALL)
    if match:
        text = match.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r'(\{.*\})', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    return None


class StructuredOutputEvaluator:
    def evaluate(self, record, response):
        category = record.get("category", "")
        schema = record.get("schema")

        if category != "structured_extraction":
            if "json" in record["prompt"].lower():
                parsed = _extract_json(response)
                compliant = parsed is not None
                return {"schema_compliance": 1.0 if compliant else 0.0, "json_valid": compliant}
            return {"schema_compliance": 1.0, "json_valid": None}

        parsed = _extract_json(response)
        if parsed is None:
            return {"schema_compliance": 0.0, "json_valid": False}

        if schema:
            try:
                jsonschema.validate(instance=parsed, schema=schema)
                return {"schema_compliance": 1.0, "json_valid": True}
            except jsonschema.ValidationError:
                required = schema.get("required", [])
                if required and isinstance(parsed, dict):
                    present = sum(k in parsed for k in required)
                    partial = round(present / len(required), 4)
                    return {"schema_compliance": partial, "json_valid": False}
                return {"schema_compliance": 0.0, "json_valid": False}

        return {"schema_compliance": 1.0, "json_valid": True}