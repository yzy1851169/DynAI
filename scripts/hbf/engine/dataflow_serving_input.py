"""Read the generated request stream in deterministic serving order."""

import json


def read_requests(path, context_limit):
    """Return validated requests and the number excluded by the context limit."""
    accepted = []
    over_context = 0
    with path.open() as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                for field, minimum in (("arrival_time_ns", 0), ("input_toks", 1),
                                       ("output_toks", 1), ("cached_toks", 0)):
                    value = row.get(field, 0) if field == "cached_toks" else row.get(field)
                    if type(value) is not int or value < minimum:
                        raise ValueError(f"{field} must be an integer >= {minimum}")
                if row.get("cached_toks", 0) > row["input_toks"]:
                    raise ValueError("cached_toks exceeds input_toks")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            if row["input_toks"] + row["output_toks"] > context_limit:
                over_context += 1
            else:
                accepted.append(row)
    accepted.sort(key=lambda row: row["arrival_time_ns"])
    return accepted, over_context
