"""Tiny helpers shared by the MI300X session-1 Python scripts (standard library only).

STATUS: syntax-checked only. Not run on a real box yet.
"""


def read_header(path):
    """header.kv holds one key=value per line (see lib.sh). Returns a dict; the first '=' splits."""
    values = {}
    with open(path) as f:
        for line in f:
            if "=" in line:
                key, value = line.rstrip("\n").split("=", 1)
                values[key] = value
    return values


def comment_lines(header, drop=()):
    """Header as '# key: value' lines, for CSV/text/markdown result files."""
    return [f"# {key}: {value}" for key, value in header.items() if key not in drop]
