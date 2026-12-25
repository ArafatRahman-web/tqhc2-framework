"""Serialiser: turn a flow into the fixed text an LLM reads.

In:  rows of the flow table (after add_derived) and, for prompting, a few labelled examples.
Out: one string per flow, always with the same fields in the same order and precision.

Only allow-listed behavioural features are written (features.CORE), so the text carries no
addresses, ports, host names or URIs. The label words are fixed: "c2" and "benign".
"""
from .features import CORE

FIELDS = [  # (name, format) in a fixed order
    ("duration", "{:.3f}"), ("orig_bytes", "{:.0f}"), ("resp_bytes", "{:.0f}"),
    ("orig_pkts", "{:.0f}"), ("resp_pkts", "{:.0f}"), ("orig_ip_bytes", "{:.0f}"),
    ("resp_ip_bytes", "{:.0f}"), ("missed_bytes", "{:.0f}"), ("bytes_ratio", "{:.3f}"),
    ("orig_mean_pkt", "{:.1f}"), ("resp_mean_pkt", "{:.1f}"), ("bps", "{:.1f}"),
    ("pkt_ratio", "{:.3f}"),
]
assert [f for f, _ in FIELDS] == CORE, "serialiser fields must match features.CORE"
LABEL_WORD = {1: "c2", 0: "benign"}
INSTRUCTION = ("Classify the encrypted network flow as c2 (malware command-and-control) "
               "or benign. Answer with one word: c2 or benign.")


def to_text(row):
    return "; ".join(f"{name}={fmt.format(float(row[name]))}" for name, fmt in FIELDS)


def texts(df):
    return [to_text(r) for _, r in df.iterrows()]


def prompt(row, examples=()):
    """Zero-shot when `examples` is empty, few-shot otherwise. examples = [(row, y), ...]."""
    parts = [INSTRUCTION, ""]
    for ex_row, ex_y in examples:
        parts += [f"Flow: {to_text(ex_row)}", f"Answer: {LABEL_WORD[int(ex_y)]}", ""]
    parts += [f"Flow: {to_text(row)}", "Answer:"]
    return "\n".join(parts)
