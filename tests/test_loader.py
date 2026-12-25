import json
import zipfile

import pytest

from tqhc2 import loader


def _archive(path, labels, conns):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("C/C_i30_j0/labeled.jsonl", "\n".join(json.dumps(r) for r in labels) + "\n")
        z.writestr("C/C_i30_j0/conn.log", "\n".join(json.dumps(c) for c in conns) + "\n")


def _label(uid, label):
    return dict(uid=uid, label=label, profile="C", interval_s=30, jitter_pct=0, orig_h="172.40.0.31",
                resp_h="172.40.0.40", orig_p=5000, resp_p=8080, proto="tcp", duration=0.1, orig_bytes=90,
                resp_bytes=289, orig_pkts=6, resp_pkts=4, conn_state="SF", history="ShADadFf",
                http_uri="/api/status", user_agent="curl/8.19.0")


@pytest.fixture
def raw(tmp_path):
    labels = [_label("u1", "malicious_c2"), _label("u2", "benign"), _label("u3", "benign_external"),
              _label("u4", "malicious_recon")]
    conns = [dict(uid=f"u{i}", service="http", orig_ip_bytes=410, resp_ip_bytes=505, missed_bytes=0) for i in range(1, 5)]
    _archive(tmp_path / "TQH-C2_labels_v110.zip", labels, conns)
    return tmp_path


def test_verify_accepts_matching_checksum(raw):
    name = "TQH-C2_labels_v110.zip"
    h = loader.sha256(raw / name)
    assert loader.verify(str(raw), [name], {name: h}) == {name: h}


def test_verify_rejects_mismatch_and_missing(raw):
    name = "TQH-C2_labels_v110.zip"
    with pytest.raises(loader.ChecksumError, match="mismatch"):
        loader.verify(str(raw), [name], {name: "0" * 64})
    with pytest.raises(loader.ChecksumError, match="missing"):
        loader.verify(str(raw), ["TQH-C2_labels_D.zip"], {"TQH-C2_labels_D.zip": "0" * 64})


def test_build_joins_conn_log_and_assigns_roles(raw):
    df = loader.build(str(raw), ["C"])
    assert len(df) == 4 and set(df.cell) == {"C_i30_j0"}
    assert (df.orig_ip_bytes == 410).all() and (df.service == "http").all()
    roles = dict(zip(df.label, df.role))
    assert roles == {"malicious_c2": "c2", "benign": "benign", "benign_external": "benign_external",
                     "malicious_recon": "recon"}
    y = dict(zip(df.role, df.y))
    assert y["c2"] == 1 and y["benign"] == 0
    assert y["benign_external"] != y["benign_external"] and y["recon"] != y["recon"]   # NaN: not a class


def test_content_fields_are_not_copied(raw):
    df = loader.build(str(raw), ["C"])
    assert "http_uri" not in df and "user_agent" not in df


def test_archives_for_testbeds():
    assert loader.archives_for(["A", "C"]) == ["TQH-C2_labels_v110.zip"]
    assert loader.archives_for(["B", "D"]) == ["TQH-C2_labels_D.zip", "TQH-C2_labels_v110.zip"]


def test_download_fetches_only_what_is_missing(tmp_path):
    src, raw = tmp_path / "src", tmp_path / "raw"
    src.mkdir(), raw.mkdir()
    (src / "a.zip").write_bytes(b"new"), (src / "b.zip").write_bytes(b"new")
    (raw / "a.zip").write_bytes(b"already here")
    loader.download(str(raw), ["a.zip", "b.zip"], base=src.as_uri())
    assert (raw / "a.zip").read_bytes() == b"already here" and (raw / "b.zip").read_bytes() == b"new"
    assert not list(raw.glob("*.part"))
