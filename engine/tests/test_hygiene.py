"""Public-repo hygiene for the engine's shipped data: English, no vendor extension blocks."""

import json
import re

from conftest import ENGINE

DATA = [p for d in ("titere_motion/templates", "titere_motion/data", "examples")
        for p in (ENGINE / d).rglob("*") if p.suffix in (".json", ".jsonl")]


def test_shipped_data_is_ascii():
    for p in DATA:
        p.read_text(encoding="ascii")


def test_no_extension_blocks_or_upper_snake_codes_in_public_data():
    upper = re.compile(r'"[A-Z]{2,}(_[A-Z]+)+"')
    for p in DATA:
        text = p.read_text()
        assert '"x_' not in text, p
        assert not upper.search(text), p


def test_no_forbidden_asset_names_in_public_data():
    banned = re.compile(r"\b(SMPL|AMASS|Mixamo|HunyuanVideo)\b", re.I)
    for p in DATA:
        assert not banned.search(p.read_text()), p


def test_every_json_file_parses():
    for p in DATA:
        if p.suffix == ".json":
            json.loads(p.read_text())
        else:
            for line in p.read_text().splitlines():
                if line.strip():
                    json.loads(line)
