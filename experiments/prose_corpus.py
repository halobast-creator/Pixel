"""Prepare an author-disjoint Japanese prose corpus from pinned Aozora Bunko files.

Run python -m experiments.prose_corpus --output PATH from the repository root.
All output text is UTF-8 with LF line endings. Only the Python standard library
is required. The accompanying JSON pins both the source bodies and the selected
metadata from Aozora Bunko's extended author catalogue.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen


class BodyParser(HTMLParser):
    """Read visible text in div.main_text, omitting ruby readings and annotations."""

    def __init__(self):
        super().__init__()
        self.depth = 0
        self.skipping = []
        self.found = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if self.depth == 0:
            if tag == "div" and "main_text" in classes:
                self.found += 1
                self.depth = 1
            return
        if tag == "div":
            self.depth += 1
        if tag in ("rt", "rp") or (tag == "span" and "notes" in classes):
            self.skipping.append(tag)
        if self.skipping:
            return
        if tag in ("br", "p", "h3", "h4", "h5"):
            self.parts.append("\n")
        if tag == "img" and "gaiji" in classes:
            # Aozora image basenames name JIS X 0213 plane/row/column.
            code = re.search(r"/([12])-(\d{1,2})-(\d{1,2})\.png$", attrs.get("src", ""))
            glyph = "〓"
            if code:
                plane, row, column = map(int, code.groups())
                if 1 <= row <= 94 and 1 <= column <= 94:
                    encoded = (b"\x8f" if plane == 2 else b"") + bytes([160 + row, 160 + column])
                    try:
                        glyph = encoded.decode("euc_jis_2004")
                    except UnicodeDecodeError:
                        pass
            self.parts.append(glyph)

    def handle_endtag(self, tag):
        if self.depth == 0:
            return
        if self.skipping and tag == self.skipping[-1]:
            self.skipping.pop()
        if tag == "div":
            self.depth -= 1
        if not self.skipping and tag in ("p", "h3", "h4", "h5"):
            self.parts.append("\n")

    def handle_data(self, data):
        if self.depth and not self.skipping:
            # XHTML formatting newlines follow <br/> and do not represent extra paragraphs.
            self.parts.append(data.replace("\r", "").replace("\n", ""))


def extract(work):
    with urlopen(work["source"], timeout=45) as response:
        raw = response.read()
    if sha256(raw).hexdigest() != work["sha256"]:
        raise ValueError(f"Source changed for {work['work_id']}: {work['source']}")
    parser = BodyParser()
    parser.feed(raw.decode("cp932"))
    parser.close()
    if parser.found != 1 or parser.depth or parser.skipping:
        raise ValueError(f"Cannot isolate body of {work['work_id']}")
    return "".join(parser.parts).split("\n")


def prepare(output):
    source_path = Path(__file__).with_name("prose_sources.json")
    source_bytes = source_path.read_text(encoding="utf-8").encode("utf-8")
    source_info = json.loads(source_bytes)
    works = source_info["works"]
    authors, ids = {}, set()
    for work in works:
        group = work["split"]
        if authors.setdefault(work["author_id"], group) != group or work["work_id"] in ids:
            raise ValueError(f"Split overlap at {work['work_id']}")
        if work["author_copyright"] != "なし" or work["work_copyright"] != "なし":
            raise ValueError(f"Work not marked copyright-expired in the catalogue: {work['work_id']}")
        ids.add(work["work_id"])

    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be new or empty: {output}")
    # Validate all downloads before creating any output files.
    with ThreadPoolExecutor(max_workers=3) as pool:
        documents = list(pool.map(extract, works))
    first_work, texts, records = {}, [], []
    for work, lines in zip(works, documents):
        kept, duplicates = [], 0
        for line in lines:
            line = line.rstrip()
            key = "".join(unicodedata.normalize("NFKC", line).split())
            if not key:
                if kept and kept[-1]:
                    kept.append("")
                continue
            # Earlier works have precedence (train then dev then test).
            # Keep short dialogue and headings which can naturally recur.
            if len(key) >= 20 and first_work.setdefault(key, work["work_id"]) != work["work_id"]:
                duplicates += 1
                continue
            kept.append(line)
        body = ("\n".join(kept).rstrip() + "\n").encode("utf-8")
        if len(body) < 1000:
            raise ValueError(f"Unexpectedly short body: {work['work_id']}")
        path = f"{work['split']}/{work['work_id']}.txt"
        texts.append((path, body))
        records.append(dict(**work, path=path, body_sha256=sha256(body).hexdigest(),
                            utf8_bytes=len(body), characters=len(body.decode("utf-8")),
                            duplicate_lines_removed=duplicates))

    if len({row["body_sha256"] for row in records}) != len(records):
        raise ValueError("Duplicate extracted documents")
    totals = Counter()
    for row in records:
        totals[row["split"]] += row["characters"]
    manifest = {key: val for key, val in source_info.items() if key != "works"}
    manifest.update(source_manifest_sha256=sha256(source_bytes).hexdigest(), works=records,
                    characters_by_split=dict(totals),
                    processing="main_text XHTML; omit rt/rp and editorial notes; decode JIS gaiji "
                               "or substitute 〓; keep paragraph breaks; exclude normalized identical "
                               "lines of 20+ nonspace characters appearing in any earlier work.")
    for path, body in texts:
        target = output / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(body)
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"{len(records)} works. Characters by split: {dict(totals)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output)
