import sys

sys.stdout.reconfigure(encoding="utf-8")

import warnings

warnings.filterwarnings("ignore")

from pathlib import Path

from src.pdf_processor import PDFExtractor

ext = PDFExtractor("data/paper/1706.03762v7.pdf")
manifest = ext.extract()
ext.save("data/extracted", manifest)

print("tables:", len(manifest["tables"]))
print("figures:", len(manifest["figures"]))
print("pages:", len(manifest["pages"]))

import json

with open("data/extracted/metadata/extraction.json", "r", encoding="utf-8") as fh:
    data = json.load(fh)

print("=== table text fields ===")
for t in data["tables"]:
    print(f"\n-- {t['id']} (page {t['page']}) --")
    print(t["text"][:600])
