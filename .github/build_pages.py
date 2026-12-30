"""Stage the offline notebook for Pages without duplicating large data files."""

import os
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import quote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"""(\b(?:href|src)=["'])([^"'<> ]+)(["'])""")


def build(output):
    repo = os.environ["GITHUB_REPOSITORY"]
    revision = os.environ["GITHUB_SHA"]
    pages = {ROOT / "index.html"}
    images = set()
    for report in (ROOT / "experiments").glob("*/report.html"):
        if report.parent.name.isdecimal():
            pages.add(report)
            images.update((report.parent / "plots").glob("*.svg"))

    def link(page, match):
        prefix, value, suffix = match.groups()
        url = urlsplit(value)
        if url.scheme or url.netloc or not url.path:
            return match[0]
        target = (page.parent / url.path).resolve()
        if target in pages or target in images:
            return match[0]
        if not target.is_file() or target.suffix not in {".md", ".py", ".cpp", ".json", ".csv"}:
            raise ValueError(f"Missing or unsupported link in {page}: {value}")

        # Pin supporting files to the same revision as the published report.
        path = quote(target.relative_to(ROOT).as_posix())
        if target.suffix in {".json", ".csv"}:
            dest = f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"
        else:
            dest = f"https://github.com/{repo}/blob/{revision}/{path}"
        return prefix + dest + value[len(url.path):] + suffix

    output.mkdir()
    for page in pages:
        dest = output / page.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        html = page.read_text(encoding="utf-8")
        dest.write_text(LINK.sub(lambda m: link(page, m), html), encoding="utf-8")
    for image in images:
        dest = output / image.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, dest)
    print(f"Staged {len(pages)} HTML pages and {len(images)} plots.")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
