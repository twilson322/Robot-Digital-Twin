"""Helpers for export_web_data.py: loading saved studies, filling the text templates with numbers
and writing the project page's data, its entry in the site registry and README.md.
"""

import json
import math
import re
import sys
from pathlib import Path
from xml.etree import ElementTree


def study(name):
    return json.loads(Path(f"results/{name}.json").read_text())


def require(condition, message):
    if not condition:
        sys.exit(message)


def test_summary():
    suite = ElementTree.parse("results/tests.xml").getroot().find("testsuite")
    broken = sum(int(suite.get(kind)) for kind in ("failures", "errors", "skipped"))
    require(broken == 0, "tests failed, fix them before exporting")
    seconds = float(suite.get("time"))
    return {"testCount": suite.get("tests"), "testSeconds": f"{10 * math.ceil(seconds / 10):.0f}"}


def fill(value, numbers):
    if isinstance(value, str):
        missing = set(re.findall(r"{(\w+)}", value)) - numbers.keys()
        require(
            not missing,
            f"template uses numbers the exporter does not compute: {', '.join(sorted(missing))}",
        )
        return value.format(**numbers)
    if isinstance(value, list):
        return [fill(v, numbers) for v in value]
    if isinstance(value, dict):
        return {k: fill(v, numbers) for k, v in value.items()}
    return value


def write(slug, site_folder, registry_path, numbers, charts, extra):
    numbers = {**numbers, **test_summary(), "siteUrl": f"https://whoistristanwilson.com/{slug}/"}
    template = json.loads(Path("docs/page.template.json").read_text())
    for result in template["results"]:
        result["chart"] = charts[result["chart"].lstrip("@")]
    content = fill(template, numbers)
    target = Path(site_folder) / "data" / "project.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"content": content, **extra}, separators=(",", ":"), ensure_ascii=False) + "\n"
    )

    registry = json.loads(Path(registry_path).read_text())
    entry = next((project for project in registry["projects"] if project["slug"] == slug), None)
    require(entry, f"{slug} is not in {registry_path}; add its entry first")
    entry.update(
        {
            "summary": content["summary"],
            "coverAlt": content["coverAlt"],
            "tools": ["Python", "Gazebo"],
        }
    )
    Path(registry_path).write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n")

    Path("README.md").write_text(fill(Path("docs/README.template.md").read_text(), numbers))
    print(f"wrote {target} ({target.stat().st_size // 1024} KB), README.md and the registry entry")
    print(json.dumps(numbers, ensure_ascii=False))
