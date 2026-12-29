#!/usr/bin/env python3
"""Static and artifact checks for the moonml documentation site.

Usage: python3 scripts/check_site.py [--engine docs/engine/moonml.js]
"""

import argparse
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = ["index.html", "guide.html", "api.html", "playground.html"]
PACKAGES = ["moonml", "spec", "preprocess", "linear", "tree", "gbdt", "neighbors", "cluster", "conformal", "survival", "causal", "auto", "laws"]

problems = []


def check(condition, message):
    if not condition:
        problems.append(message)


def read(path):
    return path.read_text(encoding="utf-8")


def strip_tags(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def css_braced_range(text, start):
    depth = 0
    i = start
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
        i += 1
    return start, len(text)


def check_scrollbars(css):
    check("::-webkit-scrollbar" in css, "theme.css: missing custom webkit scrollbar rules")
    check("scrollbar-width" in css and "scrollbar-color" in css, "theme.css: missing standard scrollbar fallback")
    guard = re.search(r"@supports\s+not\s+selector\(::-webkit-scrollbar\)\s*\{", css)
    check(bool(guard), "theme.css: standard scrollbar props are not inside @supports not selector(::-webkit-scrollbar)")
    if guard:
        start, end = css_braced_range(css, guard.start())
        for prop in ("scrollbar-width", "scrollbar-color"):
            for m in re.finditer(prop + r"\s*:", css):
                check(start <= m.start() < end, f"theme.css: {prop} used outside the @supports not selector guard at offset {m.start()}")
    check("@supports selector(::-webkit-scrollbar)" in css, "theme.css: missing @supports selector(::-webkit-scrollbar) block")
    check("scroll-padding-top" in css, "theme.css: missing scroll-padding-top for sticky header anchors")
    check(".api-group" in css, "theme.css: missing API group heading style")


def check_css():
    css = read(DOCS / "assets" / "theme.css")
    check_scrollbars(css)
    for token in ("user-select: none", "user-select: text", "font-variant-ligatures: no-contextual", "-webkit-user-drag: none"):
        check(token in css, f"theme.css: missing rule `{token}`")
    check("prefers-reduced-motion" in css, "theme.css: missing prefers-reduced-motion handling")
    check("@media (max-width: 760px)" in css, "theme.css: missing narrow-phone breakpoint")
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        has_side = ("border-left:" in body or "border-top:" in body or "border-left-color:" in body or "border-top-color:" in body)
        if has_side and "border-radius" in body:
            problems.append(f"theme.css: single-side colour bar combined with border-radius in `{selector.strip()[:60]}`")


def check_logo():
    path = DOCS / "assets" / "logo.svg"
    check(path.exists(), "docs/assets/logo.svg missing")
    if not path.exists():
        return
    svg = read(path)
    check(svg.lstrip().startswith("<?xml") or svg.lstrip().startswith("<svg"), "logo.svg: unexpected root")
    check('xmlns="http://www.w3.org/2000/svg"' in svg, "logo.svg: missing SVG namespace")
    check("<rect" not in svg, "logo.svg: logo should not sit inside a rectangle container")
    check(svg.count("<path") == 1, "logo.svg: expected the single node-graph path")
    check("linearGradient" in svg and 'fill="url(#ml-g)"' in svg, "logo.svg: expected the blue-to-teal gradient fill")
    check("M249.709714 615.424" in svg, "logo.svg: main mark must keep the provided four-node geometry")
    checks = (
        ("logo-boundary.svg", "M5 28.5", "boundary easter egg"),
        ("logo-graph.svg", "M783.969295 0.040105", "graph easter egg"),
    )
    for name, marker, label in checks:
        extra = DOCS / "assets" / name
        check(extra.exists(), f"docs/assets/{name} missing ({label})")
        if extra.exists():
            text = read(extra)
            check('xmlns="http://www.w3.org/2000/svg"' in text, f"{name}: missing SVG namespace")
            check("<rect" not in text, f"{name}: logo should not sit inside a rectangle container")
            check("linearGradient" in text and "<path" in text, f"{name}: expected gradient fill on a path")
            check(marker in text, f"{name}: mark must keep the provided geometry")
            check(text != svg, f"{name}: easter egg must differ from the main mark")


def check_common_page(name):
    path = DOCS / name
    check(path.exists(), f"docs/{name} missing")
    if not path.exists():
        return
    text = read(path)
    check('<html lang="en"' in text, f'{name}: static HTML must default to <html lang="en">')
    check('name="viewport"' in text, f"{name}: missing viewport meta")
    check('<link rel="icon"' in text and "data:image/svg+xml," in text, f"{name}: missing favicon data URI")
    check(text.count('name="theme-color"') == 2, f"{name}: expected light and dark theme-color meta tags")
    icon = re.search(r'<link rel="icon" href="([^"]+)"', text)
    if icon:
        href = icon.group(1)
        check("xmlns='http://www.w3.org/2000/svg'" in href, f"{name}: favicon data URI must carry single-quoted xmlns")
        check('"' not in href, f"{name}: favicon data URI must use single quotes internally")
        check("url(%23ml-g)" in href, f"{name}: favicon must use the main mark")
    check("assets/logo.svg" in text, f"{name}: header logo is not wired to assets/logo.svg")
    check(text.count("data-logo") >= 2, f"{name}: expected header and footer logos marked with data-logo")
    check(text.count('href="https://github.com/moonbitstack/moonml"') >= 2, f"{name}: expected GitHub entry links at top and bottom")
    for href in ("index.html", "guide.html", "api.html", "playground.html"):
        check(href in text, f"{name}: missing navigation target {href}")
    check('aria-current="page"' in text, f"{name}: missing current-page nav marker")
    check('id="theme-button"' in text and "data-theme-label" in text, f"{name}: missing light/dark theme toggle")
    check("data-theme-opt" not in text and "data-lang-set" not in text and "data-zh" not in text, f"{name}: site is English-only with a two-state theme")
    check(not re.search(r"[\u4e00-\u9fff]", text), f"{name}: expected English-only content")
    check("assets/theme.css" in text and "assets/site.js" in text, f"{name}: missing shared assets")
    check("<!--gen:version-->" in text, f"{name}: missing generated version marker")
    emoji = re.findall(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text)
    check(not emoji, f"{name}: unexpected emoji characters {emoji[:3]}")
    for m in re.finditer(r'(?:href|src)="([^"#][^"]*)"', text):
        target = m.group(1)
        if re.match(r"^(https?:|mailto:|data:|javascript:)", target):
            continue
        base = target.split("#")[0].split("?")[0]
        if not base:
            continue
        resolved = (DOCS / base).resolve()
        check(resolved.exists(), f"{name}: broken local reference {target}")


def check_assets_js():
    js = read(DOCS / "assets" / "site.js")
    css = read(DOCS / "assets" / "theme.css")
    for token in ("sessionStorage", "moonml:theme", "prefers-color-scheme", "matchMedia",
                  "dragstart", "keydown", "isSelectAll", "navigator.clipboard", "data-copy-text",
                  "data-copy-code", "theme-button"):
        check(token in js or token in css, f"site.js: missing behaviour token {token}")
    for absent in ("Intl.DateTimeFormat", "timeZone", "scheduled", "moonml:lang", "zhPattern", "data-zh", "navigator.languages"):
        check(absent not in js, f"site.js: unexpected token `{absent}` (theme is two-state, English-only)")
    check('prefers-color-scheme: dark' in js, "site.js: initial theme must follow the system preference")
    check('querySelector(".cp")' in js, "site.js: install copy feedback must target the copy label without rebuilding the button")
    check("withinPre(selection.anchorNode)" in js, "site.js: select-all inside a code block must select that block")
    for token in ("logo-boundary.svg", "logo-graph.svg", "img[data-logo]", "dataset.logo", "FAVICON_BOUNDARY", "FAVICON_GRAPH"):
        check(token in js, f"site.js: missing logo roll token {token}")
    check("roll < 0.01 ? \"graph\" : roll < 0.11 ? \"boundary\" : \"main\"" in js, "site.js: logo roll must give 1% graph, 10% boundary and 89% main")

    api_js = read(DOCS / "assets" / "api.js")
    check("api-search" in api_js and "dataset.search" in api_js or "data-search" in api_js, "api.js: missing search filter")

    demo_js = read(DOCS / "assets" / "demo.js")
    for token in ("../engine/moonml.js", "moonml_train", "moonml_dataset", "data-demo-canvas", "data-algo", "data-class"):
        check(token in demo_js, f"demo.js: missing engine token {token}")
    for forbidden in ("Math.exp", "Math.sqrt", "sigmoid", "nearestCentroid", "kMeans", "boostTree"):
        check(forbidden not in demo_js, f"demo.js: model logic must live in MoonBit, found `{forbidden}`")
    check("new URL(\"../engine/moonml.js\", import.meta.url)" in demo_js, "demo.js: engine must load from docs/engine/moonml.js")


def check_pages_content():
    index = read(DOCS / "index.html")
    guide = read(DOCS / "guide.html")
    playground = read(DOCS / "playground.html")
    api = read(DOCS / "api.html")
    check("data-demo" in index and "assets/demo.js" in index, "index.html: missing live demo or demo module")
    check("data-demo" in playground and "demo--wide" in playground, "playground.html: missing wide live demo")
    for token in ('data-dataset="clusters"', 'data-dataset="xor"', "data-demo-k", "data-demo-status"):
        check(token in playground, f"playground.html: missing control or note `{token}`")
    for leaked in ("pkg.generated.mbti", "src/examples/browser", "docs/engine/moonml.js", "scripts/gen_api.py", "engine not built", "docs workflow"):
        check(leaked not in api, f"api.html: leaked internal plumbing `{leaked}`")
        check(leaked not in playground, f"playground.html: leaked internal plumbing `{leaked}`")
        check(leaked not in index, f"index.html: leaked internal plumbing `{leaked}`")
        check(leaked not in guide, f"guide.html: leaked internal plumbing `{leaked}`")
    check('data-lang="mbt"' in guide, "guide.html: missing compiled listings")
    check(guide.count('data-lang="mbt"') >= 10, "guide.html: expected at least ten compiled listings")
    check(guide.count('class="output"') >= 10, "guide.html: expected real outputs for listings")
    toc = re.findall(r'<a href="#([a-z0-9-]+)"', guide)
    for anchor in toc:
        check(f'id="{anchor}"' in guide, f"guide.html: TOC anchor #{anchor} has no target")
    check('id="api-search"' in api, "api.html: missing search field")
    check('class="api-group"' in api and '<h3 class="side-label"' not in api, "api.html: group headings must use api-group")
    check('class="dhint"' in index and 'class="dhint"' in playground, "demo pages missing interaction hint")
    check('id="pkg-moonml"' in api and all(f'id="pkg-{p}"' in api for p in PACKAGES), "api.html: missing package section")
    entries = re.findall(r'<article class="api-item[^>]*>.*?</article>', api, re.S)
    check(len(entries) >= 100, f"api.html: expected over a hundred API entries, found {len(entries)}")
    for entry in entries:
        if 'class="api-desc"' not in entry:
            heading = re.search(r"<code>([^<]+)</code>", entry)
            problems.append(f"api.html: entry without description: {heading.group(1) if heading else 'unknown'}")
            break
    anchors = re.findall(r'id="(api-[^"]+)"', api)
    check(len(anchors) == len(set(anchors)), "api.html: duplicate anchors")


def check_api_completeness():
    api_html = read(DOCS / "api.html")
    api_text = re.sub(r"\s+", " ", strip_tags(api_html))
    missing = []
    total = 0
    dirs = [ROOT / "src"] + sorted(p for p in (ROOT / "src").iterdir() if p.is_dir() and (p / "pkg.generated.mbti").exists())
    for directory in dirs:
        mbti = directory / "pkg.generated.mbti"
        if not mbti.exists():
            continue
        for raw in read(mbti).splitlines():
            line = raw.strip()
            if not line.startswith("pub "):
                continue
            total += 1
            needle = re.sub(r"\s+", " ", line)
            if needle not in api_text:
                missing.append(f"{mbti.relative_to(ROOT).as_posix()}: {line[:96]}")
    check(total >= 90, f"api completeness: expected at least 90 public lines, scanned {total}")
    check(not missing, "api.html: missing public declarations: " + "; ".join(missing[:5]))


def check_generated_markers():
    mod = read(ROOT / "moon.mod")
    version = re.search(r'^version\s*=\s*"([^"]+)"', mod, re.M).group(1)
    api = read(DOCS / "api.html")
    count_items = len(re.findall(r'<article class="api-item', api))
    expected = {
        "version": version,
        "packages": str(len(PACKAGES)),
        "strategies": "4",
        "targets": "4",
        "api_items": str(count_items),
    }
    for name in ("index.html", "guide.html", "playground.html", "api.html"):
        text = read(DOCS / name)
        for key, value in expected.items():
            for m in re.finditer(r"<!--gen:" + key + r"-->([^<]*)<!--/gen-->", text):
                check(m.group(1) == value, f"{name}: stale generated marker {key}={m.group(1)!r}, expected {value!r}")
    for key in ("version", "api_items", "strategies", "packages", "targets"):
        check("<!--gen:" + key + "-->" in read(DOCS / "index.html"), f"index.html: missing generated marker {key}")


def check_readme():
    text = read(ROOT / "README.md")
    head = text[:4000]
    for url in ("https://moonbitstack.github.io/moonml/", "https://moonbitstack.github.io/moonml/guide.html",
                "https://moonbitstack.github.io/moonml/api.html", "https://mooncakes.io/docs/moonbitstack/moonml"):
        check(url in head, f"README.md: missing top entry {url}")
    check("docs/assets/logo.svg" in head, "README.md: logo not placed at the top")
    check(text.find("moonbitstack.github.io/moonml/") < text.find("## Install"), "README.md: four entries must sit at the top")
    check("What's new" not in text and "CHANGELOG" not in text, "README.md: avoid release-note sections")


def check_repo_wiring():
    check((ROOT / ".moonignore").exists() and "src/examples/" in read(ROOT / ".moonignore"), ".moonignore must exclude src/examples/")
    gitignore = read(ROOT / ".gitignore")
    check("docs/engine/" in gitignore, ".gitignore must ignore docs/engine/")
    browser = ROOT / "src" / "examples" / "browser"
    check((browser / "moon.pkg").exists() and (browser / "main.mbt").exists(), "src/examples/browser package missing")
    main_mbt = read(browser / "main.mbt")
    check('pkgtype(kind: "foreign_library")' in read(browser / "moon.pkg"), "browser example must be a foreign_library package")
    check('#export_name("moonml_train")' in main_mbt and '#export_name("moonml_dataset")' in main_mbt, "browser exports missing")
    core = "\n".join(read(p) for p in (ROOT / "src").rglob("*.mbt") if "examples" not in p.parts and "snippet_check" not in p.parts)
    check("moonml_train" not in core and "moonml_dataset" not in core, "browser glue must not leak into the library")
    workflow_path = ROOT / ".github" / "workflows" / "docs.yml"
    workflow = read(workflow_path) if workflow_path.exists() else ""
    check(bool(workflow), ".github/workflows/docs.yml missing")
    for token in ("name: Docs", "ubuntu-26.04", "actions/configure-pages@v6", "actions/upload-pages-artifact@v5", "actions/deploy-pages@v5",
                  "scripts/gen_api.py", "scripts/check_snippets.py", "scripts/check_site.py", "src/examples/browser", "docs/engine/moonml.js"):
        check(token in workflow, f"docs.yml: missing {token}")
    check("gh-pages" not in workflow, "docs.yml: must not push a gh-pages branch")
    check("git diff --exit-code" in workflow, "docs.yml: must verify generated docs are up to date")


def check_engine(path):
    if not path:
        return
    engine = Path(path)
    check(engine.exists(), f"compiled engine missing: {path}")
    if not engine.exists():
        return
    text = read(engine)
    check("moonml_train" in text and "moonml_dataset" in text, "compiled engine lacks expected exports")
    check("export" in text, "compiled engine is not an ES module")
    check(len(text) > 20000, "compiled engine looks too small to contain the library")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="")
    args = ap.parse_args()
    check_css()
    check_logo()
    for name in PAGES:
        check_common_page(name)
    check_assets_js()
    check_pages_content()
    check_api_completeness()
    check_generated_markers()
    check_readme()
    check_repo_wiring()
    check_engine(args.engine)
    if problems:
        print("site checks failed:")
        for item in problems:
            print(" - " + item)
        return 1
    print(f"site checks passed: {len(PAGES)} pages, {len(PACKAGES)} packages, API completeness verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
