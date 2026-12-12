"""Assemble demo_build/site/ from the live app, so the hosted build is reproducible.

Run order:
    python demo_build/record_events.py          # one real run + its event log
    python demo_build/build_site.py             # this: copy and rewrite the front end
    python demo_build/build_payloads.py         # bake app.py's API responses to JSON

Everything this writes is generated and git-ignored except demo-shim.js, which is
hand-written and lives here in version control.
"""
import shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = Path(__file__).resolve().parent / "site"
sys.path.insert(0, str(ROOT))
from exhaustive_dual_site_ml import DEFAULT_WATCH

(SITE / "static" / "vendor").mkdir(parents=True, exist_ok=True)
(SITE / "demo").mkdir(parents=True, exist_ok=True)

for name in ("app.js", "style.css"):
    shutil.copy(ROOT / "static" / name, SITE / "static" / name)
for f in (ROOT / "static" / "vendor").iterdir():
    if f.is_file():
        shutil.copy(f, SITE / "static" / "vendor" / f.name)

html = (ROOT / "templates" / "index.html").read_text()
html = html.replace("{{ default_watch }}", ",".join(map(str, DEFAULT_WATCH)))
if "{{" in html or "{%" in html:
    raise SystemExit("unresolved template syntax in index.html — update build_site.py")

tag = '<script src="/static/app.js"></script>'
if html.count(tag) != 1:
    raise SystemExit("could not find the app.js script tag to insert the shim before")
html = html.replace(tag, '<script src="static/demo-shim.js"></script>\n    ' + tag)
# relative asset paths, so the page works from any directory or host prefix
html = html.replace('href="/static/', 'href="static/').replace('src="/static/', 'src="static/')
(SITE / "index.html").write_text(html)

banner_css = """
/* hosted-demo banner (not part of the local app) */
#demo-banner {
  background: #fdf6e3; border-bottom: 1px solid #e0d6b8; color: #3c3528;
  padding: 10px 18px; font-size: 14px; line-height: 1.45;
}
#demo-banner b { color: #1f4e79; }
#demo-speed { display: inline-block; margin-left: 4px; }
#demo-speed button {
  font: inherit; font-size: 13px; margin-left: 6px; padding: 2px 9px;
  border: 1px solid #cbbf9e; border-radius: 4px; background: #fffdf6;
  color: #5a4f3a; cursor: pointer;
}
#demo-speed button.on { background: #1f4e79; border-color: #1f4e79; color: #fff; }
"""
css = SITE / "static" / "style.css"
if "#demo-banner" not in css.read_text():
    css.write_text(css.read_text() + banner_css)

print(f"site assembled at {SITE}")
print("next: python demo_build/build_payloads.py")
