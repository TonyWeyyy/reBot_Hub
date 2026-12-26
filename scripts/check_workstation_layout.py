"""Exercise the production bundles offline with Qt WebEngine. No gateway or hardware required."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SIZES = [(1280, 720), (1366, 768), (1920, 1080), (2560, 1440), (360, 800), (390, 844), (430, 932)]
OFFLINE = """<script>
window.fetch = async () => { throw new Error("offline test"); };
window.WebSocket = class {close(){} send(){} addEventListener(){} removeEventListener(){}};
</script>"""
CHECK = """(() => {
  const tabs = [...document.querySelectorAll('.rb-nav-btn, .rm-tab-btn')];
  const canvas = document.querySelector('.rb-flow-canvas');
  const toolbar = document.querySelector('.rb-graph-toolbar');
  const overflow = [...document.querySelectorAll('button')].filter(el => {
    const rect = el.getBoundingClientRect();
    return rect.width > 1 && (rect.left < -1 || rect.right > innerWidth + 1 || el.scrollWidth > el.clientWidth + 3);
  });
  const unsafe = [...document.querySelectorAll('.rb-safety-btn')].filter(b =>
      /使能|归位/.test(b.innerText) && !b.disabled);
  const broken = [...document.images].filter(i => i.complete && !i.naturalWidth && i.clientWidth > 0);
  const clipped = [...document.querySelectorAll('.react-flow__node')].filter(n => {
    if (!canvas) return false;
    const bounds = canvas.getBoundingClientRect(), r = n.getBoundingClientRect();
    return r.left < bounds.left - 1 || r.right > bounds.right + 1;
  });
  return JSON.stringify({broken: broken.length, clipped: clipped.length, width: innerWidth, height: innerHeight, tabs: tabs.length,
    active: tabs.findIndex(t => t.classList.contains('active')),
    overflow: overflow.map(b=>b.innerText.slice(0, 20)),
    scroll: document.documentElement.scrollWidth > innerWidth,
    unsafe: unsafe.map(b => b.innerText),
    canvas: canvas?.clientWidth, toolbarClipped: toolbar && toolbar.scrollWidth > toolbar.clientWidth + 1});
})()"""


def check(width, height, screenshots):
    os.environ.update(QT_QPA_PLATFORM="offscreen", QT_OPENGL="software", LIBGL_ALWAYS_SOFTWARE="1",
                      QTWEBENGINE_CHROMIUM_FLAGS="--use-gl=angle --use-angle=swiftshader --disable-dev-shm-usage")
    from PyQt6.QtCore import QTimer, QUrl
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineUrlRequestInterceptor

    mobile = width < 600
    root = ROOT / "apps" / ("mobile-capacitor" if mobile else "web") / "dist"
    assets = root / "assets"
    app = QApplication(["layout-check"])
    errors = []

    class Block(QWebEngineUrlRequestInterceptor):
        def interceptRequest(self, info):
            url = info.requestUrl()
            if url.isLocalFile() and url.path().startswith("/assets/"):
                info.redirect(QUrl.fromLocalFile(str(assets / Path(url.path()).name)))
            elif url.isLocalFile() and Path(url.toLocalFile()).resolve().is_relative_to(assets):
                return
            elif url.scheme() not in ("data", "about", "blob"):
                info.block(True)

    class Page(QWebEnginePage):
        def javaScriptConsoleMessage(self, level, message, line, source):
            if "Uncaught" in message or "Error:" in message:
                errors.append(message[:180])

    profile = QWebEngineProfile()
    block = Block()
    profile.setUrlRequestInterceptor(block)
    view = QWebEngineView()
    page = Page(profile, view)
    view.setPage(page)
    view.resize(width, height)
    view.show()
    tabs = 5 if mobile else 9
    rows = []

    def inspect(idx):
        def result(raw):
            row = json.loads(raw or "{}")
            rows.append(row)
            if (row.get("tabs") != tabs or row.get("active") != idx or row.get("unsafe")
                    or row.get("broken") or row.get("clipped") or row.get("overflow") or row.get("scroll") or row.get("toolbarClipped")
                    or (not mobile and idx == 3 and row.get("canvas", 0) < 480)):
                errors.append({"expected": idx, "actual": row})
            if screenshots:
                screenshots.mkdir(parents=True, exist_ok=True)
                saved = view.grab().save(str(screenshots / f"{width}x{height}-{idx+1}.png"))
                if not saved:
                    errors.append("Image write failed")
            if idx + 1 == tabs:
                QTimer.singleShot(50, app.quit)
            else:
                page.runJavaScript(f"document.querySelectorAll('.rb-nav-btn, .rm-tab-btn')[{idx+1}]?.click()")
                QTimer.singleShot(450, lambda: inspect(idx+1))
        page.runJavaScript(CHECK, result)

    page.loadFinished.connect(lambda ok: QTimer.singleShot(1100, lambda: inspect(0 if mobile else -1)))
    source = (root / "index.html").read_text()
    source = re.sub(r'<link[^>]*(?:fonts|favicon)[^>]+>', '', source).replace('"/assets/', '"./assets/')
    page.setHtml(source.replace("<head>", "<head>" + OFFLINE), QUrl.fromLocalFile(str(root / "index.html")))
    QTimer.singleShot(17000, app.quit)
    app.exec()
    print(json.dumps({"size": [width, height], "views": len(rows), "errors": errors,
                      "canvas": [r["canvas"] for r in rows if r.get("canvas")]}, ensure_ascii=False))
    return int(bool(errors) or len(rows) != tabs + int(not mobile))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--size", nargs=2, type=int)
    args = parser.parse_args()
    if args.size:
        sys.exit(check(*args.size, args.screenshots))
    codes = [subprocess.run([sys.executable, "-B", __file__, *sys.argv[1:], "--size", str(w), str(h)],
                            timeout=30).returncode for w, h in SIZES]
    sys.exit(int(any(codes)))
