from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "finance_api" / "static"


def test_dashboard_assets_exist_and_reference_each_other():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "/static/app.js" in html and "/static/styles.css" in html
    assert (STATIC / "app.js").is_file() and (STATIC / "styles.css").is_file()


def test_dashboard_script_never_uses_innerhtml():
    """User-controlled text must be inserted with textContent only (XSS safety)."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script
