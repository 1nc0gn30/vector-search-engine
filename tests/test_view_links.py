"""Tests for Shareable View Links (v2.6.0).

Pins the ?view=&collection=&q=&k= contract between the copy control, the
one-shot applier (prefill only — never auto-runs a search), the view
allowlist + top-k bounds, the direct click wiring (no new inline handlers),
the real control IDs in public/index.html, plus the 2.6.0 release version
pins.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HTML = (REPO / "public" / "index.html").read_text()


def test_share_button_present_and_wired():
    assert 'id="copyViewLinkBtn"' in HTML
    assert 'aria-label="Copy shareable view link"' in HTML
    assert "getElementById('copyViewLinkBtn')" in HTML
    assert "addEventListener('click'" in HTML
    assert 'id="searchQueryInput"' in HTML
    assert 'id="collectionSelect"' in HTML
    assert 'id="topKSlider"' in HTML
    assert 'id="topKVal"' in HTML


def test_oneshot_applier_prefill_only():
    assert "function applyViewFromURL()" in HTML
    assert "function copyViewLink(" in HTML
    assert "function buildViewLink()" in HTML
    assert "function validReplayTopK(" in HTML
    assert "__viewConsumed" in HTML
    assert "applyViewFromURL();" in HTML
    # A replayed view must never auto-run a search: the applier body must
    # not reference the search runners.
    after = HTML.split("function applyViewFromURL(")[1].split("function buildViewLink(")[0]
    assert "runHybridSearch" not in after
    assert "performSearch" not in after
    assert "executeSearch" not in after


def test_values_validated_and_bounded():
    assert "VIEW_TABS.includes(view)" in HTML
    assert "'explorer', 'search', 'hnsw', 'hybrid', 'benchmark', 'manage', 'clustering'" in HTML
    assert "validReplayTopK(params.get('k'))" in HTML
    assert "n >= 1 && n <= 25" in HTML
    assert ".slice(0, 2000)" in HTML
    assert ".slice(0, 64)" in HTML
    for tab in ("explorer", "search", "hnsw", "hybrid", "benchmark", "manage", "clustering"):
        assert f"showTab('{tab}')" in HTML, f"missing view {tab}"


def test_no_new_inline_handlers_for_view_link():
    assert HTML.count('id="copyViewLinkBtn"') == 1
    assert "onclick=\"copyViewLink" not in HTML
    assert "onclick=\"buildViewLink" not in HTML
    assert "onclick=\"applyViewFromURL" not in HTML


def test_version_pinned():
    assert "Vector Studio v2.6.0" in HTML
    assert "Vector Studio v2.5.0" not in HTML
    assert '"version": "2.6.0"' in (REPO / "package.json").read_text()
    assert '"version": "2.6.0"' in (REPO / "server.py").read_text()
