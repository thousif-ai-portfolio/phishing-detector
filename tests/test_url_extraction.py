from src.url_extraction import extract_urls, find_link_mismatches


def test_extracts_plain_and_trailing_punctuation():
    text = "Go to https://example.com/login. Or www.test.org/a?b=1, or (http://x.io/y)."
    assert extract_urls(text) == ["https://example.com/login", "www.test.org/a?b=1", "http://x.io/y"]


def test_extracts_href_and_dedupes():
    text = '<a href="http://evil.xyz/pay">Pay</a> also http://evil.xyz/pay and https://www.evil.xyz/pay/'
    assert extract_urls(text) == ["http://evil.xyz/pay"]


def test_defanged_links():
    assert extract_urls("visit hxxp://bad[.]com/x now") == ["http://bad.com/x"]


def test_no_urls_and_limit():
    assert extract_urls("hello there, no links") == []
    many = " ".join(f"http://s{i}.com" for i in range(100))
    assert len(extract_urls(many)) == 50


def test_link_text_mismatch():
    html = '<a href="http://login-verify.xyz/p">www.paypal.com</a> <a href="https://paypal.com/x">www.paypal.com</a>'
    m = find_link_mismatches(html)
    assert len(m) == 1 and m[0]["actual"].startswith("http://login-verify.xyz")
    assert find_link_mismatches('<a href="http://a.com">Click here</a>') == []


def test_html_entities_in_links_are_decoded():
    # Mail clients decode entities, so "&#104;ttp" is a real http link and must not slip past.
    hidden = '<a href="&#104;ttp://evil.xyz/p">www.paypal.com</a>'
    assert extract_urls(hidden)[0] == "http://evil.xyz/p"
    assert find_link_mismatches(hidden) == [{"shown": "www.paypal.com", "actual": "http://evil.xyz/p"}]
    assert extract_urls('<a href="http://a.com/x?a=1&amp;b=2">x</a>') == ["http://a.com/x?a=1&b=2"]


def test_backslash_or_space_in_href_cannot_hide_a_link():
    for href in (r"http://evil.xyz\@paypal.com/a", r"http:\\evil.xyz/a", " http://evil.xyz/a"):
        html = f'<a href="{href}">www.paypal.com</a>'
        assert extract_urls(html)[0] == href.strip()
        assert find_link_mismatches(html) == [{"shown": "www.paypal.com", "actual": href.strip()}]
