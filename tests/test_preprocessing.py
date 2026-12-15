import pandas as pd

from src.preprocessing import (
    LEXICAL_FEATURES, clean_email, get_domain, get_host, normalize_url,
    prepare_email_dataset, prepare_url_dataset, url_lexical_features,
)


def test_normalize_url_removes_scheme_and_www():
    assert normalize_url("HTTPS://WWW.Example.COM/Path/") == "example.com/Path"
    assert normalize_url("example.com") == "example.com"
    assert normalize_url(normalize_url("http://www.a.com/x")) == normalize_url("http://www.a.com/x")


def test_host_and_domain():
    assert get_host("http://user@login.paypal.com:8080/x") == "login.paypal.com"
    assert get_domain("http://login.paypal.com/x") == "paypal.com"
    assert get_domain("shop.bbc.co.uk/news") == "bbc.co.uk"
    assert get_domain("http://192.168.1.10/login") == "192.168.1.10"


def test_host_edge_cases():
    assert get_host("http://[::1]:8080/login") == "[::1]"
    assert url_lexical_features("http://[2001:db8::1]/x")["has_ip_host"] == 1
    assert get_host("http://pаypal.com/x") == "xn--pypal-4ve.com"  # Cyrillic 'а' -> punycode
    assert url_lexical_features("http://pаypal.com/x")["has_punycode"] == 1
    assert get_host("https://例子.测试/路径").isascii()
    assert get_host("HTTP://User:pw@1.2.3.4:81/a") == "1.2.3.4"
    assert get_host("http://" + "☃" * 100 + ".com").endswith(".com")  # invalid IDN: kept, no crash


def test_backslash_cannot_hide_the_real_host():
    # Browsers read "\\" as "/", so all of these open evil.xyz, not paypal.com.
    for url in (r"http://evil.xyz\@paypal.com/login", r"http://evil.xyz\.paypal.com", r"http:\\evil.xyz\login"):
        assert get_host(url) == "evil.xyz" and get_domain(url) == "evil.xyz"
    assert normalize_url(r"http://a.com/x?q=b\c") == r"a.com/x?q=b\c"  # kept after "?"


def test_odd_slashes_cannot_hide_the_real_host():
    for url in ("http:///evil.xyz/a", "http:/evil.xyz/a", "//evil.xyz/a", "http://evil.xyz./a"):
        assert get_host(url) == "evil.xyz"


def test_disguised_ip_addresses():
    for url in ("http://3232235777/login", "http://0xC0A80101/", "http://0300.0250.1.1/", "http://192.168.257/"):
        assert get_host(url) == "192.168.1.1"
        assert url_lexical_features(url)["has_ip_host"] == 1
    assert get_host("http://99999999999/") == "99999999999"  # too big to be an IP: kept, no crash
    assert get_host("http://123.example.com/") == "123.example.com"


def test_lexical_features_complete_and_sensible():
    f = url_lexical_features("http://192.168.0.1/paypal/login@verify")
    assert list(f) == LEXICAL_FEATURES
    assert f["has_ip_host"] == 1 and f["has_at"] == 1 and f["suspicious_word_count"] >= 2
    assert url_lexical_features("bit.ly/abc")["is_shortener"] == 1


def test_clean_email_strips_html_and_links():
    raw = "<html><style>p{}</style><p>Hello&nbsp;<a href='http://x.com'>click</a> http://evil.xyz/a me@x.com</p></html>"
    out = clean_email(raw)
    assert "<" not in out and "style" not in out
    assert "[URL]" in out and "evil.xyz" not in out and "[EMAIL]" in out


def test_clean_email_hides_era_clues():
    raw = ("Subject: Re: rpm\n\nOn Tue, 3 Sep 2002, Bob wrote:\n> > old text\n> more\nMy reply in 2002.\n"
           "_______________________________________________\nRPM-List mailing list\n"
           "http://lists.example.net/mailman/listinfo/rpm-list")
    out = clean_email(raw)
    assert "2002" not in out and "[YEAR]" in out
    assert "wrote" not in out and ">" not in out and "mailing list" not in out and "___" not in out
    assert "old text" in out and "My reply" in out  # quoted words are kept, only the markers go
    assert clean_email(out) == out


def test_clean_email_html_links_become_url_token():
    out = clean_email('<p>Verify <a\nhref="http://x.com/2024/a"\n>here</a> now</p>')
    assert out == "Verify [URL] here now"


def test_prepare_url_dataset_dedupes_and_splits_by_domain(tmp_path):
    rows = []
    for i in range(300):
        rows.append({"url": f"http://site{i}.com/page", "type": "benign"})
        rows.append({"url": f"www.site{i}.com/page/", "type": "benign"})  # duplicate after normalization
        rows.append({"url": f"http://phish{i}.xyz/login", "type": "phishing"})
    rows.append({"url": "conflict.com/a", "type": "benign"})
    rows.append({"url": "http://conflict.com/a", "type": "phishing"})
    rows.append({"url": "malware.com/x", "type": "malware"})  # not used
    src = tmp_path / "raw.csv"
    pd.DataFrame(rows).to_csv(src, index=False)

    rep = prepare_url_dataset(str(src), str(tmp_path / "out"))
    assert rep["duplicates_removed"] == 300
    assert rep["conflicting_label_urls_removed"] == 1
    assert rep["domain_overlap_between_splits"] == 0
    total = sum(s["rows"] for s in rep["splits"].values())
    assert total == 600
    train = pd.read_csv(tmp_path / "out" / "train.csv")
    test = pd.read_csv(tmp_path / "out" / "test.csv")
    assert not set(train.domain) & set(test.domain)


def test_prepare_email_dataset(tmp_path):
    def word(i):  # unique letters-only tag, so near-duplicate detection does not merge rows
        return "abcdefghij"[i % 10] + "klmnopqrst"[i // 10]

    rows = []
    for i in range(100):
        rows.append({"body": f"Verify your account {word(i)} now at http://bad{i}.xyz/login", "label": "1"})
        rows.append({"body": f"Hi team, meeting notes {word(i)} are attached, see you.", "label": "0"})
    rows.append({"body": "Hi team,  meeting notes AK are attached, see you.", "label": "0"})  # near-duplicate of i=0
    src = tmp_path / "emails.csv"
    pd.DataFrame(rows).to_csv(src, index=False)
    rep = prepare_email_dataset(str(src), str(tmp_path / "out"), text_col="body", label_col="label")
    assert rep["duplicates_removed"] == 1
    assert rep["emails_with_urls"]["phishing"] == "100.0%"
    assert rep["emails_with_urls"]["legitimate"] == "0.0%"
    assert sum(s["rows"] for s in rep["splits"].values()) == 200
