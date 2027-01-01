"""Tests for verticals/upload.py retry behaviour.

Nothing here touches the network, YouTube, a real token file, or a real delay.
The token path, the credentials loader, the Google client, and time.sleep are all
replaced with fakes.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from verticals import upload as upload_module
from verticals.upload import UploadResponseError, upload_to_youtube

FAKE_ID = "FAKEVIDEO01"
DRAFT = {"niche": "science", "youtube_title": "Made-up title", "news": "made-up news"}


class _BrokenPath:
    """Stands in for a thumbnail path whose exists() check fails unexpectedly."""

    def exists(self):
        raise OSError("made-up disk error")


@pytest.fixture
def fake_upload(tmp_path):
    """Replaces the token, credentials, Google client, sleep and logging. Yields a namespace
    whose .service is the fake YouTube service and .sleep is the fake time.sleep."""
    creds = MagicMock(expired=False)
    service = MagicMock()
    env = SimpleNamespace(service=service, sleep=None, tmp=tmp_path)
    with patch.object(upload_module, "get_youtube_token_path", return_value=tmp_path / "token.json"), \
            patch("google.oauth2.credentials.Credentials.from_authorized_user_file",
                  return_value=creds), \
            patch("googleapiclient.discovery.build", return_value=service), \
            patch("googleapiclient.http.MediaFileUpload", MagicMock()), \
            patch("verticals.niche.load_niche", return_value={}), \
            patch.object(upload_module, "log"), \
            patch("verticals.retry.time.sleep") as sleep:
        env.sleep = sleep
        yield env


def _set_chunk_results(env, results):
    """Makes the resumable upload's next_chunk() return or raise these results in order.
    Returns the fake insert request so tests can count how many were made."""
    req = MagicMock()
    req.next_chunk.side_effect = results
    env.service.videos.return_value.insert.return_value = req
    return req


def test_error_after_insert_returns_url_and_does_not_insert_again(fake_upload):
    req = _set_chunk_results(fake_upload, [(None, {"id": FAKE_ID})])

    url = upload_to_youtube(Path("fake_video.mp4"), DRAFT, None, "en", _BrokenPath())

    assert url == f"https://youtu.be/{FAKE_ID}"
    assert fake_upload.service.videos.return_value.insert.call_count == 1
    assert req.next_chunk.call_count == 1
    fake_upload.sleep.assert_not_called()


@pytest.mark.parametrize("response", [{}, {"id": ""}, {"id": "   "}, {"title": "no id"}, "not a dict"])
def test_response_without_id_raises_and_is_not_retried(fake_upload, response):
    _set_chunk_results(fake_upload, [(None, response)])

    with pytest.raises(UploadResponseError) as caught:
        upload_to_youtube(Path("fake_video.mp4"), DRAFT, None, "en", None)

    assert "YouTube Studio" in str(caught.value)
    assert fake_upload.service.videos.return_value.insert.call_count == 1
    fake_upload.sleep.assert_not_called()


def test_network_error_before_insert_completes_is_retried(fake_upload):
    _set_chunk_results(fake_upload, [ConnectionError("made-up network drop"),
                                     (None, {"id": FAKE_ID})])

    url = upload_to_youtube(Path("fake_video.mp4"), DRAFT, None, "en", None)

    assert url == f"https://youtu.be/{FAKE_ID}"
    assert fake_upload.service.videos.return_value.insert.call_count == 2
    assert fake_upload.sleep.call_count == 1


def _sent_description(env, description, **extra):
    """Uploads a draft with this description and returns what was passed to insert."""
    _set_chunk_results(env, [(None, {"id": FAKE_ID})])
    draft = {**DRAFT, "youtube_description": description, **extra}
    upload_to_youtube(Path("fake_video.mp4"), draft, None, "en", None)
    return env.service.videos.return_value.insert.call_args.kwargs["body"]["snippet"]["description"]


_LAVA = (
    "Every second, Hawaii's coastline is literally growing \u2014 and it's because of one of "
    "nature's most dramatic reactions. When lava at over 1,100\u00b0C hits cold ocean water, the "
    "results are explosive, beautiful, and world-building. Watch to see how fire and sea have "
    "built entire island chains over thousands of years.\n"
    "\n"
    "\U0001f4cc Subscribe for more mind-blowing science: [your link here]\n"
    "\n"
    "#Volcano #Lava #Science #Hawaii #NatureFacts #ScienceShorts"
)


def test_description_lava_example_is_cleaned(fake_upload):
    assert _sent_description(fake_upload, _LAVA) == _LAVA.replace(
        " \u2014 ", ", ").replace(": [your link here]", "")


def test_description_with_chapters_is_cleaned(fake_upload):
    chapters = [
        {"start_seconds": 0, "heading": "The hook"},
        {"start_seconds": 75, "heading": "Lava \u2014 meets sea"},
        {"start_seconds": 3700, "heading": "Years 10\u201320"},
    ]
    sent = _sent_description(fake_upload, "Intro: https://example.com/a\n", chapters=chapters)
    assert sent == "Intro\n\n0:00 The hook\n1:15 Lava, meets sea\n1:01:40 Years 10-20"


@pytest.mark.parametrize("raw, expected", [
    ("Read [our guide](https://example.com/g) today.", "Read our guide today."),
    ("Visit https://example.com/x for more.", "Visit for more."),
    ("See www.example.org.", "See."),
    ("Great facts (https://en.wikipedia.org/wiki/Lava_(geology)).", "Great facts."),
    ("Watch youtube.com/@made-up, youtu.be/abc123 or bit.ly/xyz now", "Watch or now"),
    ("Top\n\U0001f449 https://example.com\n#Lava", "Top\n#Lava"),
    ("Subscribe \u2014 [link]", "Subscribe"),
    ("See abc.net.au/news/x for more", "See for more"),
    ("-https://example.com\n#Lava", "#Lava"),
    ("Source: nasa.gov", "Source"),
    ("[Subscribe] Lava is hot [link", "Lava is hot link"),
    ("It grows\u2014fast \u2013 really", "It grows, fast, really"),
    ("10\u201320 or 10\u201420, 3\u20134 km", "10-20 or 10-20, 3-4 km"),
    ("\u2014 Lava\nHot \u2014\nSea \u2013ish", "- Lava\nHot -\nSea -ish"),
    ("Read more at bbc.co.uk today", "Read more at today"),
    ("Follow linktr.ee for more", "Follow for more"),
    ("Join discord.gg now", "Join now"),
    ("Try example.ai or example.io", "Try or"),
    ("Visit ox.ac.uk, t.me or gov.uk today", "Visit or today"),
    ("Links at lnk.bio now", "Links at now"),
    # no punctuation left dangling where a link or placeholder was removed
    ("\U0001f4cc Subscribe for more science: [your link here]!", "\U0001f4cc Subscribe for more science!"),
    ("Subscribe for more: [link].", "Subscribe for more."),
    ("Subscribe for more: [your link here] \U0001f514", "Subscribe for more \U0001f514"),
    ("\U0001f4cc Subscribe for more: [your link here] | New videos daily",
     "\U0001f4cc Subscribe for more | New videos daily"),
    ("Watch the full video: https://youtu.be/abc \U0001f440", "Watch the full video \U0001f440"),
    ("Learn more: https://example.com.", "Learn more."),
    ("Sources: https://a.gov, https://b.gov, https://c.gov", "Sources"),
    ("Follow us: @x \u2022 https://a.com \u2022 https://b.com", "Follow us: @x"),
    ("Visit our site, https://a.com, today.", "Visit our site, today."),
    ("See (https://a.com, https://b.com).", "See."),
    ("Fact \u2014 [citation needed].", "Fact."),
    ("Follow us on Instagram: [link] and TikTok: [link]", "Follow us on Instagram and TikTok"),
    ("Subscribe: [https://x.com]", "Subscribe"),
    ("Source: (https://x.com)", "Source"),
    ("Subscribe [link]now", "Subscribe now"),
    ("https://x.com - NASA video", "NASA video"),
    # no space added inside brackets or quotes
    ("Lava (https://nasa.gov for more) is hot", "Lava (for more) is hot"),
    ('He said "[link] is great"', 'He said "is great"'),
    ("word[link]word", "word word"),
    # punctuation the author wrote elsewhere on the line stays
    ("Three facts: one, two... see https://x.com", "Three facts: one, two... see"),
    ("At 10:30, live: https://x.com", "At 10:30, live"),
    ("0:00 Heading: https://x.com", "0:00 Heading"),
    ("[note] Three facts:", "Three facts:"),
    # ordinary text that must stay
    ("0:00 Heading", ) * 2,
    ("e.g. 9 a.m. in the U.S. at sea.It's hot.It is hot.Me too", ) * 2,
    ("That gas.CO is in the current.AC motor", ) * 2,
])
def test_description_rules(fake_upload, raw, expected):
    assert _sent_description(fake_upload, raw) == expected


def test_description_without_links_or_dashes_is_unchanged(fake_upload):
    clean = (
        "Three facts:\n\n\nIt is 1.5 km deep, e.g. at sea.It's hot.  \n"
        "0:00 Heading\n\U0001f30b #Lava #Science\n"
    )
    assert _sent_description(fake_upload, clean) == clean


def _upload_with_video(env, video_path, draft=None, thumbnail=None):
    _set_chunk_results(env, [(None, {"id": FAKE_ID})])
    return upload_to_youtube(video_path, draft or DRAFT, None, "en", thumbnail)


def test_review_copy_has_video_and_exactly_what_youtube_got(fake_upload, monkeypatch):
    video = fake_upload.tmp / "made.mp4"
    video.write_bytes(b"made-up video bytes")
    out = fake_upload.tmp / "not" / "there" / "yet"
    monkeypatch.setenv("REVIEW_COPY_DIR", str(out))
    draft = {**DRAFT, "youtube_title": "T\u00e9" * 80,
             "youtube_description": "Lava \u2014 hot: https://example.com\n\U0001f30b"}

    _upload_with_video(fake_upload, video, draft, _BrokenPath())

    sent = fake_upload.service.videos.return_value.insert.call_args.kwargs["body"]["snippet"]
    assert len(sent["title"]) == 100
    assert sent["description"] == "Lava, hot\n\U0001f30b"
    assert (out / f"{FAKE_ID}.mp4").read_bytes() == b"made-up video bytes"
    assert json.loads((out / f"{FAKE_ID}.json").read_text(encoding="utf-8")) == {
        "id": FAKE_ID, "link": f"https://youtu.be/{FAKE_ID}",
        "title": sent["title"], "description": sent["description"]}
    assert sorted(p.name for p in out.iterdir()) == [f"{FAKE_ID}.json", f"{FAKE_ID}.mp4"]


def test_no_review_copy_without_the_env_var(fake_upload, monkeypatch):
    video = fake_upload.tmp / "made.mp4"
    video.write_bytes(b"x")
    monkeypatch.delenv("REVIEW_COPY_DIR", raising=False)
    monkeypatch.chdir(fake_upload.tmp)

    _upload_with_video(fake_upload, video)

    assert [p.name for p in fake_upload.tmp.iterdir()] == ["made.mp4"]


def test_review_copy_failure_does_not_raise_or_insert_again(fake_upload, monkeypatch):
    out = fake_upload.tmp / "out"
    monkeypatch.setenv("REVIEW_COPY_DIR", str(out))

    url = _upload_with_video(fake_upload, fake_upload.tmp / "missing.mp4")

    assert url == f"https://youtu.be/{FAKE_ID}"
    assert fake_upload.service.videos.return_value.insert.call_count == 1
    fake_upload.sleep.assert_not_called()
    assert not (out / f"{FAKE_ID}.json").exists()
    assert "Review copy failed" in upload_module.log.call_args_list[-1].args[0]
