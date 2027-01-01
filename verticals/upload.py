"""YouTube API upload + thumbnail + captions."""

import json
import os
import re
import shutil
from pathlib import Path

from .config import get_youtube_token_path, write_secret_file
from .log import log
from .retry import with_retry
from .script_clean import strip_script_markers

_MD_LINK = re.compile(r"\[([^\[\]\n]*)\]\((?:\([^()\s]*\)|[^()\s])*\)")
# Rest of a URL: balanced parentheses allowed, never ends on sentence punctuation.
_URL_TAIL = r"(?:\([^\s()]*\)|[^\s<>()\[\]\u2013\u2014])*(?<![.,;:!?'\"])"
# Explicit endings only: "any two letters" would eat "e.g." or "hot.It".
_ENDINGS = (
    r"(?:(?:com|org|net|gov|edu)(?:\.[a-z]{2})?|(?:co|ac)\.[a-z]{2}"
    r"|ai|io|gg|ee|ly|tv|gl|dev|xyz|info|biz|bio)"
)
_URL = re.compile(
    r"(?:https?://|\bwww\.)" + _URL_TAIL
    + r"|(?<![\w@.-])(?:(?:[a-z0-9-]+\.)+(?:"
    + _ENDINGS + r"(?![\w-])(?:/" + _URL_TAIL + r")?"
    + r"|[a-z]{2,}/" + _URL_TAIL + r")"
    # Whole domains whose ending is too word-like to list above.
    + r"|(?:t\.me|t\.co|wa\.me|youtu\.be|redd\.it|amzn\.to|gov\.uk)(?![\w-]))",
    re.IGNORECASE,
)
# Removed links and [placeholders] are marked "[]"; these separators go with them.
_SEP = r" \t,;:|\-\u2022\u00b7\u2013\u2014"
_PLACEHOLDER = re.compile(r"\[[^\[\]\n]*\]")
_BRACKETED_MARKS = re.compile(rf"\([{_SEP}]*(?:\[\][{_SEP}]*)+\)")
_LEADING_MARKS = re.compile(rf"^[ \t]*(?:\[\][{_SEP}]*)+")
# The lookbehind keeps a line's own bullet, and keeps this linear on long input.
_SEP_BEFORE_MARK = re.compile(rf"(?<=[^{_SEP}])[{_SEP}]+\[\]")


def _clean_description(text: str) -> str:
    """Removes links, [placeholders] and em/en dashes from a video description."""
    lines = []
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        ending = raw[len(line):]
        marked = _URL.sub("[]", _PLACEHOLDER.sub("[]", _MD_LINK.sub(r"\1", line)))
        marked = _LEADING_MARKS.sub("[]", _BRACKETED_MARKS.sub("[]", marked))
        # strip_script_markers removes the marks and tidies the spacing around them.
        cleaned = strip_script_markers(_SEP_BEFORE_MARK.sub(" []", marked))[0]
        if cleaned != line and not re.search(r"\w", cleaned):
            continue
        # Number ranges first, then dashes between words, then whatever is left.
        cleaned = re.sub(r"(?<=\d)([ \t]*)[\u2013\u2014]([ \t]*)(?=\d)", r"\1-\2", cleaned)
        cleaned = re.sub(
            r"(?<=[^\s.,;:!?])(?:[ \t]*\u2014[ \t]*|[ \t]+\u2013[ \t]+)(?=\S)", ", ", cleaned)
        lines.append(re.sub(r"[\u2013\u2014]", "-", cleaned) + ending)
    return "".join(lines)


class UploadResponseError(Exception):
    """YouTube's reply to the upload had no video id. The video may already exist in
    YouTube Studio, so this is never retried: a retry could upload it a second time."""


def _video_id_from_response(response) -> str:
    video_id = response.get("id") if isinstance(response, dict) else None
    if not isinstance(video_id, str) or not video_id.strip():
        raise UploadResponseError(
            "YouTube's reply to the upload had no video id. The video may already exist "
            "in YouTube Studio. Check Studio (including private videos) before running "
            "this topic again."
        )
    return video_id


def _log_quietly(message: str) -> None:
    """Logs a message. A logging failure must never fail an upload that already happened."""
    try:
        log(message)
    except Exception:
        pass


def _save_review_copy(video_id: str, video_path: Path, snippet: dict) -> None:
    """Keeps the video and the sent title and description in REVIEW_COPY_DIR, if set.
    Runs after the video exists, so nothing here may raise."""
    try:
        folder = os.environ.get("REVIEW_COPY_DIR")
        if not folder:
            return
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(video_path, folder / f"{video_id}.mp4")
        info = {"id": video_id, "link": f"https://youtu.be/{video_id}",
                "title": snippet["title"], "description": snippet["description"]}
        # The json goes last and appears whole: a json means a complete pair.
        part = folder / f"{video_id}.json.part"
        part.write_bytes(json.dumps(info, ensure_ascii=False).encode("utf-8"))
        part.replace(folder / f"{video_id}.json")
    except Exception as e:
        _log_quietly(f"Review copy failed, but the video is uploaded: {e}")


def _finish_after_insert(youtube, video_id: str, srt_path: Path, lang: str, thumbnail_path: Path) -> None:
    """Captions and thumbnail, run after the video exists. Nothing here may raise,
    because an error would make with_retry upload the video again."""
    from googleapiclient.http import MediaFileUpload

    try:
        if srt_path and srt_path.exists():
            try:
                youtube.captions().insert(
                    part="snippet",
                    body={
                        "snippet": {
                            "videoId": video_id,
                            "language": lang,
                            "name": lang.upper(),
                            "isDraft": False,
                        }
                    },
                    media_body=MediaFileUpload(str(srt_path), mimetype="application/octet-stream"),
                ).execute()
                log("Captions uploaded.")
            except Exception as e:
                log(f"Caption upload failed: {e}")

        if thumbnail_path and thumbnail_path.exists():
            try:
                youtube.thumbnails().set(
                    videoId=video_id,
                    media_body=MediaFileUpload(str(thumbnail_path), mimetype="image/png"),
                ).execute()
                log("Thumbnail uploaded.")
            except Exception as e:
                log(f"Thumbnail upload failed: {e}")
    except Exception as e:
        _log_quietly(f"Post-upload step failed, but the video is uploaded: {e}")


@with_retry(max_retries=2, base_delay=5.0, no_retry=(UploadResponseError,))
def upload_to_youtube(
    video_path: Path,
    draft: dict,
    srt_path: Path = None,
    lang: str = "en",
    thumbnail_path: Path = None,
) -> str:
    """Upload video to YouTube with metadata, captions, and optional thumbnail."""
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    from .niche import load_niche

    niche_name = draft.get("niche", "general")
    try:
        profile = load_niche(niche_name)
        category_id = str(profile.get("youtube_category_id", "27"))
    except Exception:
        category_id = "27"  # Education, safe fallback if niche fails to load

    token_path = get_youtube_token_path()
    creds = Credentials.from_authorized_user_file(str(token_path))
    if creds.expired:
        if creds.refresh_token:
            creds.refresh(Request())
            write_secret_file(token_path, creds.to_json())
        else:
            raise RuntimeError(
                "YouTube OAuth token is expired and has no refresh token.\n"
                "Re-run: python3 scripts/setup_youtube_oauth.py"
            )

    youtube = build("youtube", "v3", credentials=creds)
    log(f"Uploading {video_path.name}...")

    description = draft.get("youtube_description", "")

    # Append YouTube chapter markers if present (long-form only) - YouTube
    # auto-detects these from timestamp lines in the description as long
    # as the first is 0:00 and there are 3+, each >=10s apart (already
    # enforced when chapters were computed).
    chapters = draft.get("chapters") or []
    if chapters:
        chapter_lines = []
        for ch in chapters:
            total_seconds = int(ch["start_seconds"])
            h, rem = divmod(total_seconds, 3600)
            m, s = divmod(rem, 60)
            timestamp = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
            chapter_lines.append(f"{timestamp} {ch['heading']}")
        description = description.rstrip() + "\n\n" + "\n".join(chapter_lines)

    description = _clean_description(description)

    body = {
        "snippet": {
            "title": draft.get("youtube_title", draft["news"])[:100],
            "description": description,
            "tags": draft.get("youtube_tags", "").split(","),
            "categoryId": category_id,
            "defaultLanguage": lang,
            "defaultAudioLanguage": lang,
        },
        "status": {"privacyStatus": "private", "selfDeclaredMadeForKids": False},
    }

    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = req.next_chunk()
        if status:
            log(f"Upload progress: {int(status.progress() * 100)}%")

    # The video now exists on YouTube. Nothing below may start another insert.
    video_id = _video_id_from_response(response)
    url = f"https://youtu.be/{video_id}"
    _log_quietly(f"Uploaded: {url}")

    _save_review_copy(video_id, video_path, body["snippet"])
    _finish_after_insert(youtube, video_id, srt_path, lang, thumbnail_path)
    return url
