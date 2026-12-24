"""Edge TTS retry behaviour and the macOS 'say' fallback rule.

Everything external is mocked: the Edge call, sleeps, the 'say' command,
the provider keys and the loggers. Nothing sleeps and nothing real is written.
"""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from verticals.tts import _generate_edge_tts, generate_voiceover

GOOD_AUDIO = b"x" * 5000
TINY_AUDIO = b"x" * 10
CLEAN_TEXT = "This is a short test voiceover about how sleep helps the brain."


class FakeEdge:
    """Stands in for _edge_tts_generate. Each call uses the next outcome:
    an Exception is raised, bytes are written to the output file."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.voices = []

    async def __call__(self, text, voice, output_path, rate="+12%"):
        self.calls += 1
        self.voices.append(voice)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        output_path.write_bytes(outcome)


@pytest.fixture(autouse=True)
def mocked_world():
    """Mock logs, sleeps, keys and the say/run_cmd commands for every test."""
    with patch("verticals.tts.log") as tts_log, \
         patch("verticals.script_clean.log"), \
         patch("verticals.tts.time.sleep") as sleep_mock, \
         patch("verticals.tts.get_minimax_key", return_value=""), \
         patch("verticals.tts.get_elevenlabs_key", return_value=""), \
         patch("verticals.tts.get_60db_key", return_value=""), \
         patch("verticals.tts._generate_say") as say_mock, \
         patch("verticals.tts.run_cmd") as run_mock:
        yield SimpleNamespace(
            log=tts_log, sleep=sleep_mock, say=say_mock, run=run_mock
        )


# (a) two failures (an exception, then a tiny file) then a success
def test_two_failures_then_success_produces_audio(tmp_path, mocked_world):
    edge = FakeEdge([
        Exception("No audio was received. Please verify that your parameters are correct."),
        TINY_AUDIO,
        GOOD_AUDIO,
    ])
    with patch("verticals.tts._edge_tts_generate", new=edge):
        result = generate_voiceover(CLEAN_TEXT, tmp_path, "en", provider="edge")

    assert result == tmp_path / "voiceover_en.mp3"
    assert result.read_bytes() == GOOD_AUDIO
    assert edge.calls == 3
    logged = [c.args[0] for c in mocked_world.log.call_args_list]
    assert "Edge TTS voiceover saved: voiceover_en.mp3" in logged  # no backup note
    mocked_world.say.assert_not_called()
    mocked_world.run.assert_not_called()


# (b) three failures on Linux: clear error, and no say / run_cmd / other voice
def test_three_failures_on_linux_raise_clear_error(tmp_path, mocked_world, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    edge = FakeEdge([
        Exception("first problem"),
        Exception("second problem"),
        Exception("network reset"),
    ])
    with patch("verticals.tts._edge_tts_generate", new=edge):
        with pytest.raises(RuntimeError) as exc:
            generate_voiceover(CLEAN_TEXT, tmp_path, "en", provider="edge")

    assert str(exc.value) == (
        "No working voice: Edge TTS failed (last error: network reset) after 3 attempts"
    )
    assert edge.calls == 3
    mocked_world.say.assert_not_called()
    mocked_world.run.assert_not_called()


# (c) a tiny audio file counts as a failed attempt
def test_tiny_audio_file_counts_as_failure(tmp_path, mocked_world):
    edge = FakeEdge([TINY_AUDIO, GOOD_AUDIO])
    with patch("verticals.tts._edge_tts_generate", new=edge):
        result = generate_voiceover(CLEAN_TEXT, tmp_path, "en", provider="edge")

    assert edge.calls == 2
    assert result.read_bytes() == GOOD_AUDIO
    logged = [c.args[0] for c in mocked_world.log.call_args_list]
    assert "Edge TTS attempt 1/3 failed: audio file too small (10 bytes)" in logged


# (d) on macOS, after three Edge failures, 'say' is still the last fallback
def test_macos_still_uses_say_after_edge_failures(tmp_path, mocked_world, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    say_file = tmp_path / "voiceover_say.mp3"
    mocked_world.say.return_value = say_file
    edge = FakeEdge([Exception("a"), Exception("b"), Exception("c")])
    with patch("verticals.tts._edge_tts_generate", new=edge):
        result = generate_voiceover(CLEAN_TEXT, tmp_path, "en", provider="edge")

    assert result == say_file
    mocked_world.say.assert_called_once()
    assert mocked_world.say.call_args.args[1] == tmp_path


# (e) the waits are exactly [10, 30], and the final log line has the length and excerpt
def test_waits_and_final_log_line(tmp_path, mocked_world):
    script = "Line one of the voiceover is here.\nLine two carries on for a good while longer."
    edge = FakeEdge([Exception("x"), Exception("y"), Exception("z")])
    with patch("verticals.tts._edge_tts_generate", new=edge):
        with pytest.raises(RuntimeError):
            _generate_edge_tts(script, tmp_path, "en")

    assert [c.args[0] for c in mocked_world.sleep.call_args_list] == [10, 30]

    logged = [c.args[0] for c in mocked_world.log.call_args_list]
    excerpt = script[:60].replace("\n", " ")
    final_lines = [m for m in logged if str(len(script)) in m and excerpt in m]
    assert len(final_lines) == 1
    assert "\n" not in final_lines[0]


ANDREW = "en-US-AndrewNeural"
GUY = "en-US-GuyNeural"


def _sleeps(world):
    return [c.args[0] for c in world.sleep.call_args_list]


# (f) the chosen voice fails every try, so the language's default voice is used
def test_backup_voice_used_after_chosen_voice_fails(tmp_path, mocked_world):
    edge = FakeEdge([Exception("a"), Exception("b"), Exception("c"), GOOD_AUDIO])
    with patch("verticals.tts._edge_tts_generate", new=edge):
        result = generate_voiceover(
            CLEAN_TEXT, tmp_path, "en", provider="edge", voice_config={"voice_id": ANDREW}
        )

    assert result.read_bytes() == GOOD_AUDIO
    assert edge.voices == [ANDREW] * 3 + [GUY]
    assert _sleeps(mocked_world) == [10, 30]
    logged = [c.args[0] for c in mocked_world.log.call_args_list]
    assert f"Edge TTS voice {ANDREW} failed all 3 attempts. Using backup voice {GUY}..." in logged
    assert f"Edge TTS voiceover saved: voiceover_en.mp3 (backup voice {GUY})" in logged


# (g) both voices fail: same tries and waits for each, and the error names both
def test_both_voices_fail(tmp_path, mocked_world, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    edge = FakeEdge([Exception("no audio")] * 6)
    with patch("verticals.tts._edge_tts_generate", new=edge):
        with pytest.raises(RuntimeError) as exc:
            generate_voiceover(
                CLEAN_TEXT, tmp_path, "en", provider="edge", voice_config={"voice_id": ANDREW}
            )

    assert str(exc.value) == (
        f"No working voice: Edge TTS failed (last error: no audio) after 3 attempts "
        f"with {ANDREW} and 3 with backup voice {GUY}"
    )
    assert edge.voices == [ANDREW] * 3 + [GUY] * 3
    assert _sleeps(mocked_world) == [10, 30, 10, 30]


# (h) the default voice chosen explicitly is not run a second time
def test_default_voice_is_not_tried_twice(tmp_path, mocked_world):
    edge = FakeEdge([Exception("no audio")] * 3)
    with patch("verticals.tts._edge_tts_generate", new=edge):
        with pytest.raises(RuntimeError):
            _generate_edge_tts(CLEAN_TEXT, tmp_path, "en", GUY)

    assert edge.voices == [GUY] * 3


# (i) the backup is the language's own default voice, also for region codes
@pytest.mark.parametrize("lang", ["hi", "hi-IN"])
def test_backup_voice_matches_language(tmp_path, lang):
    edge = FakeEdge([Exception("no audio")] * 3 + [GOOD_AUDIO])
    with patch("verticals.tts._edge_tts_generate", new=edge):
        _generate_edge_tts(CLEAN_TEXT, tmp_path, lang, ANDREW)

    assert edge.voices == [ANDREW] * 3 + ["hi-IN-MadhurNeural"]


# (j) a language with no default voice gets no backup
def test_no_backup_for_unlisted_language(tmp_path):
    edge = FakeEdge([Exception("no audio")] * 3)
    with patch("verticals.tts._edge_tts_generate", new=edge):
        with pytest.raises(RuntimeError):
            _generate_edge_tts(CLEAN_TEXT, tmp_path, "it", ANDREW)

    assert edge.voices == [ANDREW] * 3


# (k) the backup voice is tried before any paid provider
@pytest.mark.parametrize("name", ["minimax", "elevenlabs", "60db"])
def test_backup_voice_runs_before_paid_fallback(tmp_path, name):
    edge = FakeEdge([Exception("no audio")] * 6)
    edge_calls_at_fallback = []
    with patch("verticals.tts._edge_tts_generate", new=edge), \
         patch(f"verticals.tts.get_{name}_key", return_value="test-key"), \
         patch(f"verticals.tts._generate_{name}",
               side_effect=lambda *a, **k: edge_calls_at_fallback.append(edge.calls)):
        generate_voiceover(
            CLEAN_TEXT, tmp_path, "en", provider="edge", voice_config={"voice_id": ANDREW}
        )

    assert edge_calls_at_fallback == [6]
    assert edge.voices == [ANDREW] * 3 + [GUY] * 3
