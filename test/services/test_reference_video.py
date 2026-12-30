"""Offline tests for the reference-video recreation flow."""

import socket
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from app.models.schema import VideoAspect, VideoParams
from app.providers.llm.adapters import openai as openai_adapter
from app.services import reference_video, task as tm
from app.services import term_rerank


def _public_dns(*_args, **_kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]


def _private_dns(*_args, **_kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))]


class TestValidateUrl:
    def test_accepts_public_https_url(self):
        with patch.object(reference_video.socket, "getaddrinfo", _public_dns):
            assert reference_video.validate_url(" https://example.com/v/1 ") == (
                "https://example.com/v/1"
            )

    @pytest.mark.parametrize(
        "url",
        [
            "",
            "   ",
            "ftp://example.com/v.mp4",
            "file:///etc/passwd",
            "/tmp/video.mp4",
            "https://user:pass@example.com/v",
            "http://localhost/v",
            "http://127.0.0.1:8080/v",
            "https://example.com/" + "a" * 2001,
        ],
    )
    def test_rejects_unsafe_or_malformed_urls(self, url):
        with pytest.raises(reference_video.ReferenceVideoError):
            reference_video.validate_url(url)

    def test_rejects_links_resolving_to_private_addresses(self):
        with (
            patch.object(reference_video.socket, "getaddrinfo", _private_dns),
            pytest.raises(reference_video.ReferenceVideoError),
        ):
            reference_video.validate_url("https://intranet.example.com/v")

    def test_rejects_unresolvable_host(self):
        with (
            patch.object(
                reference_video.socket,
                "getaddrinfo",
                side_effect=socket.gaierror("no such host"),
            ),
            pytest.raises(reference_video.ReferenceVideoError),
        ):
            reference_video.validate_url("https://missing.invalid/v")

    def test_sanitize_source_url_drops_query(self):
        assert reference_video.sanitize_source_url(
            "https://example.com/v?token=secret&x=1"
        ) == "https://example.com/v"


class TestStyleHelpers:
    @pytest.mark.parametrize(
        "width, height, expected",
        [(1920, 1080, "16:9"), (1080, 1920, "9:16"), (1080, 1080, "1:1")],
    )
    def test_aspect_for_size(self, width, height, expected):
        assert reference_video.aspect_for_size(width, height) == expected

    def test_suggested_clip_duration_uses_average_cue_length(self):
        analysis = {
            "cues": [
                {"text": "a", "start": 0.0, "end": 2.0},
                {"text": "b", "start": 2.0, "end": 6.0},
            ]
        }
        assert reference_video.suggested_clip_duration(analysis) == 3

    def test_suggested_clip_duration_clamps_and_falls_back(self):
        assert reference_video.suggested_clip_duration({"cues": []}) == 4
        long_cues = {"cues": [{"text": "a", "start": 0.0, "end": 99.0}]}
        assert reference_video.suggested_clip_duration(long_cues) == 15


class TestScriptResponse:
    def test_parses_plain_json_and_trims_terms(self):
        response = (
            '{"video_subject": "咖啡", "video_script": "第一段\\n\\n第二段", '
            '"video_terms": ["a", "b", "c", "d"]}'
        )
        parsed = reference_video.parse_script_response(response, 2)
        assert parsed == {
            "subject": "咖啡",
            "script": "第一段\n\n第二段",
            "terms": ["a", "b"],
        }

    def test_parses_fenced_json_with_prose(self):
        response = '好的```json\n{"video_script": "文案", "video_terms": []}\n```'
        parsed = reference_video.parse_script_response(response, 3)
        assert parsed["script"] == "文案"
        assert parsed["terms"] == []

    @pytest.mark.parametrize(
        "response",
        ["", "Error: quota exhausted", "not json", '{"video_terms": ["a"]}', "[]"],
    )
    def test_rejects_unusable_responses(self, response):
        assert reference_video.parse_script_response(response, 3) is None

    def test_prompt_mentions_analysis_and_term_count(self):
        analysis = {
            "aspect": "9:16",
            "duration": 30.0,
            "transcript": "原有旁白",
            "cues": [{"text": "原有旁白", "start": 0.0, "end": 3.0}],
            "frame_descriptions": ["第1张：一杯咖啡"],
        }
        prompt = reference_video.build_reference_prompt(
            analysis, subject="咖啡", language="zh-CN", terms_amount=5
        )
        assert "9:16" in prompt
        assert "原有旁白" in prompt
        assert "第1张：一杯咖啡" in prompt
        assert "正好 5 个" in prompt
        assert "咖啡" in prompt


class TestAnalyze:
    def _run_analyze(self, tmp_path, *, frames=None):
        calls = {}

        def fake_describe(frame_paths, *, app_config=None):
            calls["describe"] = frame_paths
            return ["第1张：一杯咖啡", "第2张：街道"]

        with (
            patch.object(reference_video.socket, "getaddrinfo", _public_dns),
            patch.object(reference_video, "_download") as download,
            patch.object(
                reference_video,
                "_probe_video",
                return_value={"duration": 12.0, "width": 1080, "height": 1920, "fps": 30.0},
            ),
            patch.object(reference_video, "_extract_audio", return_value=True),
            patch.object(
                reference_video,
                "_transcribe",
                return_value={
                    "text": "旁白",
                    "cues": [{"text": "旁白", "start": 0.0, "end": 4.0}],
                },
            ),
            patch.object(
                reference_video, "_extract_frames", return_value=frames or []
            ),
            patch.object(
                reference_video, "_describe_frames", side_effect=fake_describe
            ),
        ):
            download.return_value = tmp_path / "reference.mp4"
            download.return_value.write_bytes(b"x")
            analysis = reference_video.analyze(
                "https://example.com/v?token=1", tmp_path
            )
        return analysis, calls

    def test_analyze_returns_summary_fields(self, tmp_path):
        analysis, _calls = self._run_analyze(tmp_path)
        assert analysis["source_url"] == "https://example.com/v"
        assert analysis["aspect"] == "9:16"
        assert analysis["transcript"] == "旁白"
        assert analysis["frame_descriptions"] == ["第1张：一杯咖啡", "第2张：街道"]

    def test_analyze_tolerates_missing_frames(self, tmp_path):
        analysis, calls = self._run_analyze(tmp_path)
        assert calls["describe"] == []
        assert analysis["aspect"] == "9:16"

    def test_download_missing_yt_dlp_is_explicit(self, tmp_path):
        with patch.object(reference_video.shutil, "which", return_value=None):
            with pytest.raises(reference_video.ReferenceVideoError, match="yt-dlp"):
                reference_video._download("https://example.com/v", tmp_path)

    def test_configured_ytdlp_path_is_preferred_over_path(self, tmp_path):
        configured = tmp_path / "custom-yt-dlp"
        configured.write_text("#!/bin/sh\n", encoding="utf-8")
        with patch.dict(
            reference_video.config.app, {"reference_video_ytdlp_path": str(configured)}
        ), patch.object(reference_video.shutil, "which", return_value="/usr/bin/yt-dlp") as which:
            assert reference_video._ytdlp_executable() == str(configured)
        which.assert_not_called()

    def test_missing_configured_ytdlp_path_falls_back_to_path(self, tmp_path):
        with patch.dict(
            reference_video.config.app,
            {"reference_video_ytdlp_path": str(tmp_path / "missing")},
        ), patch.object(reference_video.shutil, "which", return_value="/usr/bin/yt-dlp"):
            assert reference_video._ytdlp_executable() == "/usr/bin/yt-dlp"

    def test_download_failure_surfaces_tail(self, tmp_path):
        with (
            patch.object(reference_video.shutil, "which", return_value="/usr/bin/yt-dlp"),
            patch.object(
                reference_video.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=1, stdout="", stderr="line1\nUnsupported URL"
                ),
            ),
            pytest.raises(reference_video.ReferenceVideoError, match="Unsupported URL"),
        ):
            reference_video._download("https://example.com/v", tmp_path)

    def test_download_prefers_h264_video_and_merges_to_mp4(self, tmp_path):
        captured = {}

        def fake_run(command, **_kwargs):
            captured["command"] = command
            (tmp_path / "reference.mp4").write_bytes(b"x")
            return subprocess.CompletedProcess(args=command, returncode=0, stdout="", stderr="")

        with (
            patch.object(reference_video.shutil, "which", return_value="/usr/bin/yt-dlp"),
            patch.object(reference_video.subprocess, "run", side_effect=fake_run),
        ):
            reference_video._download("https://example.com/v", tmp_path)

        command = captured["command"]
        fmt = command[command.index("-f") + 1]
        assert fmt.startswith("bv*[vcodec^=avc1]+ba/")
        assert command[command.index("--merge-output-format") + 1] == "mp4"
        assert command[-1] == "https://example.com/v"

    def test_download_extra_args_include_platform_defaults(self, tmp_path):
        captured = {}

        def fake_run(command, **_kwargs):
            captured["command"] = command
            (tmp_path / "reference.mp4").write_bytes(b"x")
            return subprocess.CompletedProcess(args=command, returncode=0, stdout="", stderr="")

        with (
            patch.dict(
                reference_video.config.app,
                {
                    "reference_video_use_browser_cookies": True,
                    "reference_video_cookies_from_browser": "",
                    "reference_video_js_runtime": "",
                    "reference_video_impersonate": "",
                    "reference_video_proxy": "",
                },
            ),
            patch.object(reference_video.shutil, "which", side_effect=lambda name: "/usr/bin/node" if name == "node" else "/usr/bin/yt-dlp"),
            patch.object(reference_video, "_detect_browser", return_value="chrome"),
            patch.object(reference_video.subprocess, "run", side_effect=fake_run),
        ):
            reference_video._download("https://www.youtube.com/watch?v=x", tmp_path)

        command = captured["command"]
        assert command[command.index("--cookies-from-browser") + 1] == "chrome"
        assert command[command.index("--js-runtimes") + 1] == "node"
        assert "res,fps,vcodec:h264,acodec:m4a" in command

    def test_download_extra_args_turn_off_with_flag_and_bilibili_impersonates(self):
        with patch.dict(
            reference_video.config.app,
            {
                "reference_video_use_browser_cookies": False,
                "reference_video_cookies_from_browser": "firefox",
                "reference_video_js_runtime": "",
                "reference_video_impersonate": "",
                "reference_video_proxy": "",
            },
        ), patch.object(reference_video.shutil, "which", side_effect=lambda name: "/usr/bin/node" if name == "node" else "/usr/bin/yt-dlp"):
            args = reference_video._download_extra_args("https://www.bilibili.com/video/BV1x")
        assert "--cookies-from-browser" not in args
        assert "--impersonate" in args and "chrome" in args

    def test_download_bot_check_error_is_actionable(self, tmp_path):
        with (
            patch.object(reference_video.shutil, "which", return_value="/usr/bin/yt-dlp"),
            patch.object(
                reference_video.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=1, stdout="",
                    stderr="ERROR: Sign in to confirm you're not a bot",
                ),
            ),
            pytest.raises(reference_video.ReferenceVideoError, match="bot check"),
        ):
            reference_video._download("https://www.youtube.com/watch?v=x", tmp_path)

    def test_download_no_formats_error_mentions_update(self, tmp_path):
        with (
            patch.object(reference_video.shutil, "which", return_value="/usr/bin/yt-dlp"),
            patch.object(
                reference_video.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=1, stdout="",
                    stderr="ERROR: No video formats found!",
                ),
            ),
            pytest.raises(reference_video.ReferenceVideoError, match="update yt-dlp"),
        ):
            reference_video._download("https://www.youtube.com/watch?v=x", tmp_path)


class TestTranscribeRetry:
    def _fake_create(self, outputs):
        calls = []

        def create(**kwargs):
            calls.append(kwargs["vad_filter"])
            cues_to_write = outputs[len(calls) - 1]
            path = Path(kwargs["subtitle_file"])
            if cues_to_write:
                path.write_text(cues_to_write, encoding="utf-8")
            elif path.exists():
                path.unlink()

        return create, calls

    def test_retries_without_vad_when_first_pass_has_no_cues(self, tmp_path):
        srt = tmp_path / "a.srt"
        srt_text = "1\n00:00:00,000 --> 00:00:02,000\n旁白一句\n"
        create, calls = self._fake_create(["", srt_text])
        with patch.object(reference_video.subtitle, "create", side_effect=create):
            result = reference_video._transcribe(tmp_path / "a.wav", srt)

        assert calls == [True, False]
        assert result["text"] == "旁白一句"
        assert result["cues"][0]["end"] == 2.0

    def test_does_not_retry_when_first_pass_has_cues(self, tmp_path):
        srt = tmp_path / "b.srt"
        create, calls = self._fake_create(
            ["1\n00:00:00,000 --> 00:00:01,000\n一句\n"]
        )
        with patch.object(reference_video.subtitle, "create", side_effect=create):
            result = reference_video._transcribe(tmp_path / "b.wav", srt)

        assert calls == [True]
        assert result["text"] == "一句"

    def test_returns_empty_when_both_passes_produce_nothing(self, tmp_path):
        srt = tmp_path / "c.srt"
        create, calls = self._fake_create(["", ""])
        with patch.object(reference_video.subtitle, "create", side_effect=create):
            result = reference_video._transcribe(tmp_path / "c.wav", srt)

        assert calls == [True, False]
        assert result == {"text": "", "cues": []}


class TestTaskIntegration:
    def _params(self, **overrides):
        defaults = {
            "video_subject": "",
            "reference_video_url": "https://example.com/v",
        }
        defaults.update(overrides)
        return VideoParams(**defaults)

    def test_analyze_reference_video_applies_aspect_pacing_script_and_terms(self, tmp_path):
        params = self._params()
        analysis = {
            "source_url": "https://example.com/v",
            "duration": 20.0,
            "width": 1920,
            "height": 1080,
            "aspect": "16:9",
            "transcript": "原有旁白",
            "cues": [{"text": "原有旁白", "start": 0.0, "end": 3.0}],
            "frame_descriptions": [],
        }
        parsed = {"subject": "新主题", "script": "新文案", "terms": ["咖啡", "街道"]}
        with (
            patch.object(reference_video, "analyze", return_value=analysis),
            patch.object(reference_video, "write_script", return_value=parsed) as write,
            patch.object(tm.utils, "task_dir", return_value=str(tmp_path)),
            patch.object(tm.sm.state, "patch_task", return_value=True) as patch_state,
        ):
            result = tm.analyze_reference_video("task-1", params)

        assert result is analysis
        assert params.video_subject == "新主题"
        assert params.video_script == "新文案"
        assert params.video_terms == ["咖啡", "街道"]
        assert params.video_aspect == VideoAspect.landscape
        assert params.video_clip_duration == 3
        assert write.call_args.kwargs["terms_amount"] == 5
        assert patch_state.call_args.kwargs["reference_video"]["aspect"] == "16:9"

    def test_style_override_can_be_disabled(self, tmp_path):
        params = self._params(
            video_aspect="9:16", video_clip_duration=7, reference_apply_style=False
        )
        analysis = {
            "source_url": "https://example.com/v",
            "duration": 20.0,
            "aspect": "16:9",
            "cues": [{"text": "原有旁白", "start": 0.0, "end": 3.0}],
            "frame_descriptions": [],
        }
        with (
            patch.object(reference_video, "analyze", return_value=analysis),
            patch.object(
                reference_video,
                "write_script",
                return_value={"subject": "", "script": "新文案", "terms": []},
            ),
            patch.object(tm.utils, "task_dir", return_value=str(tmp_path)),
            patch.object(tm.sm.state, "patch_task", return_value=True),
        ):
            tm.analyze_reference_video("task-1", params)

        assert params.video_aspect == VideoAspect.portrait
        assert params.video_clip_duration == 7

    def test_existing_script_skips_the_llm_rewrite(self, tmp_path):
        params = self._params(video_script="我自己写的文案")
        analysis = {
            "source_url": "https://example.com/v",
            "aspect": "9:16",
            "cues": [],
            "frame_descriptions": [],
        }
        with (
            patch.object(reference_video, "analyze", return_value=analysis),
            patch.object(reference_video, "write_script") as write,
            patch.object(tm.utils, "task_dir", return_value=str(tmp_path)),
            patch.object(tm.sm.state, "patch_task", return_value=True),
        ):
            tm.analyze_reference_video("task-1", params)

        write.assert_not_called()
        assert params.video_script == "我自己写的文案"

    def test_validation_error_marks_the_task_failed(self, tmp_path):
        params = self._params()
        with (
            patch.object(
                reference_video,
                "analyze",
                side_effect=reference_video.ReferenceVideoError("bad url"),
            ),
            patch.object(tm, "_mark_task_failed") as mark_failed,
        ):
            assert tm.analyze_reference_video("task-1", params) is None
        assert mark_failed.call_args.args[1] == "preparing"
        assert "bad url" in mark_failed.call_args.args[2]

    def test_unusable_script_marks_the_script_stage_failed(self, tmp_path):
        params = self._params()
        analysis = {
            "source_url": "https://example.com/v",
            "aspect": "9:16",
            "cues": [],
            "frame_descriptions": [],
        }
        with (
            patch.object(reference_video, "analyze", return_value=analysis),
            patch.object(reference_video, "write_script", return_value=None),
            patch.object(tm.utils, "task_dir", return_value=str(tmp_path)),
            patch.object(tm, "_mark_task_failed") as mark_failed,
        ):
            assert tm.analyze_reference_video("task-1", params) is None
        assert mark_failed.call_args.args[1] == "script"


class TestTermRerank:
    def _response(self, payload):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return payload

        return FakeResponse()

    def test_disabled_without_url_returns_input_unchanged(self):
        with patch.dict(term_rerank.config.app, {"term_rerank_url": ""}):
            with patch.object(term_rerank.requests, "post") as post:
                terms = ["b", "a"]
                assert term_rerank.rerank_terms("主题", terms) == terms
        post.assert_not_called()

    def test_reranks_by_relevance_score_and_reuses_provider_key(self):
        payload = {
            "results": [
                {"index": 0, "relevance_score": 0.1},
                {"index": 1, "relevance_score": 0.9},
            ]
        }
        with (
            patch.dict(
                term_rerank.config.app,
                {
                    "term_rerank_url": "http://gateway.test/v1/raw/others/rerank",
                    "term_rerank_api_key": "",
                    "llm_provider": "openai",
                    "openai_api_key": "provider-key",
                },
            ),
            patch.object(
                term_rerank.requests, "post", return_value=self._response(payload)
            ) as post,
        ):
            result = term_rerank.rerank_terms("猫", ["汽车", "猫在睡觉"])
        assert result == ["猫在睡觉", "汽车"]
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer provider-key"
        assert post.call_args.kwargs["json"]["documents"] == ["汽车", "猫在睡觉"]

    def test_incomplete_ranking_keeps_original_order(self):
        payload = {"results": [{"index": 0, "relevance_score": 0.9}]}
        with (
            patch.dict(
                term_rerank.config.app,
                {"term_rerank_url": "http://gateway.test/rerank", "term_rerank_api_key": "k"},
            ),
            patch.object(
                term_rerank.requests, "post", return_value=self._response(payload)
            ),
        ):
            assert term_rerank.rerank_terms("猫", ["汽车", "猫在睡觉"]) == ["汽车", "猫在睡觉"]

    def test_network_error_keeps_original_order(self):
        with (
            patch.dict(
                term_rerank.config.app,
                {"term_rerank_url": "http://gateway.test/rerank", "term_rerank_api_key": "k"},
            ),
            patch.object(
                term_rerank.requests, "post", side_effect=OSError("connection refused")
            ),
        ):
            assert term_rerank.rerank_terms("猫", ["汽车", "猫在睡觉"]) == ["汽车", "猫在睡觉"]


class TestVisionPayload:
    def test_chat_completion_sends_image_content_parts_only_when_asked(self):
        captured = {}

        class FakeCompletions:
            def create(self, **kwargs):
                captured.update(kwargs)
                return None

        client = type(
            "Client",
            (),
            {"chat": type("Chat", (), {"completions": FakeCompletions()})()},
        )()
        with pytest.raises(Exception):
            openai_adapter.chat_completion(
                client, prompt="hi", model_name="m", llm_provider="openai",
                base_url="https://example.test/v1",
            )
        assert captured["messages"] == [{"role": "user", "content": "hi"}]

        with pytest.raises(Exception):
            openai_adapter.chat_completion(
                client, prompt="看图", model_name="m", llm_provider="openai",
                base_url="https://example.test/v1",
                image_urls=["data:image/jpeg;base64,AAAA"],
            )
        content = captured["messages"][0]["content"]
        assert content[0] == {"type": "text", "text": "看图"}
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"] == "data:image/jpeg;base64,AAAA"

    def test_image_input_rejected_for_non_openai_adapters(self):
        with pytest.raises(ValueError, match="openai_compatible"):
            openai_adapter.generate(
                adapter="azure", prompt="x", model_name="m", llm_provider="azure",
                api_key="k", base_url="https://example.test", api_version="",
                extra_values={}, request_timeout=None, max_retries=None,
                credentials=[], image_urls=["data:image/jpeg;base64,AAAA"],
            )
