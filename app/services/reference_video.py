"""参考视频复刻：分析一条参考视频，再沿用其节奏与风格生成新的脚本。

处理顺序：校验链接 → yt-dlp 下载 → 读取画面规格 → 抽取音频并转写 →
抽取关键帧交给多模态模型描述 → 让文本模型产出新脚本、主题和关键词。

安全边界：只接受公网 http(s) 链接，拒绝内网地址、凭据和本地文件路径，
下载大小与时长都有上限。所有失败都以 ``ReferenceVideoError`` 明确抛出，
由任务流水线把原因展示给用户。
"""

from __future__ import annotations

import base64
import ipaddress
import re
import shutil
import socket
import subprocess
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from loguru import logger

from app.config import config
from app.services import llm, subtitle
from app.utils import utils

DEFAULT_FRAME_COUNT = 6
DEFAULT_MAX_DURATION_SECONDS = 300
DEFAULT_MAX_DOWNLOAD_MB = 300
_MAX_FRAME_WIDTH = 512
_DOWNLOAD_TIMEOUT_SECONDS = 600
_FFMPEG_TIMEOUT_SECONDS = 60
_ALLOWED_SCHEMES = {"http", "https"}
_CUE_HEADER = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)"
)


class ReferenceVideoError(ValueError):
    """参考视频步骤的确定性失败，消息可直接展示给用户。"""


def _int_config(key: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = config.app.get(key, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    if value < minimum or value > maximum:
        return default
    return value


def frame_count() -> int:
    return _int_config("reference_frame_count", DEFAULT_FRAME_COUNT, minimum=1, maximum=12)


def max_duration_seconds() -> int:
    return _int_config(
        "reference_video_max_duration_seconds",
        DEFAULT_MAX_DURATION_SECONDS,
        minimum=5,
        maximum=3600,
    )


def max_download_bytes() -> int:
    mb = _int_config(
        "reference_video_max_download_mb",
        DEFAULT_MAX_DOWNLOAD_MB,
        minimum=1,
        maximum=4096,
    )
    return mb * 1024 * 1024


def sanitize_source_url(url: str) -> str:
    """去掉查询参数，只保留可公开记录的来源地址。"""
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def validate_url(url: str) -> str:
    """校验参考视频链接，返回去掉首尾空白后的地址。

    拒绝非 http(s) 协议、含凭据的地址、本地主机名以及解析到非公网 IP 的主机，
    避免把任意 URL 直接交给下载器。
    """
    if not isinstance(url, str) or not url.strip():
        raise ReferenceVideoError("reference video url is required")
    candidate = url.strip()
    if len(candidate) > 2000:
        raise ReferenceVideoError("reference video url is too long")
    parts = urlsplit(candidate)
    if parts.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ReferenceVideoError(
            "reference video url must start with http:// or https://"
        )
    if not parts.hostname:
        raise ReferenceVideoError("reference video url has no host")
    if parts.username is not None or parts.password is not None:
        raise ReferenceVideoError("reference video url must not contain credentials")
    host = parts.hostname.lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".localhost"):
        raise ReferenceVideoError("reference video url must not point to localhost")
    port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError, OSError) as exc:
        raise ReferenceVideoError(
            f"reference video host cannot be resolved: {host}"
        ) from exc
    if not infos:
        raise ReferenceVideoError(f"reference video host cannot be resolved: {host}")
    for info in infos:
        address = info[4][0]
        try:
            ip = ipaddress.ip_address(address.split("%", 1)[0])
        except ValueError as exc:
            raise ReferenceVideoError(
                f"reference video host resolved to an invalid address: {address}"
            ) from exc
        if not ip.is_global:
            raise ReferenceVideoError(
                "reference video url must resolve to a public address"
            )
    return candidate


# Hosts that need extra yt-dlp settings to download reliably, mirroring the
# settings a local snapfetch (yt-dlp wrapper) setup uses: browser cookies and a
# JS runtime for YouTube's n-challenge, curl_cffi fingerprinting for bilibili.
_BROWSER_PROFILE_DIRS = {
    "chrome": ("Library/Application Support/Google/Chrome", ".config/google-chrome", "Google/Chrome/User Data"),
    "edge": ("Library/Application Support/Microsoft Edge", ".config/microsoft-edge", "Microsoft/Edge/User Data"),
    "brave": ("Library/Application Support/BraveSoftware/Brave-Browser", ".config/BraveSoftware/Brave-Browser", "BraveSoftware/Brave-Browser/User Data"),
    "chromium": ("Library/Application Support/Chromium", ".config/chromium", "Chromium/User Data"),
    "firefox": ("Library/Application Support/Firefox", ".mozilla/firefox", "Mozilla/Firefox"),
}
_PLATFORM_DEFAULTS = {
    "youtube": {"cookies": True, "js-runtime": "node"},
    "bilibili": {"cookies": True, "impersonate": "chrome"},
    "douyin": {"cookies": True, "impersonate": "chrome"},
}
_DOWNLOAD_RETRIES = 2
_DOWNLOAD_CONCURRENT_FRAGMENTS = 4
_BOT_CHECK_MARKERS = (
    "Sign in to confirm you’re not a bot",
    "Sign in to confirm you're not a bot",
)
_RATE_LIMIT_MARKERS = ("HTTP Error 412", "Precondition Failed", "412: Precondition")


def _platform_key(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    for key, domains in (
        ("youtube", ("youtube.com", "youtu.be", "youtube-nocookie.com")),
        ("bilibili", ("bilibili.com", "b23.tv", "bili2233.cn")),
        ("douyin", ("douyin.com", "iesdouyin.com")),
    ):
        if any(host == d or host.endswith("." + d) for d in domains):
            return key
    return "generic"


def _detect_browser() -> str | None:
    """Return the first browser with a local profile, for --cookies-from-browser."""
    for name, candidates in _BROWSER_PROFILE_DIRS.items():
        for relative in candidates:
            if (Path.home() / relative).is_dir():
                return name
    return None


def _download_extra_args(url: str) -> list[str]:
    """Platform-specific yt-dlp flags: cookies, JS runtime, impersonation."""
    defaults = _PLATFORM_DEFAULTS.get(_platform_key(url), {})
    args: list[str] = []
    if config.app.get("reference_video_use_browser_cookies", True):
        cookies = str(config.app.get("reference_video_cookies_from_browser", "") or "").strip()
        if not cookies and defaults.get("cookies"):
            cookies = _detect_browser() or ""
        if cookies:
            args += ["--cookies-from-browser", cookies]
    js_runtime = str(config.app.get("reference_video_js_runtime", "") or "").strip()
    if not js_runtime and defaults.get("js-runtime") and shutil.which("node"):
        js_runtime = "node"
    if js_runtime:
        args += ["--js-runtimes", js_runtime]
    impersonate = str(config.app.get("reference_video_impersonate", "") or "").strip()
    if not impersonate and defaults.get("impersonate"):
        impersonate = defaults["impersonate"]
    if impersonate:
        args += ["--impersonate", impersonate]
    proxy = str(config.app.get("reference_video_proxy", "") or "").strip()
    if not proxy and isinstance(config.proxy, dict):
        proxy = str(config.proxy.get("https") or config.proxy.get("http") or "").strip()
    if proxy:
        args += ["--proxy", proxy]
    return args


def _download_error_message(stderr: str, url: str) -> str:
    """Translate common yt-dlp failures into an actionable one-line hint."""
    text = stderr or ""
    if any(marker in text for marker in _BOT_CHECK_MARKERS):
        return (
            "YouTube requires sign-in (bot check). Log in to YouTube in your "
            "browser, or set reference_video_cookies_from_browser / pass a "
            "cookies.txt; set reference_video_use_browser_cookies = false to "
            "disable the automatic browser cookies."
        )
    if any(marker in text for marker in _RATE_LIMIT_MARKERS):
        return "the site rate-limited the download (HTTP 412); retry later or supply cookies"
    if "No video formats found" in text:
        return (
            "yt-dlp found no downloadable formats. The site may have changed; "
            "update yt-dlp or point reference_video_ytdlp_path at a newer copy."
        )
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "unknown error"


def _ytdlp_executable() -> str | None:
    """Locate yt-dlp: an explicit config path first, then PATH.

    YouTube changes its extractor often; a yt-dlp that is a few months old can
    fail with "No video formats found" even when the link is fine. Users who
    keep a newer yt-dlp elsewhere (for example in a snapfetch venv) can point
    reference_video_ytdlp_path at it instead of upgrading the system one.
    """
    configured = str(config.app.get("reference_video_ytdlp_path", "") or "").strip()
    if configured:
        expanded = str(Path(configured).expanduser())
        if Path(expanded).is_file():
            return expanded
        logger.warning(
            f"reference_video_ytdlp_path does not exist: {configured}; falling back to PATH"
        )
    return shutil.which("yt-dlp")


def _download(url: str, work_dir: Path) -> Path:
    executable = _ytdlp_executable()
    if not executable:
        raise ReferenceVideoError(
            "yt-dlp is not installed; install it to download reference videos"
        )
    limit = max_download_bytes()
    # Prefer H.264: some hosts default to AV1/HEVC, which many FFmpeg builds
    # cannot decode in software, leaving no frames to describe. Sort keeps
    # the old codec preference even when a selector returns several formats.
    command = [
        executable,
        "--ignore-config",
        "--no-playlist",
        "--no-warnings",
        "--no-progress",
        "--restrict-filenames",
        "--socket-timeout",
        "20",
        "--retries",
        str(_DOWNLOAD_RETRIES),
        "--fragment-retries",
        str(_DOWNLOAD_RETRIES),
        "-N",
        str(_DOWNLOAD_CONCURRENT_FRAGMENTS),
        "-f",
        "bv*[vcodec^=avc1]+ba/bv*[vcodec^=h264]+ba/bv*+ba/b",
        "-S",
        "res,fps,vcodec:h264,acodec:m4a",
        "--merge-output-format",
        "mp4",
        "--max-filesize",
        f"{limit // (1024 * 1024)}M",
        *_download_extra_args(url),
        "-o",
        str(work_dir / "reference.%(ext)s"),
        "--",
        url,
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_DOWNLOAD_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise ReferenceVideoError(
            "downloading the reference video timed out"
        ) from exc
    except OSError as exc:
        raise ReferenceVideoError(f"could not run yt-dlp: {exc}") from exc
    if completed.returncode != 0:
        raise ReferenceVideoError(
            f"failed to download the reference video: "
            f"{_download_error_message(completed.stderr, url)}"
        )

    candidates = [
        path
        for path in work_dir.glob("reference.*")
        if path.is_file() and not path.name.endswith(".part")
    ]
    if not candidates:
        raise ReferenceVideoError(
            "yt-dlp did not produce a video file (unsupported site or link)"
        )
    downloaded = max(candidates, key=lambda path: path.stat().st_size)
    if downloaded.stat().st_size > limit:
        raise ReferenceVideoError("downloaded reference video exceeds the size limit")
    return downloaded


def _probe_video(path: Path) -> dict:
    from app.services import video as video_service

    clip = video_service._open_video_clip_quietly(str(path))
    try:
        duration = float(clip.duration or 0)
        width, height = (int(value) for value in clip.size)
        fps = float(clip.fps or 0)
    except Exception as exc:  # noqa: BLE001 - MoviePy raises several types
        raise ReferenceVideoError(f"could not read the reference video: {exc}") from exc
    finally:
        clip.close()
    if duration <= 0 or width <= 0 or height <= 0:
        raise ReferenceVideoError("reference video has no usable video stream")
    if duration > max_duration_seconds():
        raise ReferenceVideoError(
            f"reference video is longer than the {max_duration_seconds()}s limit"
        )
    return {"duration": duration, "width": width, "height": height, "fps": fps}


def aspect_for_size(width: int, height: int) -> str:
    ratio = width / height if height else 0
    if ratio >= 1.2:
        return "16:9"
    if ratio <= 0.8:
        return "9:16"
    return "1:1"


def _extract_audio(video_path: Path, audio_path: Path) -> bool:
    ffmpeg = utils.get_ffmpeg_binary()
    command = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(audio_path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_FFMPEG_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning(f"reference audio extraction failed: {exc}")
        return False
    if completed.returncode != 0 or not audio_path.is_file():
        logger.warning(
            f"reference audio extraction produced no file: "
            f"{(completed.stderr or '').strip()[:200]}"
        )
        return False
    return True


def _cue_seconds(header: str) -> tuple[float, float]:
    match = _CUE_HEADER.match(header or "")
    if not match:
        return 0.0, 0.0
    groups = [int(value) for value in match.groups()]
    start = groups[0] * 3600 + groups[1] * 60 + groups[2] + groups[3] / 1000
    end = groups[4] * 3600 + groups[5] * 60 + groups[6] + groups[7] / 1000
    return start, end


def _read_srt_cues(srt_path: Path) -> list[dict]:
    if not srt_path.is_file():
        return []
    cues = []
    for _index, header, text in subtitle.file_to_subtitles(str(srt_path)):
        text = (text or "").strip()
        if not text:
            continue
        start, end = _cue_seconds(header)
        cues.append({"text": text, "start": start, "end": end})
    return cues


def _transcribe(audio_path: Path, srt_path: Path) -> dict:
    """复用项目里的 Whisper 链路，返回文本、语种与逐句时长。

    先用带 VAD 过滤的默认链路；参考视频常含配乐，VAD 可能把整段人声滤掉，
    没有产出任何字幕时去掉 VAD 再试一次。
    """
    cues: list[dict] = []
    for vad_filter in (True, False):
        try:
            subtitle.create(
                audio_file=str(audio_path),
                subtitle_file=str(srt_path),
                word_level=False,
                log_details=False,
                vad_filter=vad_filter,
            )
        except Exception as exc:  # noqa: BLE001 - transcription is best effort
            logger.warning(f"reference transcription failed: {exc}")
            return {"text": "", "cues": []}
        cues = _read_srt_cues(srt_path)
        if cues:
            break
        if vad_filter:
            logger.info(
                "reference transcription produced no cues with VAD; retrying without it"
            )
    text = " ".join(cue["text"] for cue in cues)
    return {"text": text, "cues": cues}


def _average_cue_duration(cues: list[dict]) -> float:
    durations = [
        cue["end"] - cue["start"]
        for cue in cues
        if cue.get("end", 0) > cue.get("start", 0) >= 0
    ]
    if not durations:
        return 0.0
    return sum(durations) / len(durations)


def suggested_clip_duration(analysis: dict) -> int:
    """按参考视频每句旁白的平均时长估算单段素材时长，限制在 1~15 秒。"""
    average = _average_cue_duration(analysis.get("cues") or [])
    if average <= 0:
        return 4
    return max(1, min(15, int(round(average))))


def _extract_frames(video_path: Path, work_dir: Path, count: int, duration: float) -> list[Path]:
    ffmpeg = utils.get_ffmpeg_binary()
    frames: list[Path] = []
    for index in range(count):
        # 取每等分的中点，避开片头片尾的纯色过渡帧。
        moment = duration * (index + 0.5) / count
        target = work_dir / f"frame_{index + 1:02d}.jpg"
        command = [
            ffmpeg,
            "-y",
            "-nostdin",
            "-loglevel",
            "error",
            "-ss",
            f"{moment:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={_MAX_FRAME_WIDTH}:-2",
            "-q:v",
            "5",
            str(target),
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=_FFMPEG_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning(f"reference frame extraction failed at {moment:.1f}s: {exc}")
            continue
        if completed.returncode == 0 and target.is_file() and target.stat().st_size > 0:
            frames.append(target)
    return frames


def _image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _describe_frames(frames: list[Path], *, app_config=None) -> list[str]:
    if not frames:
        return []
    model = str(config.app.get("reference_vision_model", "") or "").strip() or None
    prompt = (
        "下面按顺序给出同一个视频的关键帧。请为每一张图写一行画面描述，"
        f"共 {len(frames)} 行，每行以“第N张：”开头，只描述画面内容，不要解释。"
    )
    response = llm._generate_response(
        prompt,
        app_config=app_config,
        image_urls=[_image_data_url(path) for path in frames],
        model_override=model,
    )
    if not response or response.startswith("Error: "):
        logger.warning(f"reference frame description failed: {response}")
        return []
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    return lines[: len(frames)]


def analyze(url: str, work_dir: Path, *, app_config=None) -> dict:
    """下载并分析参考视频；只返回可公开记录的分析结果。"""
    validated = validate_url(url)
    work_dir.mkdir(parents=True, exist_ok=True)
    video_path = _download(validated, work_dir)
    info = _probe_video(video_path)

    audio_path = work_dir / "reference_audio.wav"
    if _extract_audio(video_path, audio_path):
        transcription = _transcribe(audio_path, work_dir / "reference_audio.srt")
    else:
        transcription = {"text": "", "cues": []}

    frames = _extract_frames(
        video_path, work_dir, frame_count(), info["duration"]
    )
    frame_descriptions = _describe_frames(frames, app_config=app_config)

    analysis = {
        "source_url": sanitize_source_url(validated),
        "duration": round(info["duration"], 2),
        "width": info["width"],
        "height": info["height"],
        "fps": round(info["fps"], 2),
        "aspect": aspect_for_size(info["width"], info["height"]),
        "transcript": transcription["text"],
        "cues": transcription["cues"],
        "frame_descriptions": frame_descriptions,
    }
    logger.info(
        f"reference video analyzed: duration={analysis['duration']}s, "
        f"aspect={analysis['aspect']}, cues={len(analysis['cues'])}, "
        f"frames={len(frame_descriptions)}"
    )
    return analysis


def analysis_summary(analysis: dict) -> dict:
    """剪掉逐句时间轴后写入任务记录的摘要，避免任务状态过大。"""
    return {
        "source_url": analysis.get("source_url", ""),
        "duration": analysis.get("duration", 0),
        "width": analysis.get("width", 0),
        "height": analysis.get("height", 0),
        "aspect": analysis.get("aspect", ""),
        "cue_count": len(analysis.get("cues") or []),
        "frame_description_count": len(analysis.get("frame_descriptions") or []),
        "clip_duration": suggested_clip_duration(analysis),
    }


def build_reference_prompt(
    analysis: dict,
    *,
    subject: str,
    language: str,
    terms_amount: int,
) -> str:
    cues = analysis.get("cues") or []
    timeline = "\n".join(
        f"- [{cue['start']:.1f}s-{cue['end']:.1f}s] {cue['text']}" for cue in cues
    )
    frames = analysis.get("frame_descriptions") or []
    frame_text = "\n".join(frames)
    aspect = analysis.get("aspect", "")
    duration = analysis.get("duration", 0)
    clip_duration = suggested_clip_duration(analysis)
    language_line = language or "同参考视频旁白的语言"
    subject_line = subject.strip() or "根据参考视频的主题自行提炼"
    return (
        "你是一位短视频编导。下面是一条参考视频的拆解结果，请参考它的选题方向、"
        "文案结构、语速节奏和画面风格，写一条全新的同款短视频，不要照抄原文。\n\n"
        f"# 参考视频\n"
        f"- 画幅：{aspect}\n"
        f"- 时长：{duration} 秒\n"
        f"- 单段素材建议时长：{clip_duration} 秒\n"
        f"- 旁白转写：\n{analysis.get('transcript') or '（未识别到旁白）'}\n"
        f"- 逐句时间轴：\n{timeline or '（无）'}\n"
        f"- 关键帧画面描述：\n{frame_text or '（无）'}\n\n"
        "# 新视频要求\n"
        f"- 主题：{subject_line}\n"
        f"- 语言：{language_line}\n"
        f"- 文案段落数：1 段，整段用双换行分段，不要标题和序号\n"
        f"- 搜索素材关键词数量：正好 {terms_amount} 个，"
        "每个关键词是一个简短的画面描述，用参考视频旁白的语言书写，不要中英混排\n\n"
        "只返回一个 JSON 对象，字段如下：\n"
        '{"video_subject": "新视频主题", "video_script": "新视频旁白文案", '
        '"video_terms": ["关键词1", "关键词2"]}\n'
        "不要输出 JSON 以外的任何文字。"
    )


def parse_script_response(response: str, terms_amount: int) -> dict | None:
    """解析模型返回的 JSON；结构不符合约定时返回 None。"""
    if not isinstance(response, str) or not response.strip():
        return None
    if response.startswith("Error: "):
        return None
    stripped = llm._strip_code_fence(response)
    try:
        payload = llm._extract_embedded_json(stripped, "{")
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    script = payload.get("video_script")
    if not isinstance(script, str) or not script.strip():
        return None
    subject = payload.get("video_subject")
    subject = subject.strip() if isinstance(subject, str) else ""
    raw_terms = payload.get("video_terms")
    terms: list[str] = []
    if isinstance(raw_terms, list):
        for item in raw_terms:
            if isinstance(item, str) and item.strip():
                terms.append(item.strip())
    terms = terms[:terms_amount]
    return {"subject": subject, "script": script.strip(), "terms": terms}


def write_script(
    analysis: dict,
    *,
    subject: str,
    language: str,
    terms_amount: int,
    app_config=None,
) -> dict | None:
    """让文本模型根据拆解结果写新脚本；失败时返回 None。"""
    prompt = build_reference_prompt(
        analysis,
        subject=subject,
        language=language,
        terms_amount=terms_amount,
    )
    for attempt in range(2):
        response = llm._generate_response(prompt, app_config=app_config)
        parsed = parse_script_response(response, terms_amount)
        if parsed:
            return parsed
        logger.warning(
            f"reference script response was unusable (attempt {attempt + 1})"
        )
    return None
