# Reference video recreation

Turn one existing short video into a new video with the same structure and
pacing. Give a page URL instead of a topic: the pipeline downloads the video,
reads its format, transcribes the narration, describes a few key frames, and
then writes a fresh script and search terms from that analysis. The new video
is rendered by the normal pipeline with newly matched or generated footage; the
original shots are never reused.

## Requirements

- `yt-dlp` on `PATH`, or at `reference_video_ytdlp_path` in `[app]`. It is not a
  project dependency; install it separately. Without it the task fails at the
  preparing stage with an explicit message. YouTube's extractor changes often,
  so a copy that is a few months old can report "No video formats found"; point
  `reference_video_ytdlp_path` at a newer build or update the PATH one.
- The site must be one yt-dlp can download. YouTube applies a bot check that
  needs browser cookies and a JS runtime; bilibili and douyin apply rate limits
  that usually need browser cookies and curl_cffi impersonation. The task fills
  these in per site, the same way a local snapfetch setup does:
  - cookies: `--cookies-from-browser` with the first local browser profile that
    exists, overridable by `reference_video_cookies_from_browser`; set
    `reference_video_use_browser_cookies = false` to disable reading browser
    cookies entirely.
  - JS runtime: `--js-runtimes node` for YouTube when `node` is on `PATH`,
    overridable by `reference_video_js_runtime`; needs `yt-dlp-ejs` installed
    for the n-challenge.
  - impersonation: `--impersonate chrome` for bilibili/douyin when `curl_cffi`
    is importable by the yt-dlp interpreter, overridable by
    `reference_video_impersonate`.
  - proxy: `reference_video_proxy`, or the `[proxy]` section when empty.
  Browser cookies are read for the signed-in sites, so the download runs as the
  logged-in account; the task records only the URL without its query string.
- yt-dlp asks for an H.264 video stream merged into MP4 first, because some
  hosts default to AV1/HEVC that FFmpeg builds without a software decoder
  cannot extract frames from. A site that only offers other codecs still
  downloads, but frame descriptions may then be empty.
- A vision-capable model for key frame descriptions. The configured LLM
  provider must be OpenAI-compatible and its model must accept `image_url`
  content parts. Set `reference_vision_model` in `[app]` to point the frame
  descriptions at a specific vision model; leave it empty to use the active
  provider model.
- Whisper for the transcript, as for any subtitle job. The first pass uses the
  normal VAD filter; if it yields no cues the analysis retries once without it,
  because music-heavy clips can lose the whole narration to VAD. Without a
  usable transcription the analysis still runs on the video format and frames
  alone.

## Use it

WebUI: paste the URL in "Reference Video URL" in the script settings panel. The
subject becomes optional. The "Copy the reference video's aspect ratio and
pacing" checkbox is on by default.

CLI:

```bash
python cli.py --reference-video-url "https://example.com/video/123" \
  --video-source pexels --stop-at video
```

Pass `--no-reference-apply-style` to keep the explicit `--video-aspect` and
`--video-clip-duration` instead of copying them from the reference.

API:

```bash
curl -X POST http://localhost:8080/api/v1/videos/reference \
  -H "Content-Type: application/json" \
  -d '{"reference_video_url": "https://example.com/video/123", "video_source": "pexels"}'
```

`POST /api/v1/videos` also accepts `reference_video_url` on the normal body.

## What the analysis changes

- `video_aspect` and `video_clip_duration` follow the reference video unless
  `reference_apply_style` is false. Per-clip duration is the rounded average
  narration sentence length, clamped to 1–15 seconds.
- `video_script`, `video_subject` (when empty) and `video_terms` (when empty)
  come from one JSON response written from the analysis. An explicit script is
  kept and the rewrite is skipped.
- A compact summary is recorded on the task as `reference_video` with the
  source URL, duration, size, aspect, cue and frame counts, and clip duration.

## Limits

- Only public `http://` and `https://` URLs are accepted. URLs with credentials,
  `localhost`, and hosts that resolve to non-public addresses are rejected.
  The host is resolved again by yt-dlp, so a DNS-rebinding attacker could still
  reach an internal address; run the service where that is acceptable.
- `reference_video_max_duration_seconds` (default 300) and
  `reference_video_max_download_mb` (default 300) bound the video. Both are
  checked after download as well; the downloader is also given the size limit.
- `reference_frame_count` (default 6, 1–12) key frames are described. Frames are
  downscaled to 512 px wide before being sent to the vision model.
- Downloaded video, audio and frames stay in the task directory under
  `reference/`; the source URL in the task summary has its query string removed.

## Optional term rerank

When `term_rerank_url` is set, generated search terms are reordered by a rerank
endpoint before material search. The request body is `{"query": <subject>,
"documents": [<term>, ...], "top_n": N}` and the response is read as
`results[].index` and `results[].relevance_score`. Set it to the endpoint that
actually serves the rerank model; some gateways expose it under a path such as
`.../v1/raw/others/<model>`. When `term_rerank_api_key` is empty the active LLM
provider's API key is sent as a Bearer token. Any failure keeps the original
order. This step is skipped when `match_materials_to_script` is on.
