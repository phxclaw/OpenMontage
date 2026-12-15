---
name: dashscope
description: DashScope (Alibaba Cloud Bailian / 阿里云百炼) integration — image generation (qwen-image-2.0-pro), text-to-speech (qwen3-tts-flash), ASR with word-level timestamps (qwen3-asr-flash-filetrans), and official HappyWan video generation (happywan, happywan-prime). Use when generating images via Qwen-Image, narrating via Qwen-TTS, transcribing with word-level timestamps via Qwen-ASR, or generating HappyWan video straight from Alibaba Model Studio.
---

# DashScope

Requires `DASHSCOPE_API_KEY` in `.env`. Get one at https://dashscope.aliyun.com/.

## Current API

**CRITICAL:** DashScope's `/compatible-mode/v1/` only supports `/chat/completions` and `/embeddings`. Image generation, TTS, and ASR all use **DashScope-native endpoints** — not OpenAI-compatible paths.

All three tools use `Authorization: Bearer $DASHSCOPE_API_KEY`.

### Image Generation

```text
POST https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation
```

- Model: `qwen-image-2.0-pro` (default), `qwen-image-max`, `wan2.7-image`, `z-image-turbo`
- Body: `{model, input: {messages: [{role: "user", content: [{text: "prompt"}]}]}, parameters: {size: "W*H", n, prompt_extend, watermark}}`
- **Size format uses asterisk:** `"1024*1024"` not `"1024x1024"`
- Response: `output.choices[0].message.content[0].image` (URL, valid ~24h) — must download separately

### Text-to-Speech

```text
POST https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation
```

Same endpoint as image gen, different body.

- Model: `qwen3-tts-flash` (default), `qwen3-tts-instruct-flash`, `qwen-tts-2025-05-22`
- Body: `{model, input: {text, voice: "Cherry", language_type: "Auto"}}`
- Response: `output.audio.url` (WAV, valid ~24h) — must download separately

### ASR with Word-Level Timestamps

```text
POST https://dashscope.aliyuncs.com/api/v1/services/audio/asr/transcription
Header: X-DashScope-Async: enable
```

- Model: `qwen3-asr-flash-filetrans` (NOT `qwen3-asr-flash` — the sync version has no word timestamps)
- Body: `{model, input: {file_url: "https://public-url/audio.mp3"}, parameters: {enable_words: true, language_hints: ["zh","en"]}}`
- Returns `task_id` → poll `GET /api/v1/tasks/{task_id}` until `SUCCEEDED` → download `output.result.transcription_url` → JSON with `transcripts[].sentences[].words[]`
- Timestamps in `begin_time`/`end_time` are in **milliseconds** — the tool normalizes to seconds

### HappyWan Video (official, workspace domain only)

```text
POST https://{WorkspaceId}.{region}.maas.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis
Header: X-DashScope-Async: enable
GET  https://{WorkspaceId}.{region}.maas.aliyuncs.com/api/v1/tasks/{task_id}
```

- **Not** `dashscope.aliyuncs.com`: HappyWan is served only from the workspace-dedicated domain. Needs `DASHSCOPE_WORKSPACE_ID` and `DASHSCOPE_REGION` (`cn-beijing`, `ap-southeast-1`, `ap-northeast-1`, `eu-central-1`, `us-east-1`, `cn-hongkong`) in addition to the key; model, endpoint and key must share one region.
- Models: `happywan`, `happywan-prime` (faster, same capabilities), `happywan-prime-us`
- Body: `{model, input: {prompt, media: [{type, url}]}, parameters: {reference_task_type, resolution: "720P", ratio, duration, audio, watermark}}`
- `media.type`: `first_frame`, `last_frame` (≤ 1 each) **or** `reference_image` (≤ 50), `reference_video` (≤ 10), `reference_audio` (≤ 10). Frames and references are mutually exclusive.
- `reference_task_type`: `auto` (text / frames), `reference`, `edit` (ratio `adaptive`, duration `-1`), `extend` (ratio `adaptive`, video only)
- Returns `output.task_id` → poll (~15 s) until `SUCCEEDED` → `output.video_url` (valid 24 h) — must download immediately
- Verified 2026-12-15: https://help.aliyun.com/zh/model-studio/happywan-video-generation-api-reference

## OpenMontage Usage

### HappyWan video directly

```python
from tools.video.happywan_dashscope_video import HappyWanDashscopeVideo

tool = HappyWanDashscopeVideo()
plan = tool.dry_run({"prompt": "月光下屋顶上奔跑的小猫", "model_variant": "prime"})  # free, offline

result = tool.execute({
    "operation": "reference_to_video",
    "model_variant": "prime",
    "prompt": "视频 1 抱着图 2，在图 1 的椅子上弹奏一支舒缓的民谣",
    "reference_image_urls": [
        "projects/my-video/assets/images/chair.png",   # 图 1 (local file, inlined)
        "https://example.com/guitar.png",              # 图 2
    ],
    "reference_video_urls": ["https://example.com/musician.mp4"],  # 视频 1
    "reference_video_durations": [8],
    "resolution": "720p",
    "duration": 5,
    "output_path": "projects/my-video/assets/video/ballad.mp4",
})
```

Through `video_selector`, pass `preferred_tool: "happywan_dashscope_video"` plus `model_variant`. A bare `model: "happywan"` keeps routing to `happywan_fal_video`.

### Image via selector

```python
from tools.graphics.image_selector import ImageSelector

result = ImageSelector().execute({
    "preferred_provider": "dashscope",
    "prompt": "一只猫坐在沙发上",
    "output_path": "projects/my-video/assets/images/cat.png",
})
```

### TTS via selector

```python
from tools.audio.tts_selector import TTSSelector

result = TTSSelector().execute({
    "preferred_provider": "dashscope",
    "text": "如果 AI 真的会改变未来，普通人到底该怎么参与？",
    "voice": "Cherry",
    "output_path": "projects/my-video/assets/audio/narration.wav",
})
```

### ASR directly (word timestamps for subtitles)

```python
from tools.analysis.dashscope_asr import DashscopeAsr

result = DashscopeAsr().execute({
    "audio_url": "https://example.com/narration.wav",
    "output_path": "projects/my-video/assets/audio/transcription.json",
})

# result.data["words"] is a flat list of {text, begin_time_seconds, end_time_seconds}
```

## Recommended Workflow

1. **Image:** Generate a sample first. Check `prompt_extend: true` (default) — DashScope rewrites your prompt for better results. Disable if you need literal prompt adherence.
2. **TTS:** Generate a 10-15 second sample before full narration. Approve voice and pacing before committing to full generation.
3. **ASR:** Audio must be at a **publicly accessible URL**. Upload to any public host (S3, etc.) first. Local paths are rejected with a clear error.
4. **Subtitles:** Build from `result.data["words"]` — each word has `begin_time_seconds` and `end_time_seconds`. Group words into caption phrases by language semantics, not fixed character count.
5. **HappyWan video:** Run `dry_run` first, announce tool / model / cost status, then generate one short 720p sample before batching. Never resubmit after a timeout — query the returned `task_id`.

## Parameters

### Video (`happywan_dashscope_video`)
- `operation`: `text_to_video`, `image_to_video`, `reference_to_video`, `video_edit`, `video_extend` (inferred from the media when omitted)
- `model_variant`: `standard` (default, `happywan`), `prime`, `prime-us`
- `prompt`: Chinese or English, ≤ 25000 chars; required for `text_to_video`. Name references as 图 1 / 视频 1 / 音频 1 — numbered per type, in list order
- `reference_image_url` / `reference_image_path`: first frame; `end_image_url` / `end_image_path`: last frame (either or both)
- `reference_image_urls`, `reference_video_urls`, `reference_audio_urls` (+ `_paths` for images/audio): references
- `duration`: 2–45 whole seconds, or `-1` / `"auto"`; default `5`
- `resolution`: `480p` / `720p` (default) / `1080p`; `aspect_ratio`: default `adaptive`
- `audio`: default `true` (same price on or off); `watermark`: default `false`; `return_last_frame`; `output_format`: `mp4` / `mov`
- `price_per_second_usd`: optional USD override. Without it the published cn-beijing CNY tariff applies automatically for `happywan` / `happywan-prime` (USD via `DASHSCOPE_CNY_PER_USD`, default 7.2); other regions and `prime-us` are unquoted
- `task_action`: `generate` (default) / `create` / `query` with `task_id`

### Image (`dashscope_image`)
- `prompt` (required): text prompt
- `model`: default `qwen-image-2.0-pro`
- `size`: default `"1024*1024"` — **asterisk separator, not "x"**
- `n`: 1-6 images
- `negative_prompt`: things to avoid (max 500 chars)
- `prompt_extend`: default `true` — auto-rewrite prompt for better results
- `watermark`: default `false`
- `seed`: for reproducibility

### TTS (`dashscope_tts`)
- `text` (required): text to synthesize (max 600 chars for qwen3-tts-flash)
- `model`: default `qwen3-tts-flash`
- `voice`: default `"Cherry"` — other voices: `"Ethan"`, `"Chelsie"`, etc.
- `language_type`: default `"Auto"` — `"Chinese"`, `"English"`, `"Japanese"`, `"Korean"`
- `instructions`: natural language delivery instructions (only for `qwen3-tts-instruct-flash`)

### ASR (`dashscope_asr`)
- `audio_url` (required): **must be publicly accessible URL**
- `model`: `qwen3-asr-flash-filetrans` (only model that supports word timestamps)
- `language_hints`: default `["zh", "en"]`
- `enable_words`: default `true` — required for word-level timestamps
- `poll_interval_seconds`: default `5.0`
- `timeout_seconds`: default `300`

## Troubleshooting

- **Image size error:** Use `"W*H"` with asterisk, not `"WxH"`. Example: `"2048*2048"`.
- **TTS no audio URL:** Check `output.audio.url` — if empty, the model name or voice may be wrong.
- **ASR "file not accessible":** `audio_url` must be publicly reachable. DashScope servers fetch the file; local paths and auth-gated URLs don't work.
- **ASR poll timeout:** Increase `timeout_seconds` (default 300). Long audio files take longer to transcribe.
- **ASR no word timestamps:** Ensure `enable_words: true` and model is `qwen3-asr-flash-filetrans` (not the sync `qwen3-asr-flash`).
- **Auth error (401):** Verify `DASHSCOPE_API_KEY` is set. Use `Authorization: Bearer $KEY` header.
- **HappyWan unavailable:** All of `DASHSCOPE_API_KEY`, `DASHSCOPE_WORKSPACE_ID` and `DASHSCOPE_REGION` must be set; the workspace ID is the bare ID, and the region must be one of the six listed above.
- **HappyWan auth or model errors with a valid key:** The key, workspace and model must belong to the same region.
- **HappyWan local video rejected:** The API takes video only as a public or `oss://` URL. Images and wav/mp3 audio can be local.
- **HappyWan "mutually exclusive":** First/last frames cannot be mixed with `reference_*` media in one request.
- **HappyWan timeout or failed download:** The task may still finish and bill. Use `task_action: "query"` with the returned `task_id` (valid 24 h) and an `output_path`.
- **HappyWan cost is `unquoted`:** The built-in tariff covers only `cn-beijing` and `happywan` / `happywan-prime`. Elsewhere pass `price_per_second_usd` from your Model Studio console. On `task_action: "query"`, repeat `model_variant` if the response carries no model.
- **HappyWan cost is `official_cny_rate_but_usage_missing`:** The task's `usage` lacked `SR` or the input/output seconds split, so no charge is guessed. Check the Model Studio bill.

## Safety

Never print or write the API key to logs, metadata, patches, or project artifacts. `.env.example` should contain only empty variable names. The tool's `_safe_error()` method redacts the key from error messages. `happywan_dashscope_video` additionally masks the workspace ID, signed result-URL query strings and inline media, sends the key only to the validated workspace domain, and never follows redirects on authenticated requests.
