import itertools
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
import math
import re
import io
import operator
import os
import random
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, List
from urllib.parse import quote, quote_plus, urlencode, urlsplit, urlunsplit

import requests
from loguru import logger

from app.utils.request_logging import trace_http_call
from moviepy.video.io.VideoFileClip import VideoFileClip

from app.config import config
from app.models.schema import MaterialInfo, VideoAspect, VideoConcatMode
from app.services import (
    generation_progress,
    material_cache,
    material_history,
    material_upload,
    task_artifacts,
)
from app.utils import logging_utils, utils

# Thread-safe counter for API key rotation
_api_key_counter = 0
_api_key_lock = threading.Lock()

# A provider URL can point to an unexpectedly large object or never-ending stream.
# Short stock and generated clips should stay well below this conservative cap.
MAX_VIDEO_DOWNLOAD_BYTES = 512 * 1024 * 1024
# Un clip atascado no debe congelar el video: se abandona y se pasa al siguiente candidato.
MAX_VIDEO_DOWNLOAD_SECONDS = 600

# 默认保持串行，与旧版行为一致；有需要时可在配置中提高库存素材并发数。
_DEFAULT_MATERIAL_CONCURRENCY = 1


def _get_material_concurrency() -> int:
    try:
        concurrency = int(config.app.get("material_concurrency", _DEFAULT_MATERIAL_CONCURRENCY))
    except (TypeError, ValueError):
        concurrency = _DEFAULT_MATERIAL_CONCURRENCY
    return max(1, min(8, concurrency))


def _safe_public_url(value: Any) -> str | None:
    """
    只保留可公开展示的 HTTP(S) 页面地址，并移除查询参数和凭据。

    素材下载地址可能携带 API Key、签名 JWT 或临时 token。任务清单只需要
    帮助用户回到供应商的公开素材页，不应保存鉴权参数；用户信息形式的 URL
    同样拒绝，避免 ``https://user:pass@example.com`` 一类内容落盘。
    """
    if not isinstance(value, str) or not value.strip():
        return None

    try:
        parsed = urlsplit(value.strip())
    except ValueError:
        return None
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _creator_info(value: Any) -> dict[str, str] | None:
    """从不同供应商的作者结构中提取统一的公开字段。"""
    if isinstance(value, str) and value.strip():
        return {"name": value.strip()}
    if not isinstance(value, dict):
        return None

    creator: dict[str, str] = {}
    creator_id = value.get("id")
    creator_name = value.get("name") or value.get("username")
    creator_page = _safe_public_url(
        value.get("url") or value.get("profile_url") or value.get("profile_page")
    )
    if creator_id is not None:
        creator["id"] = str(creator_id)
    if creator_name:
        creator["name"] = str(creator_name)
    if creator_page:
        creator["profile_page"] = creator_page
    return creator or None


def _material_source_record(item: MaterialInfo, local_path: str) -> dict[str, Any]:
    """
    为成功下载的素材生成轻量来源记录。

    ``source_info`` 可能来自缓存，甚至来自外部构造的 ``MaterialInfo``，因此
    不能原样写入。这里按白名单重新构造，只保留公开页面、业务标识和尺寸，
    并只记录本地文件名，避免用户目录或 Docker 挂载路径进入任务文件。
    """
    source = item.source_info if isinstance(item.source_info, dict) else {}
    record: dict[str, Any] = {
        "provider": str(item.provider or source.get("provider") or ""),
        "local_file": Path(local_path).name,
        "duration": int(item.duration),
    }

    search_term = source.get("search_term")
    asset_id = source.get("asset_id")
    source_page = _safe_public_url(source.get("source_page"))
    if isinstance(search_term, str) and search_term.strip():
        record["search_term"] = search_term.strip()
    if asset_id not in (None, ""):
        record["asset_id"] = str(asset_id)
    if source_page:
        record["source_page"] = source_page

    creator = _creator_info(source.get("creator"))
    if creator:
        record["creator"] = creator

    raw_rendition = source.get("rendition")
    if isinstance(raw_rendition, dict):
        rendition = {}
        for field in ("id", "width", "height"):
            value = raw_rendition.get(field)
            if value not in (None, ""):
                rendition[field] = str(value) if field == "id" else value
        if rendition:
            record["rendition"] = rendition
    return record


def _persist_material_sources(
    task_id: str,
    material_sources: list[dict[str, Any]],
) -> None:
    """
    将当前实际下载成功的素材来源补充到任务清单。

    任务记录是辅助能力，不能改变视频下载函数的返回值，也不能因为写盘失败
    中断成片主流程。``patch_script_data`` 会负责原子替换和异常日志；这里仅在
    成功后记录数量，便于确认任务追溯信息是否已经落盘。
    """
    try:
        saved = task_artifacts.patch_script_data(
            task_id,
            material_sources=material_sources,
        )
        if saved:
            logger.info(
                f"saved material source records: "
                f"task_id={task_id}, count={len(material_sources)}"
            )
        material_history.mark_used(material_sources)
    except Exception as exc:
        # task_artifacts 自身已经按失败降级设计，这里仍保留最后一道隔离，
        # 防止未来实现调整或目录解析异常意外影响素材下载返回值。
        logger.warning(
            "failed to persist material source records: "
            f"task_id={task_id}, error={type(exc).__name__}, detail={exc}"
        )


def _get_tls_verify() -> bool:
    # 默认开启 TLS 证书校验，防止素材搜索和下载过程被中间人篡改。
    # 仅在企业代理、自签证书等明确需要的场景下，允许用户通过
    # `config.toml` 显式设置 `tls_verify = false` 临时关闭。
    tls_verify = config.app.get("tls_verify", True)
    if isinstance(tls_verify, str):
        tls_verify = tls_verify.strip().lower() not in ("0", "false", "no", "off")

    if not tls_verify:
        logger.warning(
            "TLS certificate verification is disabled by config.app.tls_verify=false. "
            "Only use this in trusted proxy environments."
        )

    return bool(tls_verify)


def get_api_key(cfg_key: str):
    api_keys = config.app.get(cfg_key)
    if not api_keys:
        raise ValueError(
            f"\n\n##### {cfg_key} is not set #####\n\n"
            f"Please set it in the config.toml file: {config.config_file}\n"
        )

    # if only one key is provided, return it
    if isinstance(api_keys, str):
        return api_keys

    global _api_key_counter
    with _api_key_lock:
        _api_key_counter += 1
        return api_keys[_api_key_counter % len(api_keys)]


def _redact_secret(message: str, secret: str) -> str:
    """
    对即将写入日志的异常文本做最小范围脱敏。

    requests 的连接异常可能包含完整请求 URL，而 Pixabay API Key 通过查询
    参数传递。这里同时替换原始值和 URL 编码值，既保留网络错误信息用于排查，
    又避免密钥进入日志文件。
    """
    safe_message = str(message)
    if not secret:
        return safe_message

    safe_message = safe_message.replace(secret, "***")
    encoded_secret = quote_plus(secret)
    if encoded_secret != secret:
        safe_message = safe_message.replace(encoded_secret, "***")
    return safe_message


def _redact_request_error(error: Exception, *secrets: str) -> str:
    """
    保留网络异常的可排查信息，同时移除 API Key 和代理凭据。

    直接只记录异常类型会丢失 DNS、证书、超时等关键上下文；直接记录原始异常
    又可能回显完整请求 URL。统一入口可以让三个素材供应商使用相同脱敏规则。
    """
    safe_message = str(error)
    for secret in secrets:
        safe_message = _redact_secret(safe_message, str(secret or ""))
    for proxy_url in config.proxy.values():
        safe_message = _redact_secret(safe_message, str(proxy_url))
    return safe_message


def _is_cloudflare_challenge(response: requests.Response) -> bool:
    """
    识别 Cloudflare 返回的 HTML Challenge，而不是把它当成 Pixabay JSON。

    Cloudflare 通常会设置 `cf-mitigated: challenge`；部分部署只返回带有
    "Just a moment" 或 challenge-platform 的 HTML，因此保留内容特征兜底。
    响应正文仅在内存中判断，不写入日志，避免记录无价值的大段 HTML。
    """
    headers = getattr(response, "headers", {}) or {}
    if str(headers.get("cf-mitigated", "")).lower() == "challenge":
        return True

    content_type = str(headers.get("content-type", "")).lower()
    if "text/html" not in content_type:
        return False

    body = str(getattr(response, "text", "")).lower()
    return "just a moment" in body or "/cdn-cgi/challenge-platform/" in body


def _stock_search_results(
    provider: str, response: Any, results_key: str
) -> list | None:
    """
    Return the result list of a Pexels or Coverr search response.

    When the search failed, log why and return None. As in the Pixabay search,
    the log gets the status and content type but not the response body, and a
    401 names the setting that holds the rejected key.
    """
    status_code = int(getattr(response, "status_code", 200))
    headers = getattr(response, "headers", {}) or {}
    content_type = str(headers.get("content-type", "")) or "unknown"
    if status_code == 401:
        logger.error(
            f"{provider} rejected the API key: status=401. "
            f"Check {provider}_api_keys in config.toml."
        )
        return None
    if status_code == 429:
        logger.error(
            f"{provider} API rate limit exceeded: "
            f"status=429, retry_after={headers.get('retry-after') or 'unknown'}"
        )
        return None
    if status_code >= 400:
        logger.error(
            f"{provider} search request failed: "
            f"status={status_code}, content_type={content_type}"
        )
        return None
    try:
        body = response.json()
    except ValueError:
        logger.error(
            f"{provider} returned an unexpected non-JSON response: "
            f"status={status_code}, content_type={content_type}"
        )
        return None
    if not isinstance(body, dict) or not isinstance(body.get(results_key), list):
        logger.error(f"{provider} video search returned an unsupported response")
        return None
    return body[results_key]


def _matches_video_aspect(
    width: Any,
    height: Any,
    video_aspect: VideoAspect,
    *,
    is_vertical: Any = None,
) -> bool:
    """
    判断远端素材是否与目标画面方向一致。

    Pexels、Pixabay 和 Coverr 的响应字段并不统一，因此先使用宽高做可靠判断；
    Coverr 部分历史响应缺少尺寸时，再使用明确的 ``is_vertical`` 布尔值兜底。
    无法确认方向的素材直接跳过，避免竖屏任务混入横屏素材并在成片中产生黑边。
    """
    aspect = VideoAspect(video_aspect)
    try:
        normalized_width = int(float(width))
        normalized_height = int(float(height))
    except (OverflowError, TypeError, ValueError):
        normalized_width = 0
        normalized_height = 0

    if normalized_width > 0 and normalized_height > 0:
        if aspect == VideoAspect.portrait:
            return normalized_height > normalized_width
        if aspect == VideoAspect.landscape:
            return normalized_width > normalized_height
        return normalized_width == normalized_height

    if isinstance(is_vertical, bool) and aspect != VideoAspect.square:
        return is_vertical == (aspect == VideoAspect.portrait)
    return False


def _filter_materials_by_aspect(
    items: List[MaterialInfo],
    video_aspect: VideoAspect,
) -> List[MaterialInfo]:
    """
    对缓存结果再次校验方向。

    素材搜索缓存最长保留 24 小时，升级前写入的缓存可能包含方向不匹配的素材。
    在统一缓存入口过滤可以让修复立即生效，也能防御第三方 Provider 或旧缓存
    遗漏远端筛选。无法读取 rendition 尺寸的旧条目按未验证处理并跳过。
    """
    aspect = VideoAspect(video_aspect)
    if aspect == VideoAspect.square:
        # Pixabay 和 Coverr 很少提供原生方形素材。方形输出沿用既有行为，
        # 接受可用候选并交给视频合成阶段裁剪，避免升级后 1:1 任务无素材。
        return list(items)

    filtered_items = []
    for item in items:
        source_info = item.source_info if isinstance(item.source_info, dict) else {}
        rendition = source_info.get("rendition")
        rendition = rendition if isinstance(rendition, dict) else {}
        if _matches_video_aspect(
            rendition.get("width"),
            rendition.get("height"),
            aspect,
        ):
            filtered_items.append(item)
    return filtered_items


# Pexels y Pixabay buscan por cualquier palabra del término: con «infrared stretched light
# space» devolvían una autopista o un aparcamiento. Si el término es del espacio, el vídeo
# tiene que serlo también según su título (Pexels) o sus etiquetas (Pixabay).
_SPACE_THEME = re.compile(
    r"\b(space|galax|stars?\b|starry|starfield|nebula|planet|cosmic|cosmos|universe|astronom|"
    r"astronaut|telescope|rocket|orbit|satellite|moon|lunar|sun\b|solar|eclipse|earth|globe|"
    r"milky|comet|asteroid|meteor|aurora|mars\b|jupiter|saturn|shuttle|spacecraft|spaceship|"
    r"black.hole|supernova|celestial|constellation|deep.field|interstellar|quasar|pulsar)"
)


def _off_theme(search_term: str, description: str) -> bool:
    """True si el término es del espacio y la descripción del vídeo no lo es."""
    if not description or not _SPACE_THEME.search(search_term.lower()):
        return False
    return not _SPACE_THEME.search(description.lower().replace("-", " "))


def search_videos_pexels(
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect = VideoAspect.portrait,
) -> List[MaterialInfo]:
    aspect = VideoAspect(video_aspect)
    video_width, video_height = aspect.to_resolution()
    api_key = get_api_key("pexels_api_keys")
    headers = {
        "Authorization": api_key,
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36",
    }
    # Build URL
    # 80 es el máximo de Pexels: más candidatos para no repetir clips entre videos.
    params = {"query": search_term, "per_page": 80}
    if aspect != VideoAspect.square:
        params["orientation"] = aspect.name
    query_url = f"https://api.pexels.com/v1/videos/search?{urlencode(params)}"
    logger.info(f"searching videos on pexels: term={search_term!r}")

    try:
        r = trace_http_call(
            "GET", requests.get,
            query_url,
            headers=headers,
            proxies=config.proxy,
            verify=_get_tls_verify(),
            timeout=(30, 60),
        )
        videos = _stock_search_results("pexels", r, "videos")
        if videos is None:
            return []
        video_items = []
        # loop through each video in the result
        for v in videos:
            if not isinstance(v, dict):
                continue
            # La URL de Pexels lleva el título: /video/orbiting-spacecraft-near-...-123/
            slug = str(v.get("url") or "").rstrip("/").rsplit("/", 1)[-1]
            if _off_theme(search_term, slug):
                continue
            duration = v.get("duration")
            # check if video has desired minimum duration
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration < minimum_duration
            ):
                continue
            video_files = v.get("video_files")
            if not isinstance(video_files, list):
                continue
            # Prefer the smallest rendition that can fill the output canvas.
            # Square output can crop either orientation, as other providers do.
            renditions = []
            for video in video_files:
                if not isinstance(video, dict):
                    continue
                try:
                    w = int(video.get("width"))
                    h = int(video.get("height"))
                except (OverflowError, TypeError, ValueError):
                    continue
                video_url = video.get("link")
                if not isinstance(video_url, str) or not video_url:
                    continue
                if (
                    (aspect == VideoAspect.square or _matches_video_aspect(w, h, aspect))
                    and w >= video_width
                    and h >= video_height
                ):
                    renditions.append((w * h, video, w, h, video_url))
            if renditions:
                _, video, w, h, video_url = min(renditions, key=lambda candidate: candidate[0])
                item = MaterialInfo()
                item.provider = "pexels"
                item.url = video_url
                item.duration = duration
                item.source_info = {
                    "provider": "pexels",
                    "search_term": search_term,
                    "asset_id": (
                        str(v.get("id")) if v.get("id") is not None else None
                    ),
                    "source_page": _safe_public_url(v.get("url")),
                    "creator": _creator_info(v.get("user")),
                    "rendition": {
                        "id": (
                            str(video.get("id"))
                            if video.get("id") is not None
                            else None
                        ),
                        "width": w,
                        "height": h,
                    },
                }
                video_items.append(item)
        return video_items
    except Exception as e:
        logger.error(
            "pexels video search failed: "
            f"error={type(e).__name__}, detail={_redact_request_error(e, api_key)}"
        )

    return []


def _pixabay_rendition_area(rendition: tuple[str, Any]) -> float:
    """Sort key for the files of a Pixabay video: pixel count, malformed last."""
    _, video = rendition
    try:
        return int(video["width"]) * int(video["height"])
    except (KeyError, OverflowError, TypeError, ValueError):
        return math.inf


def search_videos_pixabay(
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect = VideoAspect.portrait,
) -> List[MaterialInfo]:
    aspect = VideoAspect(video_aspect)

    video_width, video_height = aspect.to_resolution()

    api_key = get_api_key("pixabay_api_keys")
    # Build URL
    params = {
        "q": search_term,
        "video_type": "all",  # Accepted values: "all", "film", "animation"
        "per_page": 100,
        "key": api_key,
    }
    query_url = f"https://pixabay.com/api/videos/?{urlencode(params)}"
    logger.info(
        f"searching videos on pixabay: term={search_term!r}, "
        f"proxy_enabled={bool(config.proxy)}"
    )

    try:
        r = trace_http_call(
            "GET", requests.get,
            query_url, proxies=config.proxy, verify=_get_tls_verify(), timeout=(30, 60)
        )
        status_code = int(getattr(r, "status_code", 200))
        headers = getattr(r, "headers", {}) or {}
        content_type = str(headers.get("content-type", ""))
        retry_after = headers.get("retry-after")
        cf_ray = headers.get("cf-ray")

        if _is_cloudflare_challenge(r):
            logger.error(
                "pixabay search was blocked by a Cloudflare challenge: "
                f"status={status_code}, cf_ray={cf_ray or 'unknown'}. "
                "Check the server network or proxy, or use Pexels/Coverr instead."
            )
            return []

        if status_code == 429:
            logger.error(
                "pixabay API rate limit exceeded: "
                f"status=429, retry_after={retry_after or 'unknown'}"
            )
            return []

        if status_code >= 400:
            logger.error(
                "pixabay search request failed: "
                f"status={status_code}, content_type={content_type or 'unknown'}"
            )
            return []

        try:
            response = r.json()
        except ValueError:
            logger.error(
                "pixabay returned an unexpected non-JSON response: "
                f"status={status_code}, content_type={content_type or 'unknown'}"
            )
            return []

        video_items = []
        if not isinstance(response, dict) or not isinstance(
            response.get("hits"), list
        ):
            logger.error("pixabay video search returned an unsupported response")
            return video_items
        videos = response["hits"]
        # loop through each video in the result
        for v in videos:
            if not isinstance(v, dict):
                continue
            if _off_theme(search_term, str(v.get("tags") or "")):
                continue
            duration = v.get("duration")
            # check if video has desired minimum duration
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration < minimum_duration
            ):
                continue
            video_files = v.get("videos")
            if not isinstance(video_files, dict):
                continue
            # Pixabay lists large (usually 3840x2160) before medium (usually
            # 1920x1080). As for Pexels, try the files from the smallest up and
            # keep the first that fills the output: a larger file only takes
            # longer to download and decode before it is scaled down.
            for video_type, video in sorted(
                video_files.items(), key=_pixabay_rendition_area
            ):
                if not isinstance(video, dict):
                    continue
                try:
                    w = int(video["width"])
                    h = int(video["height"])
                except (KeyError, OverflowError, TypeError, ValueError):
                    continue
                video_url = video.get("url")
                if not isinstance(video_url, str) or not video_url:
                    continue
                # Pixabay 很少返回原生方形视频；1:1 输出继续接受满足分辨率的
                # 候选并由合成阶段裁剪。横竖屏则必须严格匹配目标方向。
                orientation_matches = aspect == VideoAspect.square or (
                    _matches_video_aspect(w, h, aspect)
                )
                if orientation_matches and w >= video_width and h >= video_height:
                    item = MaterialInfo()
                    item.provider = "pixabay"
                    item.url = video_url
                    item.duration = duration
                    item.source_info = {
                        "provider": "pixabay",
                        "search_term": search_term,
                        "asset_id": (
                            str(v.get("id")) if v.get("id") is not None else None
                        ),
                        "source_page": _safe_public_url(v.get("pageURL")),
                        "creator": _creator_info(
                            {
                                "id": v.get("user_id"),
                                "name": v.get("user"),
                            }
                        ),
                        "rendition": {
                            "id": video_type,
                            "width": w,
                            "height": video.get("height"),
                        },
                    }
                    video_items.append(item)
                    break
        return video_items
    except Exception as e:
        error_message = _redact_request_error(e, api_key)
        logger.error(
            "pixabay search request failed: "
            f"error={type(e).__name__}, detail={error_message}"
        )

    return []


def search_videos_coverr(
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect = VideoAspect.portrait,
) -> List[MaterialInfo]:
    """
    Coverr (https://coverr.co) - free HD/4K stock videos,
    subject to Coverr license terms (https://coverr.co/license).

    Coverr API notes (based on official docs at api.coverr.co/docs/):
      - 鉴权: Authorization: Bearer <api_key>
      - 搜索端点: GET /videos?query=...,响应结构 {"hits": [...], ...}
      - 加 ?urls=true 在搜索响应里直接返回 mp4 直链
      - URL 是 signed JWT(绑定 API key,无过期时间)
      - Coverr 支持通过 filter=is_vertical:true/false 筛选横竖屏素材；
        响应返回后仍根据 max_width/max_height 或 is_vertical 做本地校验
      - duration 字段同时存在 number 和 string 两种形态,本函数都接受

    本函数使用 urls.mp4_download 字段作为下载地址 —— 按 Coverr 官方文档
    (https://api.coverr.co/docs/videos/#download-a-video) 的说法,
    GET 这个 URL 本身就被 Coverr 当作一次合法的 download 事件计入统计,
    无需再调用 PATCH /videos/:id/stats/downloads。
    """
    aspect = VideoAspect(video_aspect)
    api_key = get_api_key("coverr_api_keys")
    headers = {"Authorization": f"Bearer {api_key}"}
    params = {
        "query": search_term,
        "page_size": 20,
        "urls": "true",
        "sort": "popular",
    }
    # 服务端方向筛选可以直接从完整搜索结果中返回目标素材，避免先取热门结果再
    # 本地过滤导致竖屏候选为空。方形素材没有对应布尔条件，继续依赖本地宽高校验。
    if aspect == VideoAspect.portrait:
        params["filter"] = "is_vertical:true"
    elif aspect == VideoAspect.landscape:
        params["filter"] = "is_vertical:false"
    query_url = f"https://api.coverr.co/videos?{urlencode(params)}"
    logger.info(f"searching videos on coverr: term={search_term!r}")

    try:
        r = trace_http_call(
            "GET", requests.get,
            query_url,
            headers=headers,
            proxies=config.proxy,
            verify=_get_tls_verify(),
            timeout=(30, 60),
        )
        hits = _stock_search_results("coverr", r, "hits")
        if hits is None:
            return []
        video_items: List[MaterialInfo] = []

        for v in hits:
            if not isinstance(v, dict):
                continue
            # duration 在不同响应里可能是 number(11.625) 或 string("10.500000")
            try:
                duration = int(float(v.get("duration") or 0))
            except (OverflowError, TypeError, ValueError):
                continue
            if duration < minimum_duration:
                continue

            video_id = v.get("id")
            urls = v.get("urls")
            if not isinstance(urls, dict):
                continue
            mp4_download_url = urls.get("mp4_download")
            if (
                not video_id
                or not isinstance(mp4_download_url, str)
                or not mp4_download_url
            ):
                continue
            if aspect != VideoAspect.square and not _matches_video_aspect(
                v.get("max_width"),
                v.get("max_height"),
                aspect,
                is_vertical=v.get("is_vertical"),
            ):
                continue

            item = MaterialInfo()
            item.provider = "coverr"
            item.url = mp4_download_url
            item.duration = duration
            item.source_info = {
                "provider": "coverr",
                "search_term": search_term,
                "asset_id": str(video_id),
                "source_page": _safe_public_url(v.get("canonical_url") or v.get("url")),
                "creator": _creator_info(v.get("creator") or v.get("author")),
                "rendition": {
                    "id": "mp4_download",
                    "width": v.get("max_width"),
                    "height": v.get("max_height"),
                },
            }
            video_items.append(item)
        return video_items
    except Exception as e:
        logger.error(
            "coverr video search failed: "
            f"error={type(e).__name__}, detail={_redact_request_error(e, api_key)}"
        )

    return []


# requests 流式下载期间不产生任何日志。慢速网络下单个 4K 素材要下载数分钟，
# 任务看起来像卡死。超过这个间隔仍未下完时记录已下载大小和速度；间隔内
# 完成的小文件不产生额外日志，避免刷屏。
_DOWNLOAD_HEARTBEAT_SECONDS = 15.0
_BYTES_PER_MEGABYTE = 1024 * 1024


def _describe_download_progress(
    downloaded_bytes: int, declared_size: int, elapsed_seconds: float
) -> str:
    """把下载进度整理成一段日志文字；服务器未声明大小时不给百分比。"""
    downloaded_mb = downloaded_bytes / _BYTES_PER_MEGABYTE
    speed = downloaded_mb / elapsed_seconds if elapsed_seconds > 0 else 0.0
    if declared_size > 0:
        percent = min(100, round(downloaded_bytes * 100 / declared_size))
        return (
            f"{downloaded_mb:.1f} of {declared_size / _BYTES_PER_MEGABYTE:.1f} MB "
            f"({percent}%), {speed:.2f} MB/s"
        )
    return f"{downloaded_mb:.1f} MB, {speed:.2f} MB/s"


def _is_valid_video_file(video_path: str) -> bool:
    """Return whether a video satisfies the cache publication contract."""
    clip = None
    try:
        # Decode the complete stream first. Unlike MoviePy's metadata probe,
        # this validator distinguishes confirmed bad media from an FFmpeg
        # execution failure through MaterialUploadError/MaterialServiceError.
        material_upload._validate_video(video_path)
    except material_upload.MaterialServiceError:
        raise
    except material_upload.MaterialUploadError as exc:
        logger.warning(f"invalid video file: {video_path} => {str(exc)}")
        return False
    except Exception as exc:
        raise material_upload.MaterialServiceError(
            "unexpected failure while validating video content"
        ) from exc

    try:
        clip = VideoFileClip(video_path)
        duration = clip.duration
        fps = clip.fps
        return bool(duration > 0 and fps > 0)
    except Exception as exc:
        # Complete decoding already succeeded. A MoviePy failure at this point
        # is an unavailable metadata probe (for example, its configured FFmpeg
        # executable is missing), not proof that the cached bytes are corrupt.
        raise material_upload.MaterialServiceError(
            "failed to probe video metadata"
        ) from exc
    finally:
        if clip is not None:
            try:
                clip.close()
            except Exception as close_error:
                logger.warning(
                    f"failed to close video clip: {video_path}, "
                    f"error: {str(close_error)}"
                )


def save_video(
    video_url: str,
    save_dir: str = "",
    request_headers: dict[str, str] | None = None,
    *,
    resolve_url: Callable[[], str] | None = None,
) -> str:
    generation_progress.downloading()
    if not save_dir:
        save_dir = utils.storage_dir("cache_videos")

    os.makedirs(save_dir, exist_ok=True)
    if _is_still_image_url(video_url):
        return _save_still_image_clip(video_url, save_dir)

    # Query parameters can identify the asset itself (for example,
    # /download?file_id=123). Dropping the query makes unrelated paid videos
    # share one cache entry and silently reuse the first scene. Fragments are
    # not sent in HTTP requests, so they do not affect the downloaded bytes.
    url_hash = utils.md5(video_url.split("#", 1)[0])
    video_id = f"vid-{url_hash}"
    video_path = f"{save_dir}/{video_id}.mp4"

    # A nonempty path can still be a truncated file left by an older release,
    # a manual copy, or storage corruption. Validate it before declaring a hit
    # so the cache can repair itself instead of failing on every later render.
    try:
        cached_stat = os.stat(video_path)
    except FileNotFoundError:
        cached_stat = None
    if cached_stat is not None and cached_stat.st_size > 0:
        generation_progress.verifying()
        try:
            cached_video_is_valid = _is_valid_video_file(video_path)
        except material_upload.MaterialServiceError as exc:
            # Do not destroy the only local copy because the validation service
            # is temporarily unavailable. Reusing the existing nonempty cache
            # preserves the pre-validation behavior and avoids an unrecoverable
            # download attempt when a signed source URL has expired.
            logger.warning(
                f"video cache validation unavailable; preserving existing file: "
                f"{video_path} => {str(exc)}"
            )
            return video_path
        if cached_video_is_valid:
            logger.info(f"video already exists: {video_path}")
            return video_path

        logger.warning(f"discarding invalid cached video: {video_path}")
        try:
            current_stat = os.stat(video_path)
            cached_identity = (
                cached_stat.st_dev,
                cached_stat.st_ino,
                cached_stat.st_size,
                cached_stat.st_mtime_ns,
            )
            current_identity = (
                current_stat.st_dev,
                current_stat.st_ino,
                current_stat.st_size,
                current_stat.st_mtime_ns,
            )
            # Do not delete a valid replacement published by another worker
            # while this process was validating the stale entry.
            if current_identity == cached_identity:
                os.remove(video_path)
        except FileNotFoundError:
            pass

    # 付费素材使用稳定标识查本地缓存，只有缓存缺失才调用会扣费的取链接口。
    download = requests.get
    if resolve_url is not None:
        video_url = resolve_url()
    else:
        # 爱给网的临时地址完整保留用于下载，跳过诊断日志里的 URL 字段。
        download = partial(trace_http_call, "GET", download)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
    }
    if request_headers:
        headers.update(request_headers)

    # A nonempty file is treated as a cache hit above. Keep the final path
    # unpublished until the complete download has passed media validation, so a
    # failed download cannot poison this or another concurrent task's cache.
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{video_id}-",
            suffix=".mp4",
            dir=save_dir,
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name
            with download(
                video_url,
                headers=headers,
                proxies=config.proxy,
                verify=_get_tls_verify(),
                timeout=(60, 240),
                stream=True,
            ) as response:
                response.raise_for_status()
                headers = getattr(response, "headers", {}) or {}
                try:
                    declared_size = int(headers.get("Content-Length", ""))
                except (TypeError, ValueError):
                    declared_size = 0
                if declared_size > MAX_VIDEO_DOWNLOAD_BYTES:
                    raise ValueError("video download exceeds 512 MB limit")

                downloaded_bytes = 0
                started_at = time.monotonic()
                last_report_at = started_at
                # Trozos pequeños: un servidor que manda bytes con cuentagotas no
                # dispara el timeout de lectura, pero así se revisa el plazo total.
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if time.monotonic() - started_at > MAX_VIDEO_DOWNLOAD_SECONDS:
                        raise TimeoutError(
                            f"video download took longer than {MAX_VIDEO_DOWNLOAD_SECONDS} s"
                        )
                    if chunk:
                        downloaded_bytes += len(chunk)
                        if downloaded_bytes > MAX_VIDEO_DOWNLOAD_BYTES:
                            raise ValueError("video download exceeds 512 MB limit")
                        temp_file.write(chunk)
                        now = time.monotonic()
                        if now - last_report_at >= _DOWNLOAD_HEARTBEAT_SECONDS:
                            last_report_at = now
                            generation_progress.downloading(downloaded_bytes, declared_size)
                            # 只记录缓存文件名：下载地址可能带签名或密钥。
                            logger.info(
                                f"downloading video {video_id}.mp4: "
                                + _describe_download_progress(
                                    downloaded_bytes,
                                    declared_size,
                                    now - started_at,
                                )
                            )

        if os.path.getsize(temp_path) == 0:
            return ""

        generation_progress.verifying()
        if not _is_valid_video_file(temp_path):
            return ""

        os.replace(temp_path, video_path)
        temp_path = ""
        return video_path
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except FileNotFoundError:
                pass
            except OSError as remove_error:
                logger.warning(
                    f"failed to remove temporary video file: {temp_path}, "
                    f"error: {str(remove_error)}"
                )


def _search_videos_with_cache(
    provider: str,
    search_videos: Callable[..., List[MaterialInfo]],
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect,
) -> List[MaterialInfo]:
    """
    统一处理三个在线素材源的 24 小时搜索缓存。

    缓存只包裹搜索 API，不改变后续视频下载与去重逻辑。远端返回空列表时不写
    缓存，因为现有 provider 接口使用空列表同时表示“没有结果”和“请求失败”；
    在两者尚未拆分为明确结果类型前，宁可下次重试，也不能把临时故障缓存一天。
    """
    cache_args = {
        "provider": provider,
        "search_term": search_term,
        "minimum_duration": minimum_duration,
        "video_aspect": video_aspect,
    }

    def load_cache_safely() -> List[MaterialInfo] | None:
        try:
            return material_cache.load_material_search_cache(**cache_args)
        except Exception as exc:
            # 缓存是可选优化，任何缓存实现异常都必须按未命中处理，不能阻断
            # Pexels、Pixabay 或 Coverr 的正常远端搜索。
            logger.warning(
                "material search cache read failed, continue with remote search: "
                f"provider={provider}, error={type(exc).__name__}, detail={exc}"
            )
            return None

    def load_matching_cache() -> tuple[List[MaterialInfo] | None, int]:
        cached_items = load_cache_safely()
        if cached_items is None:
            return None, 0

        filtered_cached_items = _filter_materials_by_aspect(
            cached_items,
            video_aspect,
        )
        ignored_count = len(cached_items) - len(filtered_cached_items)
        if ignored_count:
            # 旧版本缓存可能混入其它方向的素材。即使仍有少量可用条目，也要刷新
            # 完整候选集，否则在缓存有效期内会反复使用同一批少量视频。
            return None, ignored_count
        return filtered_cached_items, 0

    cached_items, ignored_count = load_matching_cache()
    if cached_items is not None:
        return cached_items
    if ignored_count:
        logger.info(
            "material search cache contains mismatched orientations, "
            f"refresh from provider: provider={provider}, term={search_term!r}, "
            f"ignored={ignored_count}"
        )

    cache_lock = material_cache.get_material_search_cache_lock(**cache_args)
    with cache_lock:
        # 等待相同搜索条件的线程完成后再次读取，避免多个 API 任务在首次缓存
        # 未命中时同时请求远端，降低第三方接口限流和风控触发概率。
        cached_items, _ = load_matching_cache()
        if cached_items is not None:
            return cached_items

        items = search_videos(
            search_term=search_term,
            minimum_duration=minimum_duration,
            video_aspect=video_aspect,
        )
        # Provider 正常会写入当前关键词，但测试替身、第三方扩展或旧实现可能
        # 遗漏或携带错误值。缓存读取会根据缓存键恢复该字段，因此远端结果也在
        # 同一入口校正，保证首次搜索与缓存命中的任务来源记录保持一致。
        for item in items:
            if isinstance(item.source_info, dict):
                item.source_info = dict(item.source_info)
                item.source_info["search_term"] = search_term
        if items:
            try:
                material_cache.save_material_search_cache(
                    **cache_args,
                    items=items,
                )
            except Exception as exc:
                logger.warning(
                    "material search cache write failed, use remote results: "
                    f"provider={provider}, error={type(exc).__name__}, detail={exc}"
                )
        return items


def _search_terms_in_parallel(
    search_terms: List[str],
    search_videos: Callable[[str, int, VideoAspect], List[MaterialInfo]],
    minimum_duration: int,
    video_aspect: VideoAspect,
) -> list[tuple[str, List[MaterialInfo]]]:
    """并行搜索关键词，失败的关键词返回空结果，不阻断其它素材。"""
    if not search_terms:
        return []

    workers = min(_get_material_concurrency(), len(search_terms))
    if workers == 1:
        results = []
        for search_term in search_terms:
            try:
                items = search_videos(
                    search_term=search_term,
                    minimum_duration=minimum_duration,
                    video_aspect=video_aspect,
                )
            except Exception as exc:
                logger.error(
                    "failed to search material videos: "
                    f"search_term={search_term!r}, "
                    f"error={type(exc).__name__}, detail={exc}"
                )
                items = []
            logger.info(f"found {len(items)} videos for '{search_term}'")
            results.append((search_term, items))
        return results

    futures = {}
    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="material-search",
    ) as executor:
        for search_term in search_terms:
            futures[executor.submit(
                copy_context().run,
                logging_utils.bind_log_scope(search_videos),
                search_term,
                minimum_duration,
                video_aspect,
            )] = search_term

        results = []
        for future in futures:
            search_term = futures[future]
            try:
                items = future.result()
            except Exception as exc:
                logger.error(
                    "failed to search material videos: "
                    f"search_term={search_term!r}, "
                    f"error={type(exc).__name__}, detail={exc}"
                )
                items = []
            logger.info(f"found {len(items)} videos for '{search_term}'")
            results.append((search_term, items))
        return results


def _report_material_downloaded(
    position: int,
    total: int,
    item: MaterialInfo,
    saved_video_path: str,
    on_downloaded: Callable[[MaterialInfo], None] | None,
) -> None:
    """
    记录一个素材已下载完成，并通知调用方更新进度。

    始终在发起下载的线程里调用，逐文件日志和进度更新不依赖下载并发数。
    """
    description = os.path.basename(saved_video_path)
    try:
        size_mb = os.path.getsize(saved_video_path) / _BYTES_PER_MEGABYTE
        description += f" ({size_mb:.1f} MB)"
    except OSError:
        # 文件大小只是辅助信息，读不到时不影响下载结果。
        pass
    logger.info(f"downloaded material {position}/{total}: {description}")
    if on_downloaded is None:
        return
    try:
        on_downloaded(item)
    except Exception as exc:
        # 进度只是展示信息。回调失败（例如状态后端暂时不可用）不能让已经
        # 成功下载的素材作废，更不能中断整个任务。
        logger.warning(
            "failed to report material download progress: "
            f"error={type(exc).__name__}, detail={exc}"
        )


def _first_clip_duration(
    item: MaterialInfo, max_clip_duration: int, clip_speed: float
) -> float:
    """
    Return the seconds of the final video that the first clip of a stock video fills.

    combine_videos() cuts each clip from ``max_clip_duration * clip_speed`` seconds
    of the source and plays it at ``clip_speed``. A video shorter than that is a
    single clip of ``item.duration / clip_speed`` seconds: at 2x, a 6 s video fills
    3 s, not a whole 5 s clip. Both concat modes play one clip of every video
    before they play a second clip of any video.
    """
    return min(max_clip_duration, item.duration / clip_speed)


def _covered_duration_reporter(
    progress_callback: Callable[[float], None] | None,
    required_duration: float,
    max_clip_duration: int,
    clip_speed: float = 1.0,
) -> Callable[[MaterialInfo], None] | None:
    """
    生成逐素材回调：把“已覆盖的配音时长”换算成 0~1 的下载进度。

    口径与下载循环的停止条件一致——每个素材最多贡献一个片段时长，覆盖到
    所需时长即完成，因此超出部分封顶为 1.0。没有进度回调时返回 None。
    """
    if progress_callback is None:
        return None
    covered_duration = 0.0

    def report(item: MaterialInfo) -> None:
        nonlocal covered_duration
        covered_duration += _first_clip_duration(item, max_clip_duration, clip_speed)
        fraction = 1.0
        if required_duration > 0:
            fraction = min(1.0, covered_duration / required_duration)
        progress_callback(fraction)

    return report


def _download_materials_in_parallel(
    materials: List[tuple[str, MaterialInfo]],
    material_directory: str,
    on_downloaded: Callable[[MaterialInfo], None] | None = None,
) -> list[tuple[str, MaterialInfo, str]]:
    """
    并行下载一轮素材，保留调用方传入的候选顺序。

    每个素材下载成功后记录一条日志并调用 ``on_downloaded``，调用方据此更新
    任务进度。回调和日志都发生在调用本函数的线程里。
    """
    if not materials:
        return []

    total = len(materials)
    workers = min(_get_material_concurrency(), total)
    if workers == 1:
        downloaded = []
        for position, (search_term, item) in enumerate(materials, start=1):
            try:
                saved_video_path = save_video(
                    video_url=item.url,
                    save_dir=material_directory,
                )
            except Exception as exc:
                logger.error(
                    "failed to download material video: "
                    f"provider={item.provider}, "
                    f"error={type(exc).__name__}, "
                    f"detail={_redact_request_error(exc, item.url)}"
                )
                continue
            if saved_video_path:
                downloaded.append((search_term, item, saved_video_path))
                _report_material_downloaded(
                    position, total, item, saved_video_path, on_downloaded
                )
        return downloaded

    futures = {}
    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="material-download",
    ) as executor:
        for search_term, item in materials:
            futures[executor.submit(
                copy_context().run,
                logging_utils.bind_log_scope(save_video),
                item.url,
                material_directory,
            )] = (search_term, item)

        downloaded = []
        for position, future in enumerate(futures, start=1):
            search_term, item = futures[future]
            try:
                saved_video_path = future.result()
            except Exception as exc:
                logger.error(
                    "failed to download material video: "
                    f"provider={item.provider}, "
                    f"error={type(exc).__name__}, "
                    f"detail={_redact_request_error(exc, item.url)}"
                )
                continue
            if saved_video_path:
                downloaded.append((search_term, item, saved_video_path))
                _report_material_downloaded(
                    position, total, item, saved_video_path, on_downloaded
                )
        return downloaded


def _select_materials_until_duration(
    materials: List[tuple[str, MaterialInfo]],
    max_clip_duration: int,
    audio_duration: float,
    current_duration: float = 0.0,
    clip_speed: float = 1.0,
    duration_reached: Callable[[float, float], bool] = operator.gt,
) -> List[tuple[str, MaterialInfo]]:
    """
    按候选顺序选取一轮素材，避免并发时下载已经超过配音时长的候选。

    返回 ``materials`` 的前缀子集：从第一个候选开始累加，累加时长首次
    超过配音时长时停止（含超出的那一个）。调用方据此前缀属性判断哪些
    候选在本轮被实际尝试。
    """
    selected = []
    total_duration = current_duration
    for material in materials:
        selected.append(material)
        total_duration += _first_clip_duration(
            material[1], max_clip_duration, clip_speed
        )
        if duration_reached(total_duration, audio_duration):
            break
    return selected


# ---------------------------------------------------------------------------
# NASA Image and Video Library (images.nasa.gov): imágenes del espacio de dominio
# público, sin clave. Sus videos son casi todos entrevistas y charlas, así que se
# usan las IMÁGENES: cada una se convierte en un clip con zoom lento al descargarla.
# ---------------------------------------------------------------------------

_NASA_SEARCH_URL = "https://images-api.nasa.gov/search"
_NASA_ASSET_PREFIX = "https://images-assets.nasa.gov/image/"
_NASA_MIN_CLIP_SECONDS = 8
_NASA_MAX_IMAGE_BYTES = 80 * 1024 * 1024
_NASA_MAX_SIDE = 2400            # margen para el zoom sin renderizar fotos gigantes
# Fotos de personas, actos y edificios: no sirven como imagen de documental espacial.
_NASA_SKIP_WORDS = (
    "meeting", "conference", "briefing", "ceremony", "award", "portrait", "visit", "visits",
    "employee", "employees", "team", "panel", "speaks", "speech", "interview", "press",
    "groundbreaking", "building", "office", "staff", "tour", "students", "children", "logo",
    "scientist", "scientists", "engineer", "engineers", "technician", "technicians",
    "administrator", "director", "manager", "coordinator", "waits", "monitors", "watches",
    "media", "audience", "spectators", "guests", "socks", "selfie",
)
# Si el término habla de un objeto del cielo, la imagen tiene que nombrarlo en su título o
# etiquetas. Así «James Webb galaxies» no trae fotos del lanzamiento ni de la sala de control,
# que solo mencionan el telescopio. Cada palabra del término se compara por su raíz.
_NASA_SKY_STEMS = (
    "galax", "nebula", "star", "cluster", "universe", "cosmic", "cosmos", "quasar", "supernova",
    "pulsar", "planet", "exoplanet", "comet", "asteroid", "moon", "sun", "solar", "aurora",
    "deep field", "black hole", "blackhole", "milky way", "jupiter", "saturn", "mars", "venus",
    "mercury", "neptune", "uranus", "pluto", "earth",
)


def _nasa_sky_stems(search_term: str) -> List[str]:
    term = search_term.lower()
    stems = [stem for stem in _NASA_SKY_STEMS if stem in term]
    if "blackhole" in stems:
        stems = [s for s in stems if s != "blackhole"] + ["black hole"]
    # «star» va dentro de «stars»/«starburst»; «sun» no debe saltar con «sunday».
    return [s for s in dict.fromkeys(stems) if s != "sun" or re.search(r"\bsun\b", term)]


def nasa_images_enabled() -> bool:
    return bool(config.app.get("nasa_images", True))


def search_videos_nasa(
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect = VideoAspect.portrait,
) -> List[MaterialInfo]:
    aspect = VideoAspect(video_aspect)
    sky_stems = _nasa_sky_stems(search_term)
    items = _nasa_image_query(search_term, search_term, minimum_duration, aspect, sky_stems)
    if not items and sky_stems:
        # «James Webb galaxies» solo encuentra fotos del lanzamiento; «galaxies» sí trae galaxias.
        subject = " ".join(w for w in search_term.split() if w.lower() not in _NASA_MISSION_WORDS)
        if subject and subject.lower() != search_term.lower():
            items = _nasa_image_query(subject, search_term, minimum_duration, aspect, sky_stems)
    return items


_NASA_MISSION_WORDS = {"james", "webb", "jwst", "hubble", "spitzer", "chandra", "telescope",
                       "space", "nasa", "esa", "observatory"}


def _nasa_image_query(query: str, search_term: str, minimum_duration: int, aspect: VideoAspect,
                      sky_stems: List[str]) -> List[MaterialInfo]:
    params = {"q": query, "media_type": "image", "page_size": 100}
    logger.info(f"searching images on nasa: term={query!r}")
    try:
        r = trace_http_call(
            "GET", requests.get, f"{_NASA_SEARCH_URL}?{urlencode(params)}",
            proxies=config.proxy, verify=_get_tls_verify(), timeout=(30, 60),
        )
        r.raise_for_status()
        entries = (r.json().get("collection") or {}).get("items") or []
    except Exception as exc:
        logger.error(f"nasa image search failed: {type(exc).__name__}: {exc}")
        return []

    duration = max(_NASA_MIN_CLIP_SECONDS, int(minimum_duration or 0))
    items: List[MaterialInfo] = []
    for entry in entries:
        data = (entry.get("data") or [{}])[0] if isinstance(entry, dict) else {}
        nasa_id = str(data.get("nasa_id") or "").strip()
        if not nasa_id or data.get("media_type") != "image" or "/" in nasa_id:
            continue
        text = " ".join(str(data.get(k) or "") for k in ("title", "description")).lower()
        keywords = " ".join(str(k) for k in data.get("keywords") or []).lower()
        # Dominio público salvo que se indique otro titular: se descarta lo que lo indique.
        if "copyright" in text or "©" in text:
            continue
        words = set(re.findall(r"[a-z]+", f"{text} {keywords}"))
        if words.intersection(_NASA_SKIP_WORDS):
            continue
        if sky_stems:
            named = f"{data.get('title') or ''} {keywords}".lower()
            if not any(stem in named for stem in sky_stems):
                continue
        preview = next((l for l in entry.get("links") or [] if isinstance(l, dict) and l.get("width")), None)
        width, height = (preview or {}).get("width"), (preview or {}).get("height")
        try:
            ratio = float(width) / float(height)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if aspect == VideoAspect.landscape and ratio < 1.2:
            continue
        if aspect == VideoAspect.portrait and ratio > 1.0:
            continue
        item = MaterialInfo()
        item.provider = "nasa"
        # El fragmento lleva la duración del clip; no se envía en la petición HTTP.
        item.url = _still_url(f"{_NASA_ASSET_PREFIX}{quote(nasa_id)}/{quote(nasa_id)}~orig.jpg",
                              duration, aspect, "nasa", nasa_id)
        item.duration = duration
        item.source_info = {
            "provider": "nasa",
            "search_term": search_term,
            "asset_id": nasa_id,
            "source_page": f"https://images.nasa.gov/details/{quote(nasa_id)}",
            "creator": {"name": str(data.get("center") or "NASA")[:80]},
            "rendition": {"id": "orig", "width": width, "height": height},
        }
        items.append(item)
    return items


def _still_url(image_url: str, duration: int, aspect: VideoAspect, provider: str, asset_id: str) -> str:
    """URL de una imagen fija con lo necesario para convertirla en clip.

    El fragmento (#...) no se envía en la petición HTTP: solo lo lee _save_still_image_clip.
    """
    out_w, out_h = VideoAspect(aspect).to_resolution()
    return f"{image_url}#clip={duration}&size={out_w}x{out_h}&still={quote(provider)}:{quote(str(asset_id), safe='')}"


def _is_still_image_url(url: str) -> bool:
    return isinstance(url, str) and "still=" in url.partition("#")[2]


def _still_fallback_url(url: str) -> str | None:
    """Versión más ligera de la imagen por si la original falla o es demasiado grande."""
    if "~orig.jpg" in url:                                    # NASA
        return url.replace("~orig.jpg", "~large.jpg")
    if "images.metmuseum.org" in url and "/original/" in url:  # Met
        return url.replace("/original/", "/web-large/")
    if "ids.si.edu/ids/download" in url and url.endswith(".jpg"):  # Smithsonian
        return url[: -len(".jpg")] + "_screen"
    if "/iiif/2/" in url and "/full/1686,/" in url:          # Art Institute of Chicago
        return url.replace("/full/1686,/", "/full/843,/")
    return None


def _save_still_image_clip(image_url: str, save_dir: str) -> str:
    """Descarga una imagen fija (NASA, museos) y la convierte en clip con zoom lento."""
    import subprocess
    from urllib.parse import parse_qs

    from PIL import Image

    url, _, fragment = image_url.partition("#")
    options = parse_qs(fragment)
    try:
        duration = max(1, int(options.get("clip", [_NASA_MIN_CLIP_SECONDS])[0]))
        out_w, out_h = (int(v) for v in options.get("size", ["1920x1080"])[0].split("x"))
    except ValueError:
        duration, out_w, out_h = _NASA_MIN_CLIP_SECONDS, 1920, 1080
    still = options.get("still", ["img:" + utils.md5(url)])[0]
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", still.replace(":", "-"))[:120]
    clip_path = os.path.join(save_dir, f"{safe_id}-{duration}s-{out_w}x{out_h}.mp4")
    if os.path.isfile(clip_path) and os.path.getsize(clip_path) > 0:
        return clip_path

    image_path = os.path.join(save_dir, f"{safe_id}.jpg")
    if not (os.path.isfile(image_path) and os.path.getsize(image_path) > 0):
        last_error = None
        for candidate in [u for u in (url, _still_fallback_url(url)) if u]:
            try:
                with trace_http_call("GET", requests.get, candidate, proxies=config.proxy,
                                     headers=_STILL_HEADERS, verify=_get_tls_verify(),
                                     timeout=(30, 120), stream=True) as response:
                    response.raise_for_status()
                    buffer = bytearray()
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        buffer.extend(chunk)
                        if len(buffer) > _NASA_MAX_IMAGE_BYTES:
                            raise ValueError("image exceeds 80 MB")
                Image.MAX_IMAGE_PIXELS = 400_000_000
                with Image.open(io.BytesIO(bytes(buffer))) as img:
                    img = img.convert("RGB")
                    img.thumbnail((_NASA_MAX_SIDE, _NASA_MAX_SIDE), Image.LANCZOS)
                    descriptor, temp = tempfile.mkstemp(prefix=".nasa-", suffix=".jpg", dir=save_dir)
                    os.close(descriptor)
                    img.save(temp, "JPEG", quality=92)
                os.replace(temp, image_path)
                break
            except Exception as exc:  # orig muy grande, TIFF raro, etc.: se prueba la versión large
                last_error = exc
        else:
            raise RuntimeError(f"still image download failed: {last_error}")

    # Zoom lento (Ken Burns) con zoompan sobre la foto al doble de tamaño: suave, sin saltos de
    # píxel, y ~5 s por imagen (el zoom de MoviePy fotograma a fotograma tardaba ~2 min).
    frames = duration * 30
    big_w, big_h = out_w * 2, out_h * 2
    vf = (f"scale={big_w}:{big_h}:force_original_aspect_ratio=increase,crop={big_w}:{big_h},"
          f"zoompan=z='1+0.12*on/{frames}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:"
          f"s={out_w}x{out_h}:fps=30,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
          "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
    descriptor, temp_clip = tempfile.mkstemp(prefix=".nasa-", suffix=".mp4", dir=save_dir)
    os.close(descriptor)
    try:
        done = subprocess.run(
            [utils.get_ffmpeg_binary(), "-nostdin", "-v", "error", "-y", "-loop", "1", "-framerate", "30",
             "-i", image_path, "-vf", vf, "-frames:v", str(frames), "-an",
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", temp_clip],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
        )
        if done.returncode != 0 or os.path.getsize(temp_clip) == 0:
            raise RuntimeError(f"zoom clip failed: {(done.stderr or '').strip()[-200:]}")
        os.replace(temp_clip, clip_path)
        temp_clip = ""
    finally:
        if temp_clip and os.path.exists(temp_clip):
            os.remove(temp_clip)
    return clip_path



# ---------------------------------------------------------------------------
# Museos de arte con colecciones de dominio público / CC0 (uso comercial libre):
# The Met, Art Institute of Chicago y Smithsonian (este con clave de api.data.gov).
# Las obras se convierten en clips con zoom lento igual que las imágenes de la NASA.
# ---------------------------------------------------------------------------

_STILL_HEADERS = {"User-Agent": "Splicer/1.0 (video narration app)", "AIC-User-Agent": "Splicer/1.0"}
_STILL_MIN_CLIP_SECONDS = 8
# Museos de arte del Smithsonian (sin especímenes de historia natural ni archivos).
_SMITHSONIAN_ART_UNITS = "(SAAM OR NPG OR HMSG OR FSG OR CHNDM OR NMAfA)"


def _fits_aspect(width: Any, height: Any, aspect: VideoAspect) -> bool:
    """Retratos fuera de un video horizontal y paisajes fuera de uno vertical: el recorte los destrozaría."""
    try:
        ratio = float(width) / float(height)
    except (TypeError, ValueError, ZeroDivisionError):
        return aspect == VideoAspect.square
    if aspect == VideoAspect.landscape:
        return ratio >= 1.1
    if aspect == VideoAspect.portrait:
        return ratio <= 1.0
    return True


def _still_item(provider, asset_id, image_url, duration, aspect, search_term, page, creator, width, height):
    item = MaterialInfo()
    item.provider = provider
    item.url = _still_url(image_url, duration, aspect, provider, asset_id)
    item.duration = duration
    item.source_info = {
        "provider": provider,
        "search_term": search_term,
        "asset_id": str(asset_id),
        "source_page": _safe_public_url(page),
        "creator": {"name": str(creator)[:80]} if creator else None,
        "rendition": {"id": "image", "width": width, "height": height},
    }
    return item


def _get_json(url: str, **params):
    r = trace_http_call("GET", requests.get, f"{url}?{urlencode(params)}" if params else url,
                        headers=_STILL_HEADERS, proxies=config.proxy, verify=_get_tls_verify(),
                        timeout=(30, 60))
    r.raise_for_status()
    return r.json()


def search_videos_artic(search_term: str, minimum_duration: int,
                        video_aspect: VideoAspect = VideoAspect.portrait) -> List[MaterialInfo]:
    aspect = VideoAspect(video_aspect)
    duration = max(_STILL_MIN_CLIP_SECONDS, int(minimum_duration or 0))
    logger.info(f"searching artworks on art institute of chicago: term={search_term!r}")
    try:
        data = _get_json("https://api.artic.edu/api/v1/artworks/search", q=search_term, limit=100,
                         fields="id,title,image_id,artist_title,is_public_domain,thumbnail",
                         **{"query[term][is_public_domain]": "true"})
    except Exception as exc:
        logger.error(f"art institute of chicago search failed: {type(exc).__name__}: {exc}")
        return []
    items = []
    for art in data.get("data") or []:
        image_id, thumb = art.get("image_id"), art.get("thumbnail") or {}
        if not art.get("is_public_domain") or not image_id:
            continue
        if not _fits_aspect(thumb.get("width"), thumb.get("height"), aspect):
            continue
        items.append(_still_item(
            "artic", art.get("id"), f"https://www.artic.edu/iiif/2/{image_id}/full/1686,/0/default.jpg",
            duration, aspect, search_term, f"https://www.artic.edu/artworks/{art.get('id')}",
            art.get("artist_title"), thumb.get("width"), thumb.get("height")))
    return items


def _met_ratio(obj: dict):
    """Proporción de la obra según sus medidas (la API no da el tamaño de la imagen)."""
    for measure in obj.get("measurements") or []:
        sizes = (measure or {}).get("elementMeasurements") or {}
        if sizes.get("Width") and sizes.get("Height"):
            return sizes["Width"], sizes["Height"]
    return None, None


def search_videos_met(search_term: str, minimum_duration: int,
                      video_aspect: VideoAspect = VideoAspect.portrait) -> List[MaterialInfo]:
    aspect = VideoAspect(video_aspect)
    duration = max(_STILL_MIN_CLIP_SECONDS, int(minimum_duration or 0))
    # La búsqueda está en v1.1 (la de v1 se retiró en 2026-10); las fichas de obra siguen en v1.
    base = "https://collectionapi.metmuseum.org/public/collection"
    logger.info(f"searching artworks on the met: term={search_term!r}")
    try:
        ids = (_get_json(f"{base}/v1.1/search", q=search_term, hasImages="true", limit=30)
               .get("objectIDs") or [])[:30]
    except Exception as exc:
        logger.error(f"the met search failed: {type(exc).__name__}: {exc}")
        return []

    def fetch(object_id):
        try:
            return _get_json(f"{base}/v1/objects/{int(object_id)}")
        except Exception:
            return None

    # Pocas a la vez: su protección (Imperva) bloquea la conexión un rato si se le pide demasiado rápido.
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="met-object") as pool:
        objects = list(pool.map(fetch, ids))
    items = []
    for obj in objects:
        if not obj or not obj.get("isPublicDomain") or not obj.get("primaryImage"):
            continue
        width, height = _met_ratio(obj)
        if width is not None and not _fits_aspect(width, height, aspect):
            continue
        items.append(_still_item(
            "met", obj.get("objectID"), obj["primaryImage"], duration, aspect, search_term,
            obj.get("objectURL"), obj.get("artistDisplayName"), width, height))
    return items


def search_videos_smithsonian(search_term: str, minimum_duration: int,
                              video_aspect: VideoAspect = VideoAspect.portrait) -> List[MaterialInfo]:
    api_key = str(config.app.get("smithsonian_api_key", "") or "").strip()
    if not api_key:
        return []
    aspect = VideoAspect(video_aspect)
    duration = max(_STILL_MIN_CLIP_SECONDS, int(minimum_duration or 0))
    logger.info(f"searching artworks on smithsonian: term={search_term!r}")
    try:
        data = _get_json("https://api.si.edu/openaccess/api/v1.0/search", rows=100, api_key=api_key,
                         q=f"{search_term} AND online_media_type:Images AND unit_code:{_SMITHSONIAN_ART_UNITS}")
    except Exception as exc:
        logger.error(f"smithsonian search failed: {type(exc).__name__}: "
                     f"{_redact_request_error(exc, api_key)}")
        return []
    items = []
    for row in (data.get("response") or {}).get("rows") or []:
        content = row.get("content") or {}
        info = content.get("descriptiveNonRepeating") or {}
        for media in (info.get("online_media") or {}).get("media") or []:
            if (media.get("usage") or {}).get("access") != "CC0" or media.get("type") != "Images":
                continue
            jpg = next((r for r in media.get("resources") or [] if r.get("label") == "High-resolution JPEG"), None)
            if not jpg or not jpg.get("url") or not _fits_aspect(jpg.get("width"), jpg.get("height"), aspect):
                continue
            creator = next((n.get("content") for n in (content.get("freetext") or {}).get("name") or []), "")
            items.append(_still_item(
                "smithsonian", media.get("idsId") or row.get("id"), jpg["url"], duration, aspect,
                search_term, info.get("record_link"), creator, jpg.get("width"), jpg.get("height")))
            break  # una imagen por obra
    return items

MIX_SOURCE = "mix"
ART_SOURCE = "art"
# Por nombre y no por referencia: así se resuelve en cada llamada (y los tests pueden sustituirlas).
_REMOTE_SEARCHERS = {
    "pexels": "search_videos_pexels",
    "pixabay": "search_videos_pixabay",
    "coverr": "search_videos_coverr",
    "nasa": "search_videos_nasa",
    "met": "search_videos_met",
    "artic": "search_videos_artic",
    "smithsonian": "search_videos_smithsonian",
}


def _providers_for_source(source: str) -> list[str]:
    """Bancos a consultar. «mix» = todos los que tengan clave; si ninguno, Pexels."""
    if source in _REMOTE_SEARCHERS:
        return [source]
    if source == MIX_SOURCE:
        with_keys = [p for p in ("pexels", "pixabay", "coverr") if config.app.get(f"{p}_api_keys")]
        # La NASA no pide clave: entra en «Todas» si está activada (útil en videos del espacio).
        return (with_keys or ["pexels"]) + (["nasa"] if nasa_images_enabled() else [])
    if source == ART_SOURCE:
        # Solo obras de museo: un video de arte sin clips de stock entre medias.
        return ["met", "artic"] + (["smithsonian"] if config.app.get("smithsonian_api_key") else [])
    return ["pexels"]


# Del clip solo se usan los primeros segundos (max_clip_duration), pero se descarga
# entero: uno de 2 minutos pesa 100-250 MB frente a 10-20 MB uno de 15 s.
SHORT_CLIP_SECONDS = 30


def _download_priority(items: List[MaterialInfo]) -> List[MaterialInfo]:
    """Orden de descarga: nuevos y cortos, nuevos largos, y los ya usados al final.

    Los ya usados van del más antiguo al más reciente (material_history.prefer_unused);
    dentro de cada grupo se respeta el orden de búsqueda.
    """
    ordered = material_history.prefer_unused(items)
    used = material_history.used_keys()

    def rank(item: MaterialInfo) -> tuple[bool, bool]:
        key = material_history.item_key(item)
        try:
            long_clip = float(item.duration or 0) > SHORT_CLIP_SECONDS
        except (TypeError, ValueError):
            long_clip = False
        return bool(key and key in used), long_clip

    return sorted(ordered, key=rank)


def download_videos(
    task_id: str,
    search_terms: List[str],
    source: str = "pexels",
    video_aspect: VideoAspect = VideoAspect.portrait,
    video_concat_mode: VideoConcatMode = VideoConcatMode.random,
    audio_duration: float = 0.0,
    max_clip_duration: int = 5,
    clip_speed: float = 1.0,
    match_script_order: bool = False,
    progress_callback: Callable[[float], None] | None = None,
) -> List[str]:
    """
    Busca y descarga clips gratuitos (Pexels, Pixabay o Coverr) hasta cubrir
    la duración de la narración. Devuelve las rutas locales.

    ``clip_speed`` is the speed at which combine_videos() plays the clips. The
    stock sources count each video by the seconds its first clip fills at that
    speed.
    """
    duration_reached = operator.gt
    providers = _providers_for_source(source)

    def search_one(provider: str, search_term: str, minimum_duration: int,
                   video_aspect: VideoAspect) -> List[MaterialInfo]:
        return _search_videos_with_cache(
            provider=provider,
            search_videos=globals()[_REMOTE_SEARCHERS[provider]],
            search_term=search_term,
            minimum_duration=minimum_duration,
            video_aspect=video_aspect,
        )

    def search_videos(
        search_term: str,
        minimum_duration: int,
        video_aspect: VideoAspect,
    ) -> List[MaterialInfo]:
        if len(providers) == 1:
            items = search_one(providers[0], search_term, minimum_duration, video_aspect)
        else:
            # «Todas»: un resultado de cada banco por turno, para que ninguno acapare el video.
            groups = []
            for provider in providers:
                try:
                    groups.append(search_one(provider, search_term, minimum_duration, video_aspect))
                except Exception as exc:  # un banco caído no deja el término sin clips
                    logger.warning(f"{provider} search failed for {search_term!r}: {type(exc).__name__}: {exc}")
            items = [item for row in itertools.zip_longest(*groups) for item in row if item is not None]
        return _download_priority(items)

    material_directory = config.app.get("material_directory", "").strip()
    if material_directory == "task":
        material_directory = utils.task_dir(task_id)
    elif material_directory and not os.path.isdir(material_directory):
        material_directory = ""

    # Normalized as combine_videos() normalizes it.
    clip_speed = utils.normalize_clip_speed(clip_speed)
    if match_script_order:
        return _download_videos_by_script_order(
            task_id=task_id,
            search_terms=search_terms,
            search_videos=search_videos,
            video_aspect=video_aspect,
            audio_duration=audio_duration,
            max_clip_duration=max_clip_duration,
            clip_speed=clip_speed,
            material_directory=material_directory,
            progress_callback=progress_callback,
        )

    valid_video_items = []
    valid_video_urls = []
    found_duration = 0.0
    for search_term, video_items in _search_terms_in_parallel(
        search_terms=search_terms,
        search_videos=search_videos,
        minimum_duration=max_clip_duration,
        video_aspect=video_aspect,
    ):
        for item in video_items:
            if item.url not in valid_video_urls:
                valid_video_items.append(item)
                valid_video_urls.append(item.url)
                found_duration += item.duration

    logger.info(
        f"found total videos: {len(valid_video_items)}, required duration: {audio_duration} seconds, found duration: {found_duration} seconds"
    )
    video_paths = []
    material_sources: list[dict[str, Any]] = []

    concat_mode_value = getattr(video_concat_mode, "value", video_concat_mode)
    if concat_mode_value == VideoConcatMode.random.value:
        random.shuffle(valid_video_items)
        # Barajar sin perder la preferencia: nuevos y cortos primero, ya usados al final.
        valid_video_items = _download_priority(valid_video_items)

    total_duration = 0.0
    on_downloaded = _covered_duration_reporter(
        progress_callback, audio_duration, max_clip_duration, clip_speed
    )
    pending_items = list(valid_video_items)
    # 默认/随机路径同样受素材并发配置控制：按串行逻辑的停止条件预选每轮
    # 候选（顺序累加、首次超过配音时长即停）。全部下载成功时，每轮下载集合
    # 与串行逻辑完全一致；下载失败的候选在下一轮用后续候选补足。
    while pending_items and not duration_reached(total_duration, audio_duration):
        batch = []
        projected_duration = total_duration
        for item in pending_items:
            batch.append(item)
            projected_duration += _first_clip_duration(
                item, max_clip_duration, clip_speed
            )
            if duration_reached(projected_duration, audio_duration):
                break
        for item in batch:
            source_info = item.source_info if isinstance(item.source_info, dict) else {}
            logger.info(
                f"downloading {item.provider} video: "
                f"asset_id={source_info.get('asset_id') or 'unknown'}"
            )
        downloaded_materials = _download_materials_in_parallel(
            materials=[("", item) for item in batch],
            material_directory=material_directory,
            on_downloaded=on_downloaded,
        )
        pending_items = pending_items[len(batch):]
        for _, item, saved_video_path in downloaded_materials:
            try:
                if saved_video_path:
                    logger.info(f"video saved: {saved_video_path}")
                    video_paths.append(saved_video_path)
                    try:
                        material_sources.append(
                            _material_source_record(item, saved_video_path)
                        )
                    except Exception as source_error:
                        # 来源记录异常不能把已经成功下载的素材视为下载失败，更不能
                        # 阻断视频生成；保留供应商和异常类型用于后续定位。
                        logger.warning(
                            "failed to prepare material source record: "
                            f"provider={item.provider}, "
                            f"error={type(source_error).__name__}, detail={source_error}"
                        )
                    seconds = _first_clip_duration(item, max_clip_duration, clip_speed)
                    total_duration += seconds
                    if duration_reached(total_duration, audio_duration):
                        logger.info(
                            f"total duration of downloaded videos: {round(total_duration, 2)} seconds, skip downloading more"
                        )
                        break
            except Exception as e:
                logger.error(
                    "failed to download material video: "
                    f"provider={item.provider}, error={type(e).__name__}, "
                    f"detail={_redact_request_error(e, item.url)}"
                )
    logger.success(f"downloaded {len(video_paths)} videos")
    _persist_material_sources(task_id, material_sources)
    return video_paths


def _download_videos_by_script_order(
    task_id: str,
    search_terms: List[str],
    search_videos,
    video_aspect: VideoAspect,
    audio_duration: float,
    max_clip_duration: int,
    material_directory: str,
    progress_callback: Callable[[float], None] | None = None,
    clip_speed: float = 1.0,
) -> List[str]:
    """
    按脚本文案顺序下载素材。

    默认下载逻辑会把所有关键词的候选素材合并成一个大列表；如果第一个
    关键词返回很多结果，最终下载时可能一直消耗这个关键词的素材，后续
    脚本主题就排不上时间线。这里按关键词分组后轮询下载：
    第 1 轮取每个关键词的第 1 个候选，第 2 轮取每个关键词的第 2 个候选。
    这样在不重写视频合成引擎的前提下，尽量保证素材顺序贴近文案顺序。
    """
    logger.info("downloading videos with script-order material matching")
    candidate_groups = []
    valid_video_urls = set()
    found_duration = 0.0

    for search_term, video_items in _search_terms_in_parallel(
        search_terms=search_terms,
        search_videos=search_videos,
        minimum_duration=max_clip_duration,
        video_aspect=video_aspect,
    ):
        # A topic the script returns to gets the same search results again. Dedupe
        # only within one term, so the repeated term keeps its slot on the timeline;
        # candidates another term already took are skipped when a round is built.
        term_items = []
        term_urls = set()
        for item in video_items:
            if item.url in term_urls:
                continue
            term_items.append(item)
            term_urls.add(item.url)
            if item.url not in valid_video_urls:
                valid_video_urls.add(item.url)
                found_duration += item.duration

        if term_items:
            candidate_groups.append((search_term, term_items))

    logger.info(
        f"found total ordered video candidates: {sum(len(items) for _, items in candidate_groups)}, "
        f"required duration: {audio_duration} seconds, found duration: {found_duration} seconds"
    )

    video_paths = []
    material_sources: list[dict[str, Any]] = []
    total_duration = 0.0
    on_downloaded = _covered_duration_reporter(
        progress_callback, audio_duration, max_clip_duration, clip_speed
    )
    # 每个关键词独立推进候选下标：只有本轮真正被选中下载的候选才推进，
    # 未被选中的候选保留到下一轮，避免被整轮统一的下标跳过。
    next_candidate_indices = [0] * len(candidate_groups)
    picked_urls = set()
    duration_reached = operator.gt
    while candidate_groups and not duration_reached(total_duration, audio_duration):
        round_materials = []
        round_urls = set()
        for group_position, (search_term, term_items) in enumerate(candidate_groups):
            # Skip candidates an earlier round or an earlier group of this round took.
            index = next_candidate_indices[group_position]
            while index < len(term_items) and (
                term_items[index].url in picked_urls
                or term_items[index].url in round_urls
            ):
                index += 1
            next_candidate_indices[group_position] = index
            if index < len(term_items):
                round_materials.append((group_position, search_term, term_items[index]))
                round_urls.add(term_items[index].url)
        if not round_materials:
            break

        selected_materials = _select_materials_until_duration(
            materials=[
                (search_term, item) for _, search_term, item in round_materials
            ],
            max_clip_duration=max_clip_duration,
            audio_duration=audio_duration,
            current_duration=total_duration,
            clip_speed=clip_speed,
            duration_reached=duration_reached,
        )
        # _select_materials_until_duration 返回候选列表的前缀子集，
        # 因此前 len(selected_materials) 个即本轮实际尝试下载的候选，
        # 只推进这些候选所在分组的下标。
        for group_position, _, item in round_materials[: len(selected_materials)]:
            next_candidate_indices[group_position] += 1
            picked_urls.add(item.url)

        downloaded_materials = _download_materials_in_parallel(
            materials=selected_materials,
            material_directory=material_directory,
            on_downloaded=on_downloaded,
        )
        for search_term, item, saved_video_path in downloaded_materials:
            try:
                source_info = (
                    item.source_info if isinstance(item.source_info, dict) else {}
                )
                logger.info(
                    f"downloading ordered {item.provider} video for {search_term!r}: "
                    f"asset_id={source_info.get('asset_id') or 'unknown'}"
                )
                if saved_video_path:
                    logger.info(f"video saved: {saved_video_path}")
                    video_paths.append(saved_video_path)
                    try:
                        material_sources.append(
                            _material_source_record(item, saved_video_path)
                        )
                    except Exception as source_error:
                        logger.warning(
                            "failed to prepare ordered material source record: "
                            f"provider={item.provider}, "
                            f"error={type(source_error).__name__}, "
                            f"detail={source_error}"
                        )
                    total_duration += _first_clip_duration(
                        item, max_clip_duration, clip_speed
                    )
                    if duration_reached(total_duration, audio_duration):
                        logger.info(
                            f"total duration of downloaded videos: {round(total_duration, 2)} seconds, skip downloading more"
                        )
                        break
            except Exception as e:
                logger.error(
                    "failed to download ordered material video: "
                    f"provider={item.provider}, error={type(e).__name__}, "
                    f"detail={_redact_request_error(e, item.url)}"
                )

    logger.success(f"downloaded {len(video_paths)} ordered videos")
    _persist_material_sources(task_id, material_sources)
    return video_paths


if __name__ == "__main__":
    download_videos(
        "test123", ["Money Exchange Medium"], audio_duration=100, source="pixabay"
    )


