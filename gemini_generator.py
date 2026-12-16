"""
Gemini Image Generation Module
封装 Gemini API 的图像生成功能，支持文生图和图生图
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from collections.abc import Awaitable, Callable
from io import BytesIO
from typing import TYPE_CHECKING

import aiohttp
from PIL import Image, ImageOps

from astrbot.api import logger

if TYPE_CHECKING:
    from .usage_stats import UsageStats

# 支持调节思考等级的模型（按名称片段匹配），值为该模型可用的等级
THINKING_LEVEL_MODELS = {
    "nano-banana-3": ("minimal", "medium", "high"),
    "nano-banana-2.1": ("minimal", "medium", "high"),
    "gemini-3.1-flash-lite-image": ("minimal", "high"),
    "gemini-3.1-flash-image": ("minimal", "high"),
}


def get_supported_thinking_levels(model: str) -> tuple[str, ...]:
    """返回模型可用的思考等级，不支持调节时返回空元组"""
    model = model.lower()
    for name, levels in THINKING_LEVEL_MODELS.items():
        if name in model:
            return levels
    return ()


# 联网搜索类型对应的 searchTypes 字段和显示名称
SEARCH_TYPE_FIELDS = {"web": "webSearch", "image": "imageSearch"}
SEARCH_TYPE_NAMES = {"web": "网页搜索", "image": "图片搜索"}


def get_supported_search_types(model: str) -> tuple[str, ...]:
    """返回模型可用的联网搜索类型，不支持联网搜索时返回空元组"""
    model = model.lower()
    if "lite" in model:
        return ()
    if (
        "nano-banana-2" in model
        or "nano-banana-3" in model
        or "gemini-3.1-flash-image" in model
    ):
        return ("web", "image")
    if "gemini-3" in model or "nano-banana-pro" in model:
        return ("web",)
    return ()


# 参考图旋转重试的顺序：(顺时针角度, 参考图的旋转方式, 结果转回的方式)
ROTATE_RETRY_STEPS = (
    (180, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_180),
    (90, Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_90),
)

# Gemini 因安全审核或版权拦截而不出图时的 finishReason
SAFETY_FINISH_REASONS = {
    "SAFETY",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
}
RECITATION_FINISH_REASONS = {"RECITATION", "IMAGE_RECITATION"}

# 中转接口审核拦截时，错误信息里常见的关键词
MODERATION_KEYWORDS = (
    "content_policy",
    "content_filter",
    "moderation",
    "sensitive",
    "prohibited",
    "违规",
    "敏感",
)
# 模型不支持系统指令时接口返回的错误（例如 Gemini 2.0 生图模型）
SYSTEM_PROMPT_UNSUPPORTED_KEYWORDS = (
    "developer instruction is not enabled",
    "system instruction is not supported",
    "system instructions are not supported",
)

SAFETY_BLOCKED_MESSAGE = "内容没有通过安全审核，换个描述或图片再试试"


class ApiResponseError(Exception):
    """生图接口返回了非 200 状态码"""

    def __init__(self, status: int, text: str):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.text = text


def describe_http_error(status: int, text: str = "") -> str:
    """把接口返回的 HTTP 错误转换成用户能看懂的说明"""
    lowered = text.lower()
    if "location is not supported" in lowered:
        return "生图服务器所在地区不支持使用 Gemini，请联系管理员更换代理或接口地址"
    if status == 401 or "api key not valid" in lowered or "api_key_invalid" in lowered:
        return "API Key 无效，请联系管理员检查插件配置"
    if any(keyword in lowered for keyword in SYSTEM_PROMPT_UNSUPPORTED_KEYWORDS):
        return "当前模型不支持系统提示词，请联系管理员清空插件配置里的「系统提示词」"
    if any(keyword in lowered for keyword in MODERATION_KEYWORDS):
        return SAFETY_BLOCKED_MESSAGE
    if status == 403:
        return "API Key 没有使用该模型的权限，请联系管理员检查插件配置"
    if status == 404:
        return "找不到配置的模型或接口地址，请联系管理员检查插件配置"
    if status == 413:
        return "参考图太大了，换张小一点的图片再试试"
    if status == 429:
        return "请求太频繁或 API 额度已用完，请稍后再试"
    if status == 400:
        return "请求被生图服务器拒绝，可能是图片格式不支持或参数有误，换张图片或调整参数再试试"
    if status >= 500:
        return "生图服务器繁忙或暂时出了故障，请稍后再试"
    return f"生图服务器返回了错误（HTTP {status}），请稍后再试"


def describe_request_error(error: BaseException) -> str:
    """把请求生图接口时出现的异常转换成用户能看懂的说明"""
    if isinstance(error, ApiResponseError):
        return describe_http_error(error.status, error.text)
    if isinstance(error, asyncio.TimeoutError):
        return "生图服务器响应超时，请稍后再试"
    if isinstance(error, aiohttp.ClientConnectionError):
        return "连接不上生图服务器，可能是网络或代理有问题，请稍后再试"
    if isinstance(error, (aiohttp.ContentTypeError, ValueError)):
        return "生图服务器返回的内容无法识别，请联系管理员检查接口地址"
    if isinstance(error, aiohttp.ClientError):
        return "和生图服务器通信时出错，请稍后再试"
    return "生成过程中出现异常，请稍后再试"


def describe_no_image(
    finish_reason: str | None, model_text: str = "", block_reason: str | None = None
) -> str:
    """说明接口返回成功但没有图片的原因"""
    if block_reason or finish_reason in SAFETY_FINISH_REASONS:
        return SAFETY_BLOCKED_MESSAGE
    if finish_reason in RECITATION_FINISH_REASONS:
        return "生成的内容疑似涉及版权，被拦截了，换个描述再试试"
    if model_text:
        text = " ".join(model_text.split())
        if len(text) > 80:
            text = text[:80] + "…"
        return f"模型这次没有画出图片，换个描述再试试（模型回复：{text}）"
    if finish_reason:
        return "模型这次没有画出图片，换个描述再试试"
    return "生图服务器没有返回图片，请稍后再试"


class GeminiImageGenerator:
    """Gemini 图像生成器"""

    def __init__(
        self,
        api_keys: list[str],
        base_url: str,
        model: str,
        api_type: str = "gemini",
        timeout: int = 120,
        max_retry_attempts: int = 3,
        proxy: str | None = None,
        safety_settings: str = "BLOCK_NONE",
        search_types: tuple[str, ...] = (),
        rotate_retry_angles: tuple[int, ...] = (180, 90),
        system_prompt: str = "",
        relay_url: str = "",
        relay_token: str = "",
        relay_timeout: int = 180,
        usage_stats: UsageStats | None = None,
    ):
        self.api_keys = api_keys if api_keys else []
        self.current_key_index = 0
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_type = api_type
        self.timeout = timeout
        self.max_retry_attempts = max(1, min(max_retry_attempts, 10))
        self.proxy = proxy
        self.safety_settings = safety_settings
        self.search_types = tuple(search_types)
        # 常规重试都失败后要尝试的旋转角度（取自 ROTATE_RETRY_STEPS），为空时不做旋转重试
        self.rotate_retry_angles = tuple(rotate_retry_angles)
        # 每次生图都作为系统指令发给模型，留空则不发送
        self.system_prompt = (system_prompt or "").strip()
        # 外部中继地址，留空表示不走中继；中继没出图时改走 API
        self.relay_url = (relay_url or "").strip().rstrip("/")
        self.relay_token = (relay_token or "").strip()
        self.relay_timeout = max(10, int(relay_timeout or 180))
        # 每次中继和 API 调用都记入统计，为 None 时不统计
        self.usage_stats = usage_stats
        self._session: aiohttp.ClientSession | None = None

    def _record(self, **counts: int) -> None:
        """把一次调用的计数记入统计，写入失败只记日志，不影响生图"""
        if not self.usage_stats:
            return
        try:
            self.usage_stats.add(**counts)
        except Exception as e:
            logger.warning(f"[Gemini Image] 生图统计写入失败: {e}")

    def _get_current_api_key(self) -> str:
        """获取当前使用的 API Key"""
        if not self.api_keys:
            return ""
        return self.api_keys[self.current_key_index % len(self.api_keys)]

    def _rotate_api_key(self):
        """切换到下一个 API Key"""
        if len(self.api_keys) > 1:
            self.current_key_index = (self.current_key_index + 1) % len(self.api_keys)
            logger.info(
                f"[Gemini Image] 切换到下一个 API Key (索引: {self.current_key_index})"
            )

    def _get_session(self) -> aiohttp.ClientSession:
        """获取或创建 aiohttp session"""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close_session(self):
        """关闭 aiohttp session"""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _sync_convert_image_format(
        self, image_data: bytes, mime_type: str
    ) -> tuple[bytes, str]:
        """同步的图片格式转换逻辑（在线程池中执行）"""
        try:
            img = Image.open(BytesIO(image_data))

            # 处理透明图片
            if img.mode in ("RGBA", "LA", "P"):
                background = Image.new("RGB", img.size, (255, 255, 255))
                if img.mode == "P":
                    img = img.convert("RGBA")
                elif img.mode == "LA":
                    img = img.convert("RGBA")

                # 此时 img.mode 一定是 RGBA，使用第4个通道作为 alpha mask
                background.paste(img, mask=img.split()[3])
                img = background

            # 转换为 JPEG
            output = BytesIO()
            img.save(output, format="JPEG", quality=95)

            logger.debug("[Gemini Image] 图片格式转换成功")
            return output.getvalue(), "image/jpeg"

        except Exception as e:
            logger.error(f"[Gemini Image] 图片格式转换失败: {e}")
            return image_data, mime_type

    def _detect_mime_type(self, data: bytes) -> str:
        """检测图片 MIME 类型"""
        mime = "application/octet-stream"
        if data.startswith(b"\xff\xd8"):
            mime = "image/jpeg"
        elif data.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
            mime = "image/gif"
        elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            mime = "image/webp"
        elif len(data) > 12 and data[4:8] == b"ftyp":
            brand = data[8:12]
            if brand in (b"heic", b"heix", b"heim", b"heis"):
                mime = "image/heic"
            elif brand in (b"mif1", b"msf1", b"heif"):
                mime = "image/heif"

        logger.debug(f"[Gemini Image] Detect MIME: {mime}")
        return mime

    async def _convert_image_format(
        self, image_data: bytes, mime_type: str
    ) -> tuple[bytes, str]:
        """转换不支持的图片格式为 JPEG"""
        real_mime = self._detect_mime_type(image_data)

        supported_formats = [
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/heic",
            "image/heif",
        ]

        if real_mime in supported_formats:
            return image_data, real_mime

        logger.info(f"[Gemini Image] 转换图片格式: {mime_type} -> image/jpeg")
        return await asyncio.to_thread(
            self._sync_convert_image_format, image_data, mime_type
        )

    async def generate_image(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]] | None = None,
        aspect_ratio: str | None = "1:1",
        image_size: str | None = None,
        task_id: str | None = None,
        thinking_level: str | None = None,
        on_rotate_retry: Callable[[int], Awaitable[None]] | None = None,
    ) -> tuple[list[bytes] | None, str | None, list[tuple[str, str]]]:
        """生成图片，返回 (图片列表, 错误信息, 联网搜索来源 [(标题, 链接)])

        on_rotate_retry: 每轮旋转参考图重试开始前以旋转角度调用，用于提醒用户
        """
        logger.debug(
            f"[Gemini Image] generate_image params - Model: {self.model}, Aspect: {aspect_ratio}, Size: {image_size}, Thinking: {thinking_level}, Search: {self.search_types}, TaskID: {task_id}"
        )
        prefix = f"[{task_id}] " if task_id else ""

        # 转换所有图片格式
        converted_images = []
        if images_data:
            for image_data, mime_type in images_data:
                converted_data, converted_mime = await self._convert_image_format(
                    image_data, mime_type
                )
                converted_images.append((converted_data, converted_mime))

        # 中继连不上或超时后，后面的旋转重试就不再找它
        use_relay = bool(self.relay_url)
        if use_relay:
            relay_images, use_relay = await self._generate_via_relay(
                prompt, converted_images, aspect_ratio, image_size, prefix
            )
            self._record(relay_requests=1, relay_images=1 if relay_images else 0)
            if relay_images:
                return relay_images, None, []

        if not self.api_keys:
            return None, "未配置 API Key，请联系管理员在插件配置中填写", []

        thinking_level = self._resolve_thinking_level(thinking_level, prefix)
        search_types = self._resolve_search_types(prefix)

        result = await self._generate_with_retries(
            prompt,
            converted_images,
            aspect_ratio,
            image_size,
            task_id,
            thinking_level,
            search_types,
        )
        if result[0] is not None:
            return result
        last_error = result[1]

        # 常规重试全部失败时，依次把原参考图旋转已开启的角度（180 度、90 度）各再试同样次数，成功后把结果转回来
        if self.rotate_retry_angles and converted_images:
            for angle, transpose, restore in ROTATE_RETRY_STEPS:
                if angle not in self.rotate_retry_angles:
                    continue
                rotated_images = await asyncio.to_thread(
                    self._sync_rotate_images, converted_images, transpose, prefix
                )
                if not rotated_images:
                    break
                logger.info(
                    f"[Gemini Image] {prefix}之前的重试均失败，将参考图旋转{angle}度后再重试 {self.max_retry_attempts} 次"
                )
                if on_rotate_retry:
                    await on_rotate_retry(angle)
                # 旋转后的参考图同样先交给中继
                if use_relay:
                    relay_images, use_relay = await self._generate_via_relay(
                        prompt, rotated_images, aspect_ratio, image_size, prefix
                    )
                    self._record(
                        relay_requests=1, relay_images=1 if relay_images else 0
                    )
                    if relay_images:
                        images = await asyncio.to_thread(
                            self._sync_rotate_results, relay_images, restore, prefix
                        )
                        return images, None, []
                await self._wait_before_retry(self.max_retry_attempts - 1)
                result = await self._generate_with_retries(
                    prompt,
                    rotated_images,
                    aspect_ratio,
                    image_size,
                    task_id,
                    thinking_level,
                    search_types,
                    rotation=angle,
                )
                if result[0] is not None:
                    images = await asyncio.to_thread(
                        self._sync_rotate_results, result[0], restore, prefix
                    )
                    return images, None, result[2]
                last_error = result[1]

        return None, last_error, []

    async def _generate_via_relay(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]],
        aspect_ratio: str | None,
        image_size: str | None,
        prefix: str,
    ) -> tuple[list[bytes] | None, bool]:
        """把生图请求交给外部中继

        中继协议：POST {relay_url}/generate，请求体为
        {prompt, images: [{mime_type, data(base64)}], aspect_ratio, image_size, timeout}，
        成功返回 200 和 {images: [{mime_type, data(base64)}]}，其他状态码带 {error} 表示没出图。

        Returns:
            (图片列表, 中继是否有回应)。没出图时图片为 None，由调用方改走 API；
            连不上、超时或回复无法解析时第二项为 False，同一任务后面的重试不再找中继。
        """
        payload = {
            "prompt": prompt,
            "images": [
                {"mime_type": mime, "data": base64.b64encode(data).decode("ascii")}
                for data, mime in images_data
            ],
            "aspect_ratio": aspect_ratio,
            "image_size": image_size,
            "timeout": self.relay_timeout,
        }
        headers = (
            {"Authorization": f"Bearer {self.relay_token}"} if self.relay_token else {}
        )
        try:
            # 中继一般在内网，不走插件配置的代理；多给 10 秒让中继自己先报超时
            async with self._get_session().post(
                f"{self.relay_url}/generate",
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self.relay_timeout + 10, connect=5),
            ) as resp:
                text = await resp.text()
            if resp.status != 200:
                try:
                    reason = json.loads(text).get("error") or text
                except (ValueError, AttributeError):
                    reason = text
                logger.info(
                    f"[Gemini Image] {prefix}中继没有出图（HTTP {resp.status}：{str(reason)[:200]}），改走 API"
                )
                return None, True
            images = [
                base64.b64decode(item["data"])
                for item in json.loads(text).get("images") or []
            ]
        except (
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as e:
            logger.info(
                f"[Gemini Image] {prefix}中继不可用（{type(e).__name__}：{e}），改走 API"
            )
            return None, False
        if not images:
            logger.info(f"[Gemini Image] {prefix}中继没有返回图片，改走 API")
            return None, True
        logger.info(f"[Gemini Image] {prefix}已通过中继生成 {len(images)} 张图片")
        return images, True

    async def _generate_with_retries(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]],
        aspect_ratio: str | None,
        image_size: str | None,
        task_id: str | None,
        thinking_level: str | None,
        search_types: tuple[str, ...],
        rotation: int = 0,
    ) -> tuple[list[bytes] | None, str | None, list[tuple[str, str]]]:
        """按最大重试次数尝试生成，全部失败时返回最后一次的错误信息"""
        prefix = f"[{task_id}] " if task_id else ""
        last_error = "生成失败，请稍后再试"

        for attempt in range(self.max_retry_attempts):
            if rotation:
                logger.info(
                    f"[Gemini Image] {prefix}参考图旋转{rotation}度后重试 (第 {attempt + 1}/{self.max_retry_attempts} 次)"
                )
            elif attempt > 0:
                logger.info(
                    f"[Gemini Image] {prefix}重试生成 (第 {attempt + 1}/{self.max_retry_attempts} 次)"
                )

            result = await self._try_generate_with_current_key(
                prompt,
                images_data,
                aspect_ratio,
                image_size,
                task_id,
                thinking_level,
                search_types,
            )

            if result[0] is not None:
                return result

            last_error = result[1] or "生成失败，请稍后再试"

            if attempt < self.max_retry_attempts - 1:
                await self._wait_before_retry(attempt)

        return None, last_error, []

    async def _wait_before_retry(self, attempt: int):
        """切换 API Key；单 Key 或已轮询一圈 Key 时退避等待"""
        if len(self.api_keys) > 1:
            self._rotate_api_key()

        if (attempt + 1) % len(self.api_keys) == 0:
            round_index = (attempt + 1) // len(self.api_keys) - 1
            wait_time = min(2**round_index, 10)
            await asyncio.sleep(wait_time)

    @staticmethod
    def _rotate_image(
        image_data: bytes, transpose: Image.Transpose
    ) -> tuple[bytes, str]:
        """按 EXIF 方向摆正后旋转，尽量保持原格式"""
        with Image.open(BytesIO(image_data)) as img:
            img_format = img.format
            icc_profile = img.info.get("icc_profile")
            rotated = ImageOps.exif_transpose(img).transpose(transpose)

        save_kwargs = {"icc_profile": icc_profile} if icc_profile else {}
        if img_format == "JPEG":
            save_format, mime_type = "JPEG", "image/jpeg"
            save_kwargs["quality"] = 95
            if rotated.mode not in ("RGB", "L", "CMYK"):
                rotated = rotated.convert("RGB")
        elif img_format == "WEBP":
            save_format, mime_type = "WEBP", "image/webp"
            save_kwargs["quality"] = 95
        else:
            save_format, mime_type = "PNG", "image/png"

        output = BytesIO()
        rotated.save(output, format=save_format, **save_kwargs)
        return output.getvalue(), mime_type

    def _sync_rotate_images(
        self,
        images_data: list[tuple[bytes, str]],
        transpose: Image.Transpose,
        prefix: str = "",
    ) -> list[tuple[bytes, str]] | None:
        """旋转所有参考图，任意一张处理失败时返回 None"""
        rotated_images = []
        for image_data, _ in images_data:
            try:
                rotated_images.append(self._rotate_image(image_data, transpose))
            except Exception as e:
                logger.warning(
                    f"[Gemini Image] {prefix}参考图旋转失败，跳过旋转重试: {e}"
                )
                return None
        return rotated_images

    def _sync_rotate_results(
        self, images: list[bytes], transpose: Image.Transpose, prefix: str = ""
    ) -> list[bytes]:
        """把旋转重试生成的图片转回正向，转换失败的图片原样返回"""
        restored = []
        for image_data in images:
            try:
                restored.append(self._rotate_image(image_data, transpose)[0])
            except Exception as e:
                logger.warning(
                    f"[Gemini Image] {prefix}生成图片转回失败，原样发送: {e}"
                )
                restored.append(image_data)
        return restored

    def _resolve_search_types(self, prefix: str = "") -> tuple[str, ...]:
        """按当前接口和模型过滤联网搜索类型，不支持的类型不传"""
        if not self.search_types:
            return ()

        if self.api_type != "gemini":
            logger.warning(
                f"[Gemini Image] {prefix}{self.api_type} 接口不支持联网搜索，已忽略该设置"
            )
            return ()

        supported = get_supported_search_types(self.model)
        search_types = tuple(t for t in self.search_types if t in supported)
        dropped = [
            SEARCH_TYPE_NAMES[t] for t in self.search_types if t not in supported
        ]
        if dropped:
            logger.warning(
                f"[Gemini Image] {prefix}模型 {self.model} 不支持{'/'.join(dropped)}，已忽略"
            )
        return search_types

    def _resolve_thinking_level(
        self, thinking_level: str | None, prefix: str = ""
    ) -> str | None:
        """校验思考等级，当前模型不支持时不传该参数，避免请求被拒绝"""
        if not thinking_level:
            return None

        level = str(thinking_level).strip().lower()
        supported = get_supported_thinking_levels(self.model)
        if level in supported:
            return level

        if supported:
            logger.warning(
                f"[Gemini Image] {prefix}模型 {self.model} 不支持思考等级 {level}（可用: {'/'.join(supported)}），将使用模型默认等级"
            )
        else:
            logger.warning(
                f"[Gemini Image] {prefix}模型 {self.model} 不支持调节思考等级，已忽略该设置"
            )
        return None

    async def _try_generate_with_current_key(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]],
        aspect_ratio: str | None,
        image_size: str | None,
        task_id: str | None = None,
        thinking_level: str | None = None,
        search_types: tuple[str, ...] = (),
    ) -> tuple[list[bytes] | None, str | None, list[tuple[str, str]]]:
        """使用当前 API Key 尝试生成图片"""
        if self.api_type == "gemini":
            return await self._generate_gemini(
                prompt,
                images_data,
                aspect_ratio,
                image_size,
                task_id,
                thinking_level,
                search_types,
            )
        elif self.api_type == "zai":
            # Zai 格式没有思考等级参数
            images, error = await self._generate_zai(
                prompt, images_data, aspect_ratio, image_size, task_id
            )
        else:
            images, error = await self._generate_openai(
                prompt, images_data, aspect_ratio, image_size, task_id, thinking_level
            )
        # 这两种格式不区分报错和没出图，也不统计 token
        self._record(api_requests=1, api_images=1 if images else 0)
        return images, error, []

    def _log_payload(self, payload: dict, provider: str):
        """记录请求负载，隐藏过长的 Base64 数据"""
        try:

            def truncate(obj):
                if isinstance(obj, dict):
                    return {k: truncate(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [truncate(i) for i in obj]
                elif isinstance(obj, str):
                    if len(obj) > 200:
                        return obj[:50] + f"...({len(obj)} chars)..." + obj[-20:]
                    return obj
                else:
                    return obj

            log_payload = truncate(payload)
            logger.debug(f"[Gemini Image] {provider} Payload: {log_payload}")
        except Exception:
            pass

    # ==================== OpenAI Implementation ====================

    async def _generate_openai(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]],
        aspect_ratio: str | None,
        image_size: str | None,
        task_id: str | None = None,
        thinking_level: str | None = None,
    ) -> tuple[list[bytes] | None, str | None]:
        """使用 OpenAI 兼容格式 API 生成图片 (Chat Completions)"""
        prefix = f"[{task_id}] " if task_id else ""

        try:
            # 统一使用 Chat Completions 接口
            payload = self._build_openai_chat_payload(
                prompt, images_data, aspect_ratio, image_size, thinking_level
            )
            endpoint_type = "v1/chat/completions"

            session = self._get_session()
            response_data = await self._make_openai_request(
                session, payload, endpoint_type, task_id, provider="OpenAI"
            )

            images = await self._extract_openai_chat_image(response_data)
            if images:
                return images, None

            return None, self._describe_openai_no_image(response_data, prefix)

        except ApiResponseError as e:
            return None, describe_http_error(e.status, e.text)
        except Exception as e:
            logger.error(f"[Gemini Image] {prefix}OpenAI 生成失败: {e!r}")
            return None, describe_request_error(e)

    def _with_system_message(self, messages: list[dict]) -> list[dict]:
        """OpenAI 格式的接口：配置了系统提示词时放在消息最前面"""
        if not self.system_prompt:
            return messages
        return [{"role": "system", "content": self.system_prompt}, *messages]

    def _build_openai_chat_payload(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]] | None,
        aspect_ratio: str | None,
        image_size: str | None,
        thinking_level: str | None = None,
    ) -> dict:
        """构建 OpenAI Chat Completions 请求负载"""

        message_content = [{"type": "text", "text": f"Generate an image: {prompt}"}]

        # 处理参考图
        if images_data:
            for image_bytes, mime_type in images_data:
                b64_data = base64.b64encode(image_bytes).decode("utf-8")
                image_url = f"data:{mime_type};base64,{b64_data}"
                message_content.append(
                    {"type": "image_url", "image_url": {"url": image_url}}
                )

        payload = {
            "model": self.model,
            "messages": self._with_system_message(
                [{"role": "user", "content": message_content}]
            ),
            "modalities": ["image", "text"],
            "stream": False,
        }

        # OpenAI 兼容层会把 reasoning_effort 映射为 Gemini 的思考等级
        if thinking_level:
            payload["reasoning_effort"] = thinking_level

        # image_config
        image_config = {}
        generation_config = {}

        if aspect_ratio and not images_data:
            image_config["aspectRatio"] = aspect_ratio

        if image_size:
            image_config["imageSize"] = image_size

        if image_config:
            generation_config["imageConfig"] = image_config

        payload["generationConfig"] = generation_config

        self._log_payload(payload, "OpenAI Chat")

        return payload

    async def _make_openai_request(
        self,
        session: aiohttp.ClientSession,
        payload: dict,
        endpoint_type: str,
        task_id: str | None,
        provider: str = "OpenAI",
    ) -> dict | None:
        prefix = f"[{task_id}] " if task_id else ""

        # 构建 URL
        url = f"{self.base_url}/{endpoint_type}"

        api_key = self._get_current_api_key()
        masked_key = api_key[:4] + "****" + api_key[-4:] if len(api_key) > 8 else "****"
        logger.debug(f"[Gemini Image] {prefix}Request URL: {url}, Key: {masked_key}")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        async with session.post(
            url,
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=self.timeout),
            proxy=self.proxy,
        ) as response:
            logger.debug(
                f"[Gemini Image] {prefix}API Response Status: {response.status}"
            )
            if response.status != 200:
                error_text = await response.text()
                error_preview = (
                    error_text[:200] + "..." if len(error_text) > 200 else error_text
                )
                logger.error(
                    f"[Gemini Image] {prefix}{provider} API 错误: {response.status} - {error_preview}"
                )
                raise ApiResponseError(response.status, error_text)
            return await response.json()

    def _describe_openai_no_image(self, response_data: dict | None, prefix: str) -> str:
        """说明 OpenAI 兼容接口为什么没有返回图片"""
        choices = (
            response_data.get("choices") if isinstance(response_data, dict) else None
        )
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        finish_reason = choice.get("finish_reason")
        content = (choice.get("message") or {}).get("content")
        model_text = content if isinstance(content, str) else ""
        logger.warning(
            f"[Gemini Image] {prefix}接口未返回图片 (finish_reason: {finish_reason}, 文本: {model_text[:200]})"
        )
        if finish_reason == "content_filter":
            return SAFETY_BLOCKED_MESSAGE
        if not choice:
            return describe_no_image(None)
        # 部分中转会原样透传 Gemini 的 finishReason（如 SAFETY）
        return describe_no_image(str(finish_reason or "STOP").upper(), model_text)

    async def _download_image_from_url(self, url: str) -> bytes | None:
        """从 URL 下载图片"""
        try:
            session = self._get_session()
            async with session.get(url, timeout=30) as response:
                if response.status == 200:
                    return await response.read()
                else:
                    logger.error(
                        f"[Gemini Image] 下载图片失败: {response.status} - {url}"
                    )
                    return None
        except Exception as e:
            logger.error(f"[Gemini Image] 下载图片异常: {e}")
            return None

    async def _extract_openai_chat_image(
        self, response_data: dict
    ) -> list[bytes] | None:
        """从 OpenAI Chat 响应中提取图片"""
        images = []

        # 0. 检查标准 OpenAI DALL-E 格式 (data 字段)
        if "data" in response_data and isinstance(response_data["data"], list):
            for item in response_data["data"]:
                if isinstance(item, dict):
                    b64_json = item.get("b64_json")
                    url = item.get("url")
                    if b64_json:
                        try:
                            images.append(base64.b64decode(b64_json))
                        except Exception:
                            pass
                    elif url:
                        if url.startswith("http"):
                            img_data = await self._download_image_from_url(url)
                            if img_data:
                                images.append(img_data)
                        else:
                            img_data = self._decode_image_url(url)
                            if img_data:
                                images.append(img_data)

        if "choices" in response_data and response_data["choices"]:
            choice = response_data["choices"][0]
            message = choice.get("message", {})
            content = message.get("content")

            # 1. 检查 message.content 为字符串的情况 (Markdown 图片 / Data URI)
            if isinstance(content, str):
                # 匹配 markdown 图片语法 ![...](url)
                markdown_matches = re.findall(r"!\[.*?\]\((.*?)\)", content)
                for url in markdown_matches:
                    if url.startswith("http"):
                        img_data = await self._download_image_from_url(url)
                        if img_data:
                            images.append(img_data)
                    else:
                        img_data = self._decode_image_url(url)
                        if img_data:
                            images.append(img_data)

                # 匹配纯文本中的 Data URI（排除 markdown 语法中已匹配的部分）
                # 先移除 markdown 图片语法，避免重复解析
                content_without_markdown = re.sub(r"!\[.*?\]\(.*?\)", "", content)
                pattern = re.compile(
                    r"data\s*:\s*image/([a-zA-Z0-9.+-]+)\s*;\s*base64\s*,\s*([-A-Za-z0-9+/=_\s]+)",
                    flags=re.IGNORECASE,
                )
                data_uri_matches = pattern.findall(content_without_markdown)
                for _, b64_str in data_uri_matches:
                    try:
                        images.append(base64.b64decode(b64_str))
                    except Exception:
                        pass

            # 2. 检查 message.content 中的 image_url (Gemini 风格)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        image_url = part.get("image_url", {}).get("url")
                        if image_url:
                            if image_url.startswith("http"):
                                img_data = await self._download_image_from_url(
                                    image_url
                                )
                                if img_data:
                                    images.append(img_data)
                            else:
                                img_data = self._decode_image_url(image_url)
                                if img_data:
                                    images.append(img_data)

            # 3. 检查 message.images 字段 (非标准字段，部分实现可能使用)
            if message.get("images"):
                for img_item in message["images"]:
                    url = None
                    if isinstance(img_item, dict):
                        url = img_item.get("url") or img_item.get("image_url", {}).get(
                            "url"
                        )
                    elif isinstance(img_item, str):
                        url = img_item

                    if url:
                        if url.startswith("http"):
                            img_data = await self._download_image_from_url(url)
                            if img_data:
                                images.append(img_data)
                        else:
                            img_data = self._decode_image_url(url)
                            if img_data:
                                images.append(img_data)

        return images if images else None

    def _decode_image_url(self, url: str) -> bytes | None:
        """解码 data:image/...;base64,... URL"""
        if url.startswith("data:image/") and ";base64," in url:
            try:
                _, _, data_part = url.partition(";base64,")
                return base64.b64decode(data_part)
            except Exception as e:
                logger.error(f"[Gemini Image] Base64 解码失败: {e}")
                return None
        return None

    # ==================== Zai Implementation ====================

    async def _generate_zai(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]],
        aspect_ratio: str | None,
        image_size: str | None,
        task_id: str | None = None,
    ) -> tuple[list[bytes] | None, str | None]:
        """使用 Zai 格式 API 生成图片"""
        prefix = f"[{task_id}] " if task_id else ""

        try:
            payload = self._build_zai_payload(
                prompt, images_data, aspect_ratio, image_size
            )

            # Zai 使用 OpenAI 兼容的 endpoint
            endpoint_type = "v1/chat/completions"
            session = self._get_session()

            # 复用 OpenAI 的请求逻辑
            response_data = await self._make_openai_request(
                session, payload, endpoint_type, task_id, provider="Zai"
            )

            # 尝试使用 OpenAI 兼容的提取逻辑
            images = await self._extract_openai_chat_image(response_data)
            if images:
                return images, None

            return None, self._describe_openai_no_image(response_data, prefix)

        except ApiResponseError as e:
            return None, describe_http_error(e.status, e.text)
        except Exception as e:
            logger.error(f"[Gemini Image] {prefix}Zai 生成失败: {e!r}")
            return None, describe_request_error(e)

    def _build_zai_payload(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]] | None,
        aspect_ratio: str | None,
        image_size: str | None,
    ) -> dict:
        """构建 Zai 请求负载 (OpenAI 格式 + params)"""

        # Zai 不需要 "Generate an image: " 前缀，直接使用 prompt
        message_content = [{"type": "text", "text": prompt}]

        # 处理参考图 (OpenAI Vision 格式)
        if images_data:
            for image_bytes, mime_type in images_data:
                b64_data = base64.b64encode(image_bytes).decode("utf-8")
                image_url = f"data:{mime_type};base64,{b64_data}"
                message_content.append(
                    {"type": "image_url", "image_url": {"url": image_url}}
                )

        payload = {
            "model": self.model,
            "messages": self._with_system_message(
                [{"role": "user", "content": message_content}]
            ),
            "stream": False,
        }

        # Zai 特有参数
        params = {}
        if aspect_ratio and not images_data:
            params["image_aspect_ratio"] = aspect_ratio
        if image_size:
            params["image_resolution"] = image_size

        if params:
            payload["params"] = params

        self._log_payload(payload, "Zai")
        return payload

    async def _make_zai_request(
        self,
        session: aiohttp.ClientSession,
        payload: dict,
        task_id: str | None,
    ) -> dict | None:
        # Deprecated: 使用 _make_openai_request 代替
        pass

    # ==================== Gemini Implementation ====================

    async def _generate_gemini(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]],
        aspect_ratio: str | None,
        image_size: str | None,
        task_id: str | None = None,
        thinking_level: str | None = None,
        search_types: tuple[str, ...] = (),
    ) -> tuple[list[bytes] | None, str | None, list[tuple[str, str]]]:
        """使用 Gemini 格式 API 生成图片"""
        prefix = f"[{task_id}] " if task_id else ""

        try:
            payload = self._build_gemini_payload(
                prompt,
                images_data,
                aspect_ratio,
                image_size,
                thinking_level,
                search_types,
            )

            session = self._get_session()
            response_data = await self._make_gemini_request(session, payload, task_id)

            result_image_data = self._extract_gemini_image(response_data, task_id)
            # 记下接口返回的这次请求的 token 用量：思考 token 按文字输出计，
            # 联网搜索带进来的 token 按输入计
            usage = (response_data or {}).get("usageMetadata") or {}
            image_tokens = sum(
                int(item.get("tokenCount") or 0)
                for item in usage.get("candidatesTokensDetails") or []
                if item.get("modality") == "IMAGE"
            )
            self._record(
                api_requests=1,
                api_images=1 if result_image_data else 0,
                input_tokens=int(usage.get("promptTokenCount") or 0)
                + int(usage.get("toolUsePromptTokenCount") or 0),
                text_tokens=max(
                    0,
                    int(usage.get("candidatesTokenCount") or 0)
                    - image_tokens
                    + int(usage.get("thoughtsTokenCount") or 0),
                ),
                image_tokens=image_tokens,
            )
            if result_image_data:
                sources = self._extract_grounding_sources(response_data, task_id)
                return result_image_data, None, sources

            return None, self._describe_gemini_no_image(response_data, prefix), []

        except ApiResponseError as e:
            self._record(api_requests=1, api_errors=1)
            return None, describe_http_error(e.status, e.text), []
        except Exception as e:
            self._record(api_requests=1, api_errors=1)
            logger.error(f"[Gemini Image] {prefix}Gemini 生成失败: {e!r}")
            return None, describe_request_error(e), []

    def _build_gemini_payload(
        self,
        prompt: str,
        images_data: list[tuple[bytes, str]],
        aspect_ratio: str | None,
        image_size: str | None,
        thinking_level: str | None = None,
        search_types: tuple[str, ...] = (),
    ) -> dict:
        generation_config = {"responseModalities": ["IMAGE"]}
        image_config = {}
        # 如果有参考图，则不传 aspect_ratio，使用参考图的比例
        if aspect_ratio and not images_data:
            image_config["aspectRatio"] = aspect_ratio

        # imageSize 仅 Gemini 3 系列、Nano Banana 2 系列和 Nano Banana 3 支持
        model_name = self.model.lower()
        if image_size and (
            "gemini-3" in model_name
            or "nano-banana-2" in model_name
            or "nano-banana-3" in model_name
        ):
            image_config["imageSize"] = image_size

        if image_config:
            generation_config["imageConfig"] = image_config

        if thinking_level:
            generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}

        safety_settings = []
        if self.safety_settings:
            for category in [
                "HARM_CATEGORY_HARASSMENT",
                "HARM_CATEGORY_HATE_SPEECH",
                "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "HARM_CATEGORY_DANGEROUS_CONTENT",
                "HARM_CATEGORY_CIVIC_INTEGRITY",
            ]:
                safety_settings.append(
                    {"category": category, "threshold": self.safety_settings}
                )

        parts = [{"text": prompt}]

        if images_data:
            for image_data, mime_type in images_data:
                encoded_data = base64.b64encode(image_data).decode("utf-8")
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": encoded_data,
                        }
                    }
                )

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": generation_config,
            "safetySettings": safety_settings,
        }
        if self.system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": self.system_prompt}]}

        if search_types:
            # 只开网页搜索时不传 searchTypes，兼容只支持网页搜索的模型
            google_search = {}
            if search_types != ("web",):
                google_search["searchTypes"] = {
                    SEARCH_TYPE_FIELDS[t]: {} for t in search_types
                }
            payload["tools"] = [{"google_search": google_search}]

        self._log_payload(payload, "Gemini")
        return payload

    async def _make_gemini_request(
        self, session: aiohttp.ClientSession, payload: dict, task_id: str | None = None
    ) -> dict | None:
        prefix = f"[{task_id}] " if task_id else ""
        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"

        api_key = self._get_current_api_key()
        masked_key = api_key[:4] + "****" + api_key[-4:] if len(api_key) > 8 else "****"
        logger.debug(f"[Gemini Image] {prefix}Request URL: {url}, Key: {masked_key}")

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        async with session.post(
            url,
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=self.timeout),
            proxy=self.proxy,
        ) as response:
            logger.debug(
                f"[Gemini Image] {prefix}API Response Status: {response.status}"
            )
            if response.status != 200:
                error_text = await response.text()
                # 截断过长的错误信息
                error_preview = (
                    error_text[:200] + "..." if len(error_text) > 200 else error_text
                )
                logger.error(
                    f"[Gemini Image] {prefix}Gemini API 错误: {response.status} - {error_preview}"
                )
                raise ApiResponseError(response.status, error_text)
            return await response.json()

    def _describe_gemini_no_image(self, response: dict | None, prefix: str) -> str:
        """说明 Gemini 为什么没有返回图片"""
        if not isinstance(response, dict):
            response = {}
        block_reason = (response.get("promptFeedback") or {}).get("blockReason")
        candidates = response.get("candidates") or []
        candidate = candidates[0] if candidates else {}
        finish_reason = candidate.get("finishReason")
        model_text = " ".join(
            part["text"]
            for part in (candidate.get("content") or {}).get("parts") or []
            if isinstance(part.get("text"), str) and not part.get("thought")
        )
        logger.warning(
            f"[Gemini Image] {prefix}接口未返回图片 (blockReason: {block_reason}, finishReason: {finish_reason}, 文本: {model_text[:200]})"
        )
        if candidate and not finish_reason:
            finish_reason = "STOP"
        return describe_no_image(finish_reason, model_text, block_reason)

    def _extract_gemini_image(
        self, response: dict, task_id: str | None = None
    ) -> list[bytes] | None:
        """从 API 响应中提取图片数据"""
        prefix = f"[{task_id}] " if task_id else ""
        try:
            candidates = response.get("candidates", [])
            logger.debug(f"[Gemini Image] {prefix}Candidates count: {len(candidates)}")
            if not candidates:
                return None

            parts = candidates[0].get("content", {}).get("parts", [])
            images = []
            for part in parts:
                # 跳过思考过程中的草稿图，最终图片会以普通 part 返回
                if part.get("thought"):
                    continue
                inline_data = part.get("inline_data") or part.get("inlineData")
                if inline_data:
                    data = inline_data.get("data")
                    if data:
                        images.append(base64.b64decode(data))

            return images if images else None

        except Exception as e:
            logger.error(f"[Gemini Image] 解析响应失败: {e}")
            return None

    def _extract_grounding_sources(
        self, response: dict, task_id: str | None = None
    ) -> list[tuple[str, str]]:
        """提取联网搜索的来源网页 [(标题, 链接)]，图片搜索要求向用户展示来源网页"""
        prefix = f"[{task_id}] " if task_id else ""
        try:
            candidates = response.get("candidates") or []
            if not candidates:
                return []

            metadata = (
                candidates[0].get("groundingMetadata")
                or candidates[0].get("grounding_metadata")
                or {}
            )
            queries = (metadata.get("webSearchQueries") or []) + (
                metadata.get("imageSearchQueries") or []
            )
            if queries:
                logger.info(f"[Gemini Image] {prefix}联网搜索关键词: {queries}")

            chunks = (
                metadata.get("groundingChunks")
                or metadata.get("grounding_chunks")
                or []
            )
            sources = []
            seen_uris = set()
            for chunk in chunks:
                web = chunk.get("web") or {}
                image = chunk.get("image") or {}
                # 图片来源要展示其所在网页，而不是图片文件本身
                uri = (
                    web.get("uri") or image.get("sourceUri") or image.get("source_uri")
                )
                title = web.get("title") or image.get("title") or image.get("domain")
                if uri and uri not in seen_uris:
                    seen_uris.add(uri)
                    sources.append((title or "", uri))
            return sources

        except Exception as e:
            logger.error(f"[Gemini Image] {prefix}解析联网搜索来源失败: {e}")
            return []
