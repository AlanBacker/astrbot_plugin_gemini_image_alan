from __future__ import annotations

import ast
import asyncio
import base64
import json
import logging
import sys
import tempfile
import types
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image

# 测试环境没有 AstrBot 时，用最小桩模块替代
if "astrbot.api" not in sys.modules:
    astrbot_module = types.ModuleType("astrbot")
    astrbot_api_module = types.ModuleType("astrbot.api")
    astrbot_api_module.logger = logging.getLogger("gemini_image_test")
    astrbot_module.api = astrbot_api_module
    sys.modules.setdefault("astrbot", astrbot_module)
    sys.modules.setdefault("astrbot.api", astrbot_api_module)

try:
    import aiohttp
except ImportError:
    aiohttp = types.ModuleType("aiohttp")
    aiohttp.ClientError = type("ClientError", (Exception,), {})
    aiohttp.ClientConnectionError = type(
        "ClientConnectionError", (aiohttp.ClientError,), {}
    )
    aiohttp.ContentTypeError = type("ContentTypeError", (aiohttp.ClientError,), {})
    sys.modules["aiohttp"] = aiohttp

from gemini_generator import (
    ApiResponseError,
    GeminiImageGenerator,
    describe_http_error,
    describe_request_error,
    get_supported_search_types,
    get_supported_thinking_levels,
)
from usage_stats import UsageStats


def make_generator(
    model: str,
    api_type: str = "gemini",
    search_types: tuple[str, ...] = (),
    rotate_retry_angles: tuple[int, ...] = (180, 90),
    system_prompt: str = "",
) -> GeminiImageGenerator:
    return GeminiImageGenerator(
        api_keys=["key"],
        base_url="https://generativelanguage.googleapis.com",
        model=model,
        api_type=api_type,
        search_types=search_types,
        rotate_retry_angles=rotate_retry_angles,
        system_prompt=system_prompt,
    )


def make_marked_image() -> Image.Image:
    """左上角有红块、其余是蓝色的 40x20 图片，用来判断方向"""
    img = Image.new("RGB", (40, 20), (0, 0, 255))
    img.paste((255, 0, 0), (0, 0, 10, 10))
    return img


def make_marked_png() -> bytes:
    output = BytesIO()
    make_marked_image().save(output, format="PNG")
    return output.getvalue()


def red_corner(image_data: bytes) -> str:
    with Image.open(BytesIO(image_data)) as img:
        rgb = img.convert("RGB")
        corners = {
            "左上": (5, 5),
            "右上": (rgb.width - 6, 5),
            "左下": (5, rgb.height - 6),
            "右下": (rgb.width - 6, rgb.height - 6),
        }
        return next(name for name, xy in corners.items() if rgb.getpixel(xy)[0] > 200)


class ThinkingLevelTests(unittest.TestCase):
    def test_supported_levels_follow_model(self):
        self.assertEqual(
            get_supported_thinking_levels("gemini-nano-banana-3"),
            ("minimal", "medium", "high"),
        )
        self.assertEqual(
            get_supported_thinking_levels("gemini-nano-banana-2.1"),
            ("minimal", "medium", "high"),
        )
        self.assertEqual(
            get_supported_thinking_levels("gemini-3.1-flash-image"),
            ("minimal", "high"),
        )
        self.assertEqual(
            get_supported_thinking_levels("gemini-3.1-flash-lite-image"),
            ("minimal", "high"),
        )
        self.assertEqual(get_supported_thinking_levels("gemini-2.5-flash-image"), ())
        self.assertEqual(
            get_supported_thinking_levels("gemini-3-pro-image-preview"), ()
        )

    def test_nano_banana_payload_contains_thinking_level_and_size(self):
        for model in ("gemini-nano-banana-2.1", "gemini-nano-banana-3"):
            with self.subTest(model=model):
                generator = make_generator(model)
                level = generator._resolve_thinking_level("High")

                payload = generator._build_gemini_payload(
                    "cat", [], "16:9", "2K", level
                )

                self.assertEqual(
                    payload["generationConfig"]["thinkingConfig"],
                    {"thinkingLevel": "high"},
                )
                self.assertEqual(
                    payload["generationConfig"]["imageConfig"],
                    {"aspectRatio": "16:9", "imageSize": "2K"},
                )

    def test_unsupported_level_is_dropped(self):
        generator = make_generator("gemini-3.1-flash-image")
        with self.assertLogs("gemini_image_test", level="WARNING"):
            level = generator._resolve_thinking_level("medium")
        self.assertIsNone(level)

        payload = generator._build_gemini_payload("cat", [], "1:1", "1K", level)
        self.assertNotIn("thinkingConfig", payload["generationConfig"])

    def test_model_without_thinking_control_ignores_level(self):
        generator = make_generator("gemini-2.5-flash-image")
        with self.assertLogs("gemini_image_test", level="WARNING"):
            self.assertIsNone(generator._resolve_thinking_level("high"))
        self.assertIsNone(generator._resolve_thinking_level(None))

    def test_openai_payload_uses_reasoning_effort(self):
        generator = make_generator("gemini-nano-banana-2.1", api_type="openai")

        with_level = generator._build_openai_chat_payload(
            "cat", None, "1:1", "1K", "minimal"
        )
        without_level = generator._build_openai_chat_payload("cat", None, "1:1", "1K")

        self.assertEqual(with_level["reasoning_effort"], "minimal")
        self.assertNotIn("reasoning_effort", without_level)

    def test_thought_images_are_not_returned(self):
        generator = make_generator("gemini-nano-banana-2.1")
        draft = base64.b64encode(b"draft").decode()
        final = base64.b64encode(b"final").decode()
        response = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "planning"},
                            {"thought": True, "inlineData": {"data": draft}},
                            {"inlineData": {"data": final}},
                        ]
                    }
                }
            ]
        }

        self.assertEqual(generator._extract_gemini_image(response), [b"final"])

    def test_command_and_llm_tool_pass_thinking_level(self):
        module = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        callers = []
        for node in ast.walk(module):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_generate_and_send_image_async"
            ):
                callers.append({keyword.arg for keyword in node.keywords})

        self.assertEqual(len(callers), 2)
        for keywords in callers:
            self.assertIn("thinking_level", keywords)


GROUNDED_RESPONSE = {
    "candidates": [
        {
            "content": {
                "parts": [{"inlineData": {"data": base64.b64encode(b"img").decode()}}]
            },
            "groundingMetadata": {
                "webSearchQueries": ["上海 天气"],
                "imageSearchQueries": ["Timareta butterfly"],
                "groundingChunks": [
                    {"web": {"uri": "https://weather.example/sh", "title": "天气网"}},
                    {
                        "image": {
                            "sourceUri": "https://bugs.example/timareta",
                            "imageUri": "https://bugs.example/timareta.jpg",
                            "domain": "bugs.example",
                        }
                    },
                    {"web": {"uri": "https://weather.example/sh", "title": "重复"}},
                    {"web": {"uri": "https://no-title.example"}},
                ],
            },
        }
    ]
}


class SearchGroundingTests(unittest.IsolatedAsyncioTestCase):
    def test_supported_search_types_follow_model(self):
        self.assertEqual(
            get_supported_search_types("gemini-nano-banana-3"), ("web", "image")
        )
        self.assertEqual(
            get_supported_search_types("gemini-nano-banana-2.1"), ("web", "image")
        )
        self.assertEqual(
            get_supported_search_types("gemini-3.1-flash-image"), ("web", "image")
        )
        self.assertEqual(
            get_supported_search_types("gemini-3-pro-image-preview"), ("web",)
        )
        self.assertEqual(get_supported_search_types("gemini-3.1-flash-lite-image"), ())
        self.assertEqual(get_supported_search_types("gemini-2.5-flash-image"), ())

    def test_payload_tools_for_each_search_mode(self):
        generator = make_generator("gemini-nano-banana-2.1")
        cases = {
            ("web",): [{"google_search": {}}],
            ("image",): [{"google_search": {"searchTypes": {"imageSearch": {}}}}],
            ("web", "image"): [
                {"google_search": {"searchTypes": {"webSearch": {}, "imageSearch": {}}}}
            ],
        }
        for search_types, tools in cases.items():
            payload = generator._build_gemini_payload(
                "cat", [], "1:1", "1K", None, search_types
            )
            self.assertEqual(payload["tools"], tools)

        payload = generator._build_gemini_payload("cat", [], "1:1", "1K")
        self.assertNotIn("tools", payload)

    def test_unsupported_search_types_are_dropped(self):
        generator = make_generator(
            "gemini-3-pro-image-preview", search_types=("web", "image")
        )
        with self.assertLogs("gemini_image_test", level="WARNING"):
            self.assertEqual(generator._resolve_search_types(), ("web",))

        generator = make_generator("gemini-2.5-flash-image", search_types=("web",))
        with self.assertLogs("gemini_image_test", level="WARNING"):
            self.assertEqual(generator._resolve_search_types(), ())

        generator = make_generator(
            "gemini-nano-banana-2.1", api_type="openai", search_types=("web",)
        )
        with self.assertLogs("gemini_image_test", level="WARNING"):
            self.assertEqual(generator._resolve_search_types(), ())

        self.assertEqual(
            make_generator("gemini-nano-banana-2.1")._resolve_search_types(), ()
        )

    async def test_gemini_returns_deduplicated_sources(self):
        generator = make_generator(
            "gemini-nano-banana-2.1", search_types=("web", "image")
        )
        sent_payloads = []

        async def fake_request(session, payload, task_id=None):
            sent_payloads.append(payload)
            return GROUNDED_RESPONSE

        generator._get_session = lambda: None
        generator._make_gemini_request = fake_request

        images, error, sources = await generator.generate_image("画蝴蝶")

        self.assertIsNone(error)
        self.assertEqual(images, [b"img"])
        self.assertEqual(
            sources,
            [
                ("天气网", "https://weather.example/sh"),
                ("bugs.example", "https://bugs.example/timareta"),
                ("", "https://no-title.example"),
            ],
        )
        self.assertIn("tools", sent_payloads[0])

    async def test_openai_result_has_empty_sources(self):
        generator = make_generator("gemini-nano-banana-2.1", api_type="openai")

        async def fake_openai(*args, **kwargs):
            return [b"img"], None

        generator._generate_openai = fake_openai

        self.assertEqual(await generator.generate_image("cat"), ([b"img"], None, []))

    def test_sources_are_only_sent_when_display_is_enabled(self):
        module = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        guards = [
            ast.unparse(node.test)
            for node in ast.walk(module)
            if isinstance(node, ast.If)
            and any(
                isinstance(child, ast.Attribute)
                and child.attr == "_format_grounding_sources"
                for child in ast.walk(node)
            )
        ]

        self.assertEqual(guards, ["sources and self.show_grounding_sources"])

    def test_sources_are_formatted_as_links(self):
        module = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        plugin_class = next(
            node
            for node in module.body
            if isinstance(node, ast.ClassDef) and node.name == "GeminiImagePlugin"
        )
        method = next(
            node
            for node in plugin_class.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_format_grounding_sources"
        )
        method.decorator_list = []
        namespace = {}
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                "<format-sources>",
                "exec",
            ),
            namespace,
        )

        text = namespace["_format_grounding_sources"](
            [("天气网", "https://weather.example/sh"), ("", "https://no-title.example")]
        )

        self.assertEqual(
            text,
            "🔎 参考来源:\n"
            "1. 天气网 https://weather.example/sh\n"
            "2. https://no-title.example",
        )


class RotateRetryTests(unittest.IsolatedAsyncioTestCase):
    def make_counting_generator(self, succeed_on: int | None, **kwargs):
        """前 succeed_on 次请求失败，之后原样返回收到的第一张参考图"""
        generator = make_generator("gemini-nano-banana-2.1", **kwargs)
        received = []

        async def fake_try(prompt, images_data, *args):
            received.append(images_data)
            if succeed_on is not None and len(received) > succeed_on:
                return [images_data[0][0]], None, [("来源", "https://a.example")]
            return None, f"第{len(received)}次失败", []

        async def no_wait(attempt):
            return None

        generator._try_generate_with_current_key = fake_try
        generator._wait_before_retry = no_wait
        return generator, received

    async def test_rotated_retry_succeeds_and_turns_result_back(self):
        generator, received = self.make_counting_generator(succeed_on=3)
        image = make_marked_png()

        images, error, sources = await generator.generate_image(
            "改成水彩", [(image, "image/png")]
        )

        self.assertIsNone(error)
        self.assertEqual(len(received), 4)
        self.assertTrue(all(r[0][0] == image for r in received[:3]))
        # 第4次请求收到的是旋转后的参考图，红点转到了右下角
        self.assertEqual(received[3][0][1], "image/png")
        self.assertEqual(red_corner(received[3][0][0]), "右下")
        # 返回给用户的图片已经转回来
        self.assertEqual(red_corner(images[0]), "左上")
        self.assertEqual(sources, [("来源", "https://a.example")])

    async def test_quarter_turn_retry_after_half_turn_fails(self):
        generator, received = self.make_counting_generator(succeed_on=6)
        image = make_marked_png()

        images, error, _ = await generator.generate_image(
            "改成水彩", [(image, "image/png")]
        )

        self.assertIsNone(error)
        self.assertEqual(len(received), 7)
        self.assertTrue(all(red_corner(r[0][0]) == "右下" for r in received[3:6]))
        # 第7次请求收到的是原图顺时针旋转 90 度后的竖图，左上角的红块转到了右上角
        with Image.open(BytesIO(received[6][0][0])) as quarter:
            self.assertEqual(quarter.size, (20, 40))
        self.assertEqual(red_corner(received[6][0][0]), "右上")
        # 返回给用户的图片已经转回原方向
        with Image.open(BytesIO(images[0])) as restored:
            self.assertEqual(restored.size, (40, 20))
        self.assertEqual(red_corner(images[0]), "左上")

    async def test_rotated_retry_uses_same_attempt_count(self):
        generator, received = self.make_counting_generator(succeed_on=None)

        images, error, _ = await generator.generate_image(
            "改成水彩", [(make_marked_png(), "image/png")]
        )

        self.assertIsNone(images)
        self.assertEqual(len(received), 9)
        self.assertEqual(error, "第9次失败")

    async def test_each_rotation_angle_can_be_turned_off(self):
        # 只开 90 度：常规 3 次后直接把原图旋转 90 度
        generator, received = self.make_counting_generator(
            succeed_on=None, rotate_retry_angles=(90,)
        )
        _, error, _ = await generator.generate_image(
            "改成水彩", [(make_marked_png(), "image/png")]
        )
        self.assertEqual(len(received), 6)
        self.assertEqual(error, "第6次失败")
        self.assertTrue(all(red_corner(r[0][0]) == "右上" for r in received[3:]))

        # 只开 180 度：旋转 180 度那一轮失败后不再试 90 度
        generator, received = self.make_counting_generator(
            succeed_on=None, rotate_retry_angles=(180,)
        )
        _, error, _ = await generator.generate_image(
            "改成水彩", [(make_marked_png(), "image/png")]
        )
        self.assertEqual(len(received), 6)
        self.assertEqual(error, "第6次失败")
        self.assertTrue(all(red_corner(r[0][0]) == "右下" for r in received[3:]))

    async def test_no_rotated_retry_when_disabled_or_text_only(self):
        generator, received = self.make_counting_generator(
            succeed_on=None, rotate_retry_angles=()
        )
        _, error, _ = await generator.generate_image(
            "改成水彩", [(make_marked_png(), "image/png")]
        )
        self.assertEqual(len(received), 3)
        self.assertEqual(error, "第3次失败")

        generator, received = self.make_counting_generator(succeed_on=None)
        await generator.generate_image("画猫")
        self.assertEqual(len(received), 3)

    async def test_unreadable_reference_image_skips_rotated_retry(self):
        generator, received = self.make_counting_generator(succeed_on=None)

        with self.assertLogs("gemini_image_test", level="WARNING"):
            _, error, _ = await generator.generate_image(
                "改成水彩", [(b"RIFF\x00\x00\x00\x00WEBPbroken", "image/webp")]
            )

        self.assertEqual(len(received), 3)
        self.assertEqual(error, "第3次失败")

    def test_rotation_keeps_jpeg_and_follows_exif_orientation(self):
        exif = Image.Exif()
        exif[0x0112] = 3  # 显示时需要旋转 180 度
        output = BytesIO()
        make_marked_image().save(output, format="JPEG", quality=95, exif=exif)

        rotated, mime_type = GeminiImageGenerator._rotate_image(
            output.getvalue(), Image.Transpose.ROTATE_180
        )

        self.assertEqual(mime_type, "image/jpeg")
        with Image.open(BytesIO(rotated)) as result:
            self.assertEqual(result.size, (40, 20))
            self.assertNotIn(0x0112, result.getexif())
        # 用户看到的是红块在右下角的图，旋转 180 度后回到左上角
        self.assertEqual(red_corner(rotated), "左上")

    async def test_notify_callback_runs_before_each_rotation_round(self):
        notified_after = []
        for succeed_on, expected in (
            (3, [(180, 3)]),
            (6, [(180, 3), (90, 6)]),
            (None, [(180, 3), (90, 6)]),
        ):
            generator, received = self.make_counting_generator(succeed_on=succeed_on)

            async def notify(angle, received=received):
                notified_after.append((angle, len(received)))

            notified_after.clear()
            await generator.generate_image(
                "改成水彩", [(make_marked_png(), "image/png")], on_rotate_retry=notify
            )
            self.assertEqual(notified_after, expected)

        # 常规重试成功、关闭旋转重试、文生图时都不提醒
        for succeed_on, angles, images in (
            (1, (180, 90), [(make_marked_png(), "image/png")]),
            (None, (), [(make_marked_png(), "image/png")]),
            (None, (180, 90), None),
        ):
            generator, received = self.make_counting_generator(
                succeed_on=succeed_on, rotate_retry_angles=angles
            )
            notified_after.clear()

            async def notify(angle):
                notified_after.append(angle)

            await generator.generate_image("改成水彩", images, on_rotate_retry=notify)
            self.assertEqual(notified_after, [])

    async def test_notify_message_is_sent_and_send_errors_are_swallowed(self):
        module = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        plugin_class = next(
            node
            for node in module.body
            if isinstance(node, ast.ClassDef) and node.name == "GeminiImagePlugin"
        )
        method = next(
            node
            for node in plugin_class.body
            if isinstance(node, ast.AsyncFunctionDef)
            and node.name == "_notify_rotate_retry"
        )

        class FakeChain:
            def message(self, text):
                self.text = text
                return self

        namespace = {
            "MessageChain": FakeChain,
            "logger": logging.getLogger("gemini_image_test"),
        }
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                "<notify-rotate-retry>",
                "exec",
            ),
            namespace,
        )
        notify = namespace["_notify_rotate_retry"]
        sent = []

        class FakeContext:
            async def send_message(self, origin, chain):
                sent.append((origin, chain.text))

        plugin = types.SimpleNamespace(context=FakeContext(), rotate_retry_180=True)
        await notify(plugin, "qq:GroupMessage:1", 180)
        await notify(plugin, "qq:GroupMessage:1", 90)
        # 关闭 180 度时，90 度就是第一轮
        plugin.rotate_retry_180 = False
        await notify(plugin, "qq:GroupMessage:1", 90)
        first = "⚠️ 初次生成失败，正在旋转参考图尝试绕过，请稍候..."
        again = "⚠️ 旋转后仍未成功，正在换个角度再尝试绕过，请稍候..."
        self.assertEqual(
            sent,
            [
                ("qq:GroupMessage:1", first),
                ("qq:GroupMessage:1", again),
                ("qq:GroupMessage:1", first),
            ],
        )

        class BrokenContext:
            async def send_message(self, origin, chain):
                raise RuntimeError("offline")

        plugin.context = BrokenContext()
        with self.assertLogs("gemini_image_test", level="WARNING"):
            await notify(plugin, "qq:GroupMessage:1", 180)

    def test_notify_option_controls_callback(self):
        schema = json.loads(Path("_conf_schema.json").read_text(encoding="utf-8-sig"))
        option = schema["generate_config"]["items"]["notify_rotate_retry"]
        self.assertEqual(option["type"], "bool")
        self.assertIs(option["default"], True)

        module = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        keyword = next(
            k
            for node in ast.walk(module)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "generate_image"
            for k in node.keywords
            if k.arg == "on_rotate_retry"
        )
        # 关闭提醒时必须传 None，而不是返回 None 的函数
        self.assertIsInstance(keyword.value, ast.IfExp)
        self.assertEqual(ast.unparse(keyword.value.test), "self.notify_rotate_retry")
        self.assertIsInstance(keyword.value.body, ast.Lambda)
        self.assertEqual([arg.arg for arg in keyword.value.body.args.args], ["angle"])
        self.assertIsNone(keyword.value.orelse.value)

    def test_rotate_retry_options_default_to_on(self):
        schema = json.loads(Path("_conf_schema.json").read_text(encoding="utf-8-sig"))
        for key in ("rotate_retry", "rotate_retry_180", "rotate_retry_90"):
            option = schema["generate_config"]["items"][key]
            self.assertEqual(option["type"], "bool")
            self.assertIs(option["default"], True)

        module = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(module)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "GeminiImageGenerator"
        ]
        self.assertEqual(len(calls), 1)
        angles_expr = next(
            k.value for k in calls[0].keywords if k.arg == "rotate_retry_angles"
        )
        code = compile(ast.Expression(body=angles_expr), "<angles>", "eval")
        # (总开关, 180度, 90度) -> 生成器收到的旋转角度
        for flags, expected in (
            ((True, True, True), (180, 90)),
            ((True, False, True), (90,)),
            ((True, True, False), (180,)),
            ((True, False, False), ()),
            ((False, True, True), ()),
        ):
            plugin = types.SimpleNamespace(
                rotate_retry=flags[0],
                rotate_retry_180=flags[1],
                rotate_retry_90=flags[2],
            )
            with self.subTest(flags=flags):
                self.assertEqual(eval(code, {"self": plugin}), expected)


class SystemPromptTests(unittest.TestCase):
    PROMPT = "统一使用水彩画风，不要出现文字"

    def test_gemini_payload_sends_system_instruction(self):
        generator = make_generator(
            "gemini-nano-banana-2.1", system_prompt=f"  {self.PROMPT}\n"
        )
        payload = generator._build_gemini_payload("cat", [], "1:1", "1K")
        self.assertEqual(
            payload["systemInstruction"], {"parts": [{"text": self.PROMPT}]}
        )
        # 用户的提示词不受影响
        self.assertEqual(payload["contents"], [{"parts": [{"text": "cat"}]}])

    def test_empty_system_prompt_is_not_sent(self):
        for value in ("", "  \n ", None):
            with self.subTest(value=value):
                generator = make_generator(
                    "gemini-nano-banana-2.1", system_prompt=value
                )
                payload = generator._build_gemini_payload("cat", [], "1:1", "1K")
                self.assertNotIn("systemInstruction", payload)
                for api_type, build in (
                    ("openai", "_build_openai_chat_payload"),
                    ("zai", "_build_zai_payload"),
                ):
                    generator.api_type = api_type
                    payload = getattr(generator, build)("cat", None, "1:1", "1K")
                    self.assertEqual([m["role"] for m in payload["messages"]], ["user"])

    def test_openai_format_payloads_put_system_message_first(self):
        for api_type, build in (
            ("openai", "_build_openai_chat_payload"),
            ("zai", "_build_zai_payload"),
        ):
            with self.subTest(api_type=api_type):
                generator = make_generator(
                    "gemini-nano-banana-2.1",
                    api_type=api_type,
                    system_prompt=self.PROMPT,
                )
                payload = getattr(generator, build)(
                    "cat", [(b"img", "image/png")], "1:1", "1K"
                )
                messages = payload["messages"]
                self.assertEqual(
                    messages[0], {"role": "system", "content": self.PROMPT}
                )
                self.assertEqual(messages[1]["role"], "user")
                self.assertEqual(
                    [part["type"] for part in messages[1]["content"]],
                    ["text", "image_url"],
                )

    def test_option_is_read_from_config_and_passed_to_generator(self):
        schema = json.loads(Path("_conf_schema.json").read_text(encoding="utf-8-sig"))
        option = schema["generate_config"]["items"]["system_prompt"]
        self.assertEqual(option["type"], "text")
        self.assertEqual(option["default"], "")

        module = ast.parse(Path("main.py").read_text(encoding="utf-8"))
        call = next(
            node
            for node in ast.walk(module)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "GeminiImageGenerator"
        )
        self.assertIn(
            "system_prompt=self.system_prompt",
            [ast.unparse(k) for k in call.keywords],
        )
        assignment = next(
            node
            for node in ast.walk(module)
            if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == "self.system_prompt"
        )
        self.assertIn("generate_config.get('system_prompt')", ast.unparse(assignment))

    def test_unsupported_model_error_is_explained(self):
        text = (
            '{"error": {"code": 400, "message": "Developer instruction is not '
            'enabled for models/gemini-2.0-flash-exp-image-generation"}}'
        )
        self.assertIn("不支持系统提示词", describe_http_error(400, text))


class ErrorMessageTests(unittest.IsolatedAsyncioTestCase):
    def test_http_errors_are_explained(self):
        cases = [
            (401, "", "API Key 无效"),
            (
                400,
                '{"message": "API key not valid. Please pass a valid API key."}',
                "API Key 无效",
            ),
            (
                400,
                '{"message": "User location is not supported for the API use."}',
                "地区不支持",
            ),
            (403, "PERMISSION_DENIED", "没有使用该模型的权限"),
            (404, "models/foo is not found", "找不到配置的模型"),
            (413, "", "参考图太大"),
            (429, "RESOURCE_EXHAUSTED", "额度已用完"),
            (500, "Internal error encountered.", "服务器繁忙"),
            (503, "The model is overloaded.", "服务器繁忙"),
            (400, "Request contains an invalid argument.", "请求被生图服务器拒绝"),
            # 安全设置参数错误不能当成审核拦截
            (
                400,
                "Invalid value at 'safety_settings[4].threshold'",
                "请求被生图服务器拒绝",
            ),
            (400, '{"error": {"code": "content_policy_violation"}}', "安全审核"),
            (418, "", "HTTP 418"),
        ]
        for status, text, expected in cases:
            with self.subTest(status=status, text=text):
                self.assertIn(expected, describe_http_error(status, text))

    def test_request_exceptions_are_explained(self):
        cases = [
            (ApiResponseError(429, ""), "额度已用完"),
            (asyncio.TimeoutError(), "响应超时"),
            (aiohttp.ClientConnectionError("refused"), "连接不上生图服务器"),
            (ValueError("Expecting value"), "无法识别"),
            (aiohttp.ClientError("payload"), "通信时出错"),
            (KeyError("x"), "出现异常"),
        ]
        for error, expected in cases:
            with self.subTest(error=error):
                self.assertIn(expected, describe_request_error(error))

    async def run_gemini(self, response=None, error=None):
        generator = make_generator("gemini-nano-banana-2.1")

        async def fake_request(session, payload, task_id=None):
            if error:
                raise error
            return response

        generator._get_session = lambda: None
        generator._make_gemini_request = fake_request
        return await generator._generate_gemini("画猫", [], "1:1", "1K")

    async def test_gemini_no_image_reasons(self):
        cases = [
            ({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}, "安全审核"),
            ({"candidates": [{"finishReason": "IMAGE_SAFETY"}]}, "安全审核"),
            ({"candidates": [{"finishReason": "RECITATION"}]}, "版权"),
            (
                {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "thinking"},
                                    {"text": "I can't draw\nthat person."},
                                ]
                            },
                        }
                    ]
                },
                "模型这次没有画出图片，换个描述再试试（模型回复：I can't draw that person.）",
            ),
            ({"candidates": [{"finishReason": "NO_IMAGE"}]}, "模型这次没有画出图片"),
            ({"candidates": []}, "生图服务器没有返回图片"),
        ]
        for response, expected in cases:
            with (
                self.subTest(response=response),
                self.assertLogs("gemini_image_test", level="WARNING"),
            ):
                images, error, _ = await self.run_gemini(response=response)
                self.assertIsNone(images)
                self.assertIn(expected, error)

    async def test_gemini_http_error_is_explained(self):
        images, error, _ = await self.run_gemini(
            error=ApiResponseError(429, "RESOURCE_EXHAUSTED")
        )
        self.assertIsNone(images)
        self.assertEqual(error, "请求太频繁或 API 额度已用完，请稍后再试")

        with self.assertLogs("gemini_image_test", level="ERROR"):
            images, error, _ = await self.run_gemini(error=asyncio.TimeoutError())
        self.assertEqual(error, "生图服务器响应超时，请稍后再试")

    async def test_openai_no_image_reasons(self):
        generator = make_generator("gemini-nano-banana-2.1", api_type="openai")
        responses = iter(
            [
                {"choices": [{"finish_reason": "content_filter", "message": {}}]},
                {"choices": [{"finish_reason": "SAFETY", "message": {}}]},
                {"choices": [{"message": {"content": "抱歉，我无法生成这张图片"}}]},
                {"choices": []},
            ]
        )

        async def fake_request(session, payload, endpoint_type, task_id, provider):
            return next(responses)

        generator._get_session = lambda: None
        generator._make_openai_request = fake_request
        expected = [
            "安全审核",
            "安全审核",
            "（模型回复：抱歉，我无法生成这张图片）",
            "生图服务器没有返回图片",
        ]
        for text in expected:
            with self.assertLogs("gemini_image_test", level="WARNING"):
                images, error = await generator._generate_openai(
                    "画猫", [], "1:1", "1K"
                )
            self.assertIsNone(images)
            self.assertIn(text, error)

    async def test_final_error_has_no_technical_prefix(self):
        generator = make_generator("gemini-nano-banana-2.1")

        async def fake_try(*args):
            return None, "生图服务器繁忙或暂时出了故障，请稍后再试", []

        async def no_wait(attempt):
            return None

        generator._try_generate_with_current_key = fake_try
        generator._wait_before_retry = no_wait

        _, error, _ = await generator.generate_image("画猫")
        self.assertEqual(error, "生图服务器繁忙或暂时出了故障，请稍后再试")

        generator.api_keys = []
        _, error, _ = await generator.generate_image("画猫")
        self.assertIn("请联系管理员", error)


class RelayTests(unittest.IsolatedAsyncioTestCase):
    """先走外部中继，中继没出图时改走 API"""

    def start_relay(self, status: int, body: dict, reply=None) -> str:
        """起一个本地中继，按给定状态码和内容回复，并记下收到的请求

        reply: 可选，按 (第几次请求, 请求体) 返回 (状态码, 内容)，每次回复不同时使用
        """
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        received = self.received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length))
                received.append((self.path, self.headers.get("Authorization"), payload))
                code, content = (
                    reply(len(received), payload) if reply else (status, body)
                )
                data = json.dumps(content).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/"

    def make_relay_generator(self, relay_url: str):
        generator = GeminiImageGenerator(
            api_keys=["key"],
            base_url="https://generativelanguage.googleapis.com",
            model="gemini-nano-banana-3",
            relay_url=relay_url,
            relay_token="secret",
            relay_timeout=20,
        )
        self.api_calls = []

        async def fake_try(prompt, images_data, *args):
            self.api_calls.append(prompt)
            return [b"api-image"], None, []

        generator._try_generate_with_current_key = fake_try
        self.addAsyncCleanup(generator.close_session)
        return generator

    async def test_relay_image_skips_api(self):
        relay_image = base64.b64encode(b"relay-image").decode()
        url = self.start_relay(
            200, {"images": [{"mime_type": "image/jpeg", "data": relay_image}]}
        )
        generator = self.make_relay_generator(url)
        reference = make_marked_png()

        images, error, sources = await generator.generate_image(
            "画只猫", [(reference, "image/png")], aspect_ratio=None, image_size="1K"
        )

        self.assertEqual((images, error, sources), ([b"relay-image"], None, []))
        self.assertEqual(self.api_calls, [])
        path, auth, payload = self.received[0]
        self.assertEqual((path, auth), ("/generate", "Bearer secret"))
        self.assertEqual(payload["prompt"], "画只猫")
        self.assertEqual(payload["image_size"], "1K")
        self.assertIsNone(payload["aspect_ratio"])
        self.assertEqual(base64.b64decode(payload["images"][0]["data"]), reference)

    async def test_relay_failure_or_outage_falls_back_to_api(self):
        url = self.start_relay(429, {"error": "quota used up"})
        for relay_url in (url, "http://127.0.0.1:9"):
            generator = self.make_relay_generator(relay_url)

            images, error, _ = await generator.generate_image("画只猫")

            self.assertEqual((images, error), ([b"api-image"], None))
            self.assertEqual(self.api_calls, ["画只猫"])

    def make_api_always_fail(self, generator):
        """API 每次都失败，重试也不等待，用来走到旋转重试"""

        async def fail_try(prompt, images_data, *args):
            self.api_calls.append(images_data)
            return None, "被拦截", []

        async def no_wait(attempt):
            return None

        generator._try_generate_with_current_key = fail_try
        generator._wait_before_retry = no_wait

    async def test_rotated_retry_goes_to_relay_first(self):
        def reply(count, payload):
            if count == 1:
                return 502, {"error": "no image generated in response"}
            # 第二次收到旋转后的参考图，原样当作生成结果还回去
            return 200, {"images": [payload["images"][0]]}

        url = self.start_relay(0, {}, reply)
        generator = self.make_relay_generator(url)
        self.make_api_always_fail(generator)

        images, error, _ = await generator.generate_image(
            "改成水彩", [(make_marked_png(), "image/png")]
        )

        self.assertIsNone(error)
        self.assertEqual(len(self.received), 2)
        rotated = base64.b64decode(self.received[1][2]["images"][0]["data"])
        self.assertEqual(red_corner(rotated), "右下")
        # 原图先在 API 上试满一轮，旋转后才再交给中继
        self.assertEqual(len(self.api_calls), 3)
        # 中继画出的图同样转回原方向
        self.assertEqual(red_corner(images[0]), "左上")

    async def test_unreachable_relay_is_skipped_on_rotated_retries(self):
        generator = self.make_relay_generator("http://127.0.0.1:9")
        self.make_api_always_fail(generator)
        relay_calls = []
        original = generator._generate_via_relay

        async def counting_relay(*args):
            relay_calls.append(args)
            return await original(*args)

        generator._generate_via_relay = counting_relay

        images, error, _ = await generator.generate_image(
            "改成水彩", [(make_marked_png(), "image/png")]
        )

        self.assertIsNone(images)
        self.assertEqual(error, "被拦截")
        self.assertEqual(len(relay_calls), 1)
        self.assertEqual(len(self.api_calls), 9)


class UsageRecordingTests(unittest.IsolatedAsyncioTestCase):
    """每次中继和 API 调用都记入统计"""

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.stats = UsageStats(Path(temp_dir.name))

    def today(self) -> dict:
        days = self.stats.daily(1)["days"]
        return {
            key: value for key, value in (days[0] if days else {}).items()
            if key not in ("date", "start")
        }

    async def run_gemini(self, response=None, error=None):
        generator = make_generator("gemini-nano-banana-3")
        generator.usage_stats = self.stats

        async def fake_request(session, payload, task_id=None):
            if error:
                raise error
            return response

        generator._get_session = lambda: None
        generator._make_gemini_request = fake_request
        return await generator._generate_gemini("画猫", [], "1:1", "1K")

    async def test_gemini_tokens_come_from_usage_metadata(self):
        image = base64.b64encode(b"final").decode()
        response = {
            "candidates": [{"content": {"parts": [{"inlineData": {"data": image}}]}}],
            "usageMetadata": {
                "promptTokenCount": 1200,
                "toolUsePromptTokenCount": 30,
                "candidatesTokenCount": 1500,
                "thoughtsTokenCount": 4000,
                "candidatesTokensDetails": [
                    {"modality": "TEXT", "tokenCount": 380},
                    {"modality": "IMAGE", "tokenCount": 1120},
                ],
            },
        }

        images, error, _ = await self.run_gemini(response=response)

        self.assertEqual((images, error), ([b"final"], None))
        self.assertEqual(
            self.today(),
            {
                "api_requests": 1,
                "api_images": 1,
                "input_tokens": 1230,
                "text_tokens": 4380,
                "image_tokens": 1120,
            },
        )

    async def test_no_image_and_errors_are_counted(self):
        no_image = {
            "candidates": [{"finishReason": "IMAGE_SAFETY"}],
            "usageMetadata": {"promptTokenCount": 900, "thoughtsTokenCount": 500},
        }
        with self.assertLogs("gemini_image_test", level="WARNING"):
            await self.run_gemini(response=no_image)
        await self.run_gemini(error=ApiResponseError(500, "boom"))
        with self.assertLogs("gemini_image_test", level="ERROR"):
            await self.run_gemini(error=asyncio.TimeoutError())

        self.assertEqual(
            self.today(),
            {"api_requests": 3, "api_errors": 2, "input_tokens": 900, "text_tokens": 500},
        )

    async def test_openai_format_counts_requests_only(self):
        generator = make_generator("gemini-nano-banana-3", api_type="openai")
        generator.usage_stats = self.stats
        results = iter([([b"x"], None), (None, "被拦截")])

        async def fake_openai(*args, **kwargs):
            return next(results)

        generator._generate_openai = fake_openai
        await generator._try_generate_with_current_key("画猫", [], "1:1", "1K")
        await generator._try_generate_with_current_key("画猫", [], "1:1", "1K")

        self.assertEqual(self.today(), {"api_requests": 2, "api_images": 1})

    async def test_relay_requests_are_counted(self):
        relay = RelayTests()
        relay._cleanups = []
        self.addCleanup(relay.doCleanups)
        image = base64.b64encode(b"relay-image").decode()
        ok_url = relay.start_relay(
            200, {"images": [{"mime_type": "image/jpeg", "data": image}]}
        )
        failing_url = relay.start_relay(502, {"error": "no image generated"})

        for url in (ok_url, failing_url):
            generator = GeminiImageGenerator(
                api_keys=["key"],
                base_url="https://generativelanguage.googleapis.com",
                model="gemini-nano-banana-3",
                relay_url=url,
                relay_timeout=20,
                usage_stats=self.stats,
            )

            async def fake_try(prompt, images_data, *args):
                return [b"api-image"], None, []

            generator._try_generate_with_current_key = fake_try
            self.addAsyncCleanup(generator.close_session)
            await generator.generate_image("画只猫")

        self.assertEqual(self.today(), {"relay_requests": 2, "relay_images": 1})

    async def test_stats_write_failure_does_not_break_generation(self):
        class BrokenStats:
            def add(self, **counts):
                raise OSError("disk full")

        generator = make_generator("gemini-nano-banana-3", api_type="openai")
        generator.usage_stats = BrokenStats()

        async def fake_openai(*args, **kwargs):
            return [b"x"], None

        generator._generate_openai = fake_openai
        with self.assertLogs("gemini_image_test", level="WARNING"):
            result = await generator._try_generate_with_current_key("画猫", [], "1:1", "1K")

        self.assertEqual(result, ([b"x"], None, []))


if __name__ == "__main__":
    unittest.main()
