"""Exercise the CLI without installing the GPU demo dependencies."""

import sys
import unittest
from unittest.mock import Mock, patch

from demo import app_local as app


class LocalDemoTests(unittest.TestCase):
    def setUp(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.get_device_properties.return_value.total_memory = 24 * 1024**3
        torch.cuda.get_device_capability.return_value = (8, 0)
        transformers = Mock()
        self.base = (
            transformers.Qwen3VLForConditionalGeneration.from_pretrained.return_value
        )
        self.processor = transformers.AutoProcessor.from_pretrained.return_value
        self.peft = Mock()
        self.modules = {"torch": torch, "transformers": transformers, "peft": self.peft}
        self.enterContext(patch.dict(sys.modules, self.modules))
        self.enterContext(
            patch.object(sys, "argv", ["app_local.py", "--mode", "lora_4bit"])
        )
        self.enterContext(patch.object(app, "resolve_user", return_value="example"))
        self.enterContext(patch.object(app, "vram_report"))
        self.answer = self.enterContext(patch.object(app, "build_answer_fn"))
        self.ui = self.enterContext(patch.object(app, "build_ui"))

    def test_adapter_failure_stops_before_launch(self):
        self.peft.PeftModel.from_pretrained.side_effect = OSError("private details")
        with self.assertRaisesRegex(SystemExit, "LoRA") as error:
            app.main()
        self.assertNotIn("private details", str(error.exception))
        self.answer.assert_not_called()
        self.ui.assert_not_called()
        self.base.eval.assert_not_called()

    def test_missing_peft_stops_before_launch(self):
        with (
            patch.dict(sys.modules, {"peft": None}),
            self.assertRaisesRegex(SystemExit, "LoRA"),
        ):
            app.main()
        self.ui.assert_not_called()

    def test_success_uses_adapted_model(self):
        app.main()
        load = self.peft.PeftModel.from_pretrained
        load.assert_called_once_with(self.base, "example/qwen3vl-8b-chartqa-lora")
        load.return_value.eval.assert_called_once_with()
        self.answer.assert_called_once_with(load.return_value, self.processor)
        self.ui.assert_called_once_with(self.answer.return_value, "lora_4bit")
        self.ui.return_value.launch.assert_called_once_with(
            server_port=7860, show_error=True, run_history=False
        )
