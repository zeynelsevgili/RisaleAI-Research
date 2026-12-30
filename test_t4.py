import unittest
from unittest.mock import Mock

from pilot.runtime import Runtime
from pilot.t4 import over_limit, validate


class TestT4(unittest.TestCase):
    def test_only_t4(self):
        rt = Runtime({})
        rt.api = Mock(
            return_value={
                "runtimeSpecs": [
                    {
                        "eligible": True,
                        "key": {
                            "variant": "VARIANT_GPU",
                            "shape": "SHAPE_STANDARD",
                            "accelerator": "L4",
                        },
                    }
                ]
            }
        )
        with self.assertRaises(RuntimeError), rt.t4():
            self.fail()
        self.assertFalse(any("POST" in c.args for c in rt.api.call_args_list))

    def test_budget(self):
        self.assertTrue(over_limit(0.8, 1, 10))
        self.assertTrue(over_limit(0, 40, 90))
        self.assertFalse(over_limit(0, 2, 12))

    def test_no_fake_gpu(self):
        with self.assertRaises(ValueError):
            validate({"hardware": {"cuda_available": False}})
