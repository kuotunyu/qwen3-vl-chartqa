import unittest

from scripts.verify_claims import Failures, check_workload_images, load_json


class WorkloadImages(unittest.TestCase):
    def test_saved_and_damaged_workloads(self):
        for mode in (
            "original",
            "absent",
            "invalid",
            "warm_collision",
            "cross_level",
            "short",
            "source_swap",
            "duplicate_level",
            "missing_source",
        ):
            with self.subTest(mode=mode):
                data = load_json("assets/bench/workload_manifest.json")
                levels = data["levels"]
                row = levels[0]["samples"][0]
                if mode == "absent":
                    del row["image_sha256"]
                elif mode == "invalid":
                    row["warm_decoded_pixel_sha256"] = "x" * 64
                elif mode == "warm_collision":
                    row["warm_image_sha256"] = row["image_sha256"]
                elif mode == "cross_level":
                    levels[1]["samples"][0]["decoded_pixel_sha256"] = row[
                        "decoded_pixel_sha256"
                    ]
                elif mode == "short":
                    levels[-1]["samples"].pop()
                elif mode == "source_swap":
                    row["query_sha256"] = "f" * 64
                elif mode == "duplicate_level":
                    levels[1]["concurrency"] = levels[0]["concurrency"]
                elif mode == "missing_source":
                    del row["base_image_sha256"]
                failures = Failures(False)
                check_workload_images(failures, data)
                self.assertEqual(bool(failures.items), mode != "original")
