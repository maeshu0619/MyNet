from unittest import TestCase

from .summarize import breakdown, inverted_knots, oracle_candidate


def point(q, bits, d1, d2):
    return dict(voxel_size=q, bits=bits, d1_psnr=d1, d2_psnr=d2)


class DatasetAuditTest(TestCase):
    def test_equal_rate_oracle_does_not_mix_single_axis_with_joint_gain(self):
        start = point(3, 100, 30, 31)
        d1_only = point(3, 100, 35, 30)
        other_bits = point(3, 80, 32, 32)
        both = point(3, 100, 30.2, 31.3)
        picked, n = oracle_candidate(start, [d1_only, other_bits, both])
        self.assertEqual((picked, n), (both, 1))

    def test_rate_inversion_uses_quality_order_and_preserves_q(self):
        rows = [point(1, 100, 33, 32), point(2, 140, 31, 30), point(3, 70, 27, 25)]
        self.assertEqual(
            inverted_knots(rows, "d1"),
            [
                dict(
                    q_low=2,
                    q_high=1,
                    low_psnr=31,
                    high_psnr=33,
                    low_bits=140,
                    high_bits=100,
                )
            ],
        )

    def test_raw_diagnostic_is_never_formal_dataset_average(self):
        def frame(value, raw):
            tag = dict(status="ok", bd_rate_percent=value)
            if raw:
                tag["strict_status"] = "invalid"
            formal = {m: {i: tag for i in ("akima", "pchip")} for m in ("d1", "d2")}
            return dict(
                dataset="MVUB",
                series=str(value),
                methods={"route9": {"formal": formal}},
            )

        result = next(
            x
            for x in breakdown([frame(-4.0, False), frame(-8.0, True)])
            if x["series"] == "ALL"
            and x["metric"] == "d1"
            and x["interpolation"] == "akima"
        )
        self.assertIsNone(result["official_pct"])
        self.assertEqual(result["strict_valid"], 1)
        self.assertEqual(result["raw_all_frames_diagnostic_pct"], -6.0)
