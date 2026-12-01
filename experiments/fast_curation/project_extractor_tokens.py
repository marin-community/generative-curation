# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project GC-LLM (lpv11) and Resiliparse corpus sizes from the measured GC-Cascade dedup curve.

The GC-Cascade pipeline (fastpipe v2/v2.1 fused) was fuzzy-deduplicated under the c075 rule at
every scale from the 10,364-WARC DCLM pool up to the full 8,582,115-WARC Atlantic-CC pool, so its
post-dedup size is measured, not projected. lpv11 and Resiliparse were only deduplicated on the
10,364-WARC pool. This script transfers the cascade's measured growth from 10k WARCs to the
target pool onto each extractor's 10k anchor:

    extractor(target) = extractor(10k) * cascade(target) / cascade(10k)

The transfer assumes dedup survival is a property of the WARC pool rather than the extractor,
which the small-scale measurements support: at 3,000 WARCs lpv11 and Resiliparse both keep
88.4% of characters under c075, and at 10k lpv11 (84.8%) and the cascade (82.6% on the same raw
base) are within 2 percentage points. The main unquantified risk is that the 10k anchors are
DCLM-era crawls while Atlantic-CC spans every CC-MAIN crawl plus CC-NEWS, so the per-WARC yield
ratio between extractors could drift with crawl year.

Growth is computed on both characters (the unit dedup operates on) and the cascade's own llama3
token counts; the two differ by ~2% because the cascade's chars/token drifted from 4.16 at 10k to
4.24 at 8.58M. Both are printed so the gap is visible. Targets other than the measured pool sizes
are reached along the cascade curve by power-law interpolation between the neighbouring measured
points (extrapolation past 8.58M uses the last local exponent).

    uv run python -m experiments.fast_curation.project_extractor_tokens
    uv run python -m experiments.fast_curation.project_extractor_tokens --target 8000000 --target 2000987
"""

import argparse
import dataclasses
import itertools
import math
import sys

# Measured cascade c075 points: (warcs, kept chars). Sources:
#   10,364:  gs://marin-us-east5/documents/baseline_lpv11_fastpipe_v2_deduped/10364warcs/stats_c075/survival.json
#            (chars 489.3B, c075 char survival 88.0% after exact dedup)
#   154,117 / 500,000: gs://marin-us-east1/documents/baseline_lpv11_fastpipe_v2_1_fused_deduped/
#            {154117,500000}warcs/stats_c075/survival.json (archived under _metadata_archive/)
#   2,000,987: .../2000987warcs/stats/rdedup_stats.json
#   8,582,115: gs://marin-us-central2/documents/baseline_lpv11_fastpipe_v2_1_fused_deduped/
#            8582115warcs/stats/ (rdedup, sealed 2026-10-18)
CASCADE_KEPT_CHARS: dict[int, float] = {
    10_364: 489.3e9 * 0.880,
    154_117: 5_219.06e9 - 1_135.4e9,
    500_000: 14_541.96e9 - 4_314.6e9,
    2_000_987: 27.33e12,
    8_582_115: 72_712_186_187_505,
}
# Cascade llama3 token counts from actually tokenizing the deduped corpora (own tokenizer runs,
# not chars / 4.302): the 10k v2 corpus and the full 8.58M corpus
# (gs://marin-us-central2/tokenized/lpv11_fastpipe_v2_1_fused_c075_8582115warcs, 2026-10-19).
CASCADE_TOKENS: dict[int, float] = {
    10_364: 103.5e9,
    8_582_115: 17_152_574_682_528,
}
ANCHOR_WARCS = 10_364
MEASURED_WARCS = 8_582_115

# lpv11 10k under c075: old-rule 111.3B tokens x 1.149 c075 correction, markdown at 3.76 chars/token
# (re-apply on gs://marin-us-central1/documents/baseline_llm_extraction/.../10364warcs, 2026-09-24).
LPV11_ANCHOR_TOKENS = 128e9
LPV11_CHARS_PER_TOKEN = 3.76
# Resiliparse keeps 2.49x lpv11's characters at both 300 and 3,000 random WARCs of the same pool
# (gs://marin-us-central2/documents/baseline_resiliparse_10k_deduped/{300,3000}warcs_random/
# survival_c075/survival.json) at ~3.1 chars/token (340B old-rule tokens / ~1,067B chars).
RESILIPARSE_CHARS_OVER_LPV11 = 2.49
RESILIPARSE_CHARS_PER_TOKEN = 3.1


@dataclasses.dataclass(frozen=True)
class ExtractorAnchor:
    """An extractor's c075-deduplicated size on the 10,364-WARC anchor pool."""

    name: str
    chars: float
    chars_per_token: float

    @property
    def tokens(self) -> float:
        return self.chars / self.chars_per_token


def extractor_anchors() -> list[ExtractorAnchor]:
    lpv11_chars = LPV11_ANCHOR_TOKENS * LPV11_CHARS_PER_TOKEN
    return [
        ExtractorAnchor("GC-LLM (lpv11)", lpv11_chars, LPV11_CHARS_PER_TOKEN),
        ExtractorAnchor("Resiliparse", lpv11_chars * RESILIPARSE_CHARS_OVER_LPV11, RESILIPARSE_CHARS_PER_TOKEN),
    ]


def local_exponents(curve: dict[int, float]) -> list[tuple[int, int, float]]:
    """Power-law exponent between each pair of neighbouring measured points."""
    warcs = sorted(curve)
    return [(a, b, math.log(curve[b] / curve[a]) / math.log(b / a)) for a, b in itertools.pairwise(warcs)]


def interpolate_curve(curve: dict[int, float], target: int) -> float:
    """Value of a measured curve at ``target`` WARCs, power-law interpolated between neighbours.

    Beyond the last measured point the last local exponent is extrapolated; below the first point
    the first local exponent is used.
    """
    if target in curve:
        return curve[target]
    warcs = sorted(curve)
    if target < warcs[0]:
        raise ValueError(f"target {target} is below the smallest measured pool {warcs[0]}")
    segments = local_exponents(curve)
    for low, high, exponent in segments:
        if low <= target <= high:
            return curve[low] * (target / low) ** exponent
    low, _, exponent = segments[-1]
    return curve[low] * (target / low) ** exponent


def cascade_growth(target: int) -> tuple[float, float]:
    """Cascade size at ``target`` relative to the 10k anchor, by chars and by own-tokenized tokens."""
    by_chars = interpolate_curve(CASCADE_KEPT_CHARS, target) / CASCADE_KEPT_CHARS[ANCHOR_WARCS]
    # Chars/token drifts only slowly with scale, so carry the measured token ratio along the
    # char curve's shape.
    token_drift = (CASCADE_TOKENS[MEASURED_WARCS] / CASCADE_TOKENS[ANCHOR_WARCS]) / (
        CASCADE_KEPT_CHARS[MEASURED_WARCS] / CASCADE_KEPT_CHARS[ANCHOR_WARCS]
    )
    by_tokens = by_chars * token_drift ** (math.log(target / ANCHOR_WARCS) / math.log(MEASURED_WARCS / ANCHOR_WARCS))
    return by_chars, by_tokens


def _t(tokens: float) -> str:
    return f"{tokens / 1e12:6.2f}T"


def report(targets: list[int]) -> str:
    lines = ["GC-Cascade c075 curve (measured kept chars -> local exponent to the next point):"]
    for low, high, exponent in local_exponents(CASCADE_KEPT_CHARS):
        lines.append(f"  {low:>9,} -> {high:>9,}  {exponent:.3f}")
    lines.append("")
    lines.append(f"Anchors on the {ANCHOR_WARCS:,}-WARC pool (c075):")
    cascade_chars = CASCADE_KEPT_CHARS[ANCHOR_WARCS]
    cascade_tokens = CASCADE_TOKENS[ANCHOR_WARCS]
    lines.append(f"  {'GC-Cascade':16} {cascade_chars / 1e9:7.0f}B chars  {cascade_tokens / 1e9:6.1f}B tokens")
    for anchor in extractor_anchors():
        lines.append(f"  {anchor.name:16} {anchor.chars / 1e9:7.0f}B chars  {anchor.tokens / 1e9:6.1f}B tokens")
    for target in targets:
        by_chars, by_tokens = cascade_growth(target)
        lines.append("")
        measured = " (measured)" if target in CASCADE_KEPT_CHARS else " (interpolated on the cascade curve)"
        lines.append(
            f"Target {target:,} WARCs{measured}: cascade growth x{by_chars:.1f} by chars, x{by_tokens:.1f} by tokens"
        )
        cascade_tokens = CASCADE_TOKENS[ANCHOR_WARCS] * by_tokens
        lines.append(f"  {'GC-Cascade':16} {_t(cascade_tokens)} tokens")
        for anchor in extractor_anchors():
            by_tokens_estimate = _t(anchor.tokens * by_tokens)
            by_chars_estimate = _t(anchor.chars * by_chars / anchor.chars_per_token)
            lines.append(f"  {anchor.name:16} {by_tokens_estimate} tokens (by-chars {by_chars_estimate})")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--target",
        type=int,
        action="append",
        help="WARC pool size to project to (repeatable); default: the measured 8,582,115 pool and 8,000,000",
    )
    args = parser.parse_args()
    print(report(args.target or [MEASURED_WARCS, 8_000_000]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
