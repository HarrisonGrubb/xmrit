"""Campaign -> location mapping.

First pass: derive a provisional location key from the campaign name (VEG naming convention).
Designed to be replaced by a governed mapping table with the columns below; when that table exists
the app uses it and ignores the name parser.

Expected mapping table (one row per campaign and location it serves):
    CAMPAIGN_ID       TEXT      Google Ads campaign id (matches CAMPAIGN_ID__GOOGLE_ADS)
    LOCATION_ID       TEXT      your location key
    LOCATION_NAME     TEXT      display name
    ALLOCATION_WEIGHT FLOAT     share of the campaign's volume attributed to this location (1.0 = all;
                                a campaign shared by two hospitals would carry two rows of 0.5)
    EFFECTIVE_FROM    DATE      optional; NULL = always
    EFFECTIVE_TO      DATE      optional; NULL = open
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

_PROGRAM_TOKENS = {"VEG", "NBS", "PM", "PYT", "YT"}
_TIER_RE = re.compile(r"^(Tier\d+|20\d\d|YEAR)$", re.IGNORECASE)
_VARIANT_TOKENS = {
    "alpha", "beta", "beta-broad", "beta-exact", "brand", "exact/phrase", "symptomssurgery",
    "vrc", "vvc", "vcs", "nonskippable", "reach", "denovo", "old", "new", "combined", "shared",
    "newlaunch", "expansion", "rebrand", "template",
}
_PROGRAM_LABEL = {"NBS": "Search (non-brand)", "PM": "Performance Max", "PYT": "YouTube (new launch)",
                  "YT": "YouTube (brand)", "OTHER": "Other"}


@dataclass
class ParsedCampaign:
    program: str            # NBS | PM | PYT | YT | OTHER
    location_key: str       # normalised key, lower-case, e.g. "chandleraz"; "" when not location-bound
    location_name: str      # display spelling, e.g. "ChandlerAZ"
    variant: str            # Alpha | Beta-Broad | ... | ""
    shared: bool            # campaign serves more than one location ("A/B")
    is_new_launch: bool     # name carries a New / NewLaunch / DeNovo token


def parse_campaign_name(name: str) -> ParsedCampaign:
    """Heuristic parser for names like ``VEG_NBS_Tier2_ChandlerAZ_Beta-Broad``.

    Rules: drop the program tokens, the tier/year token and any variant tokens; whatever remains
    (joined with ``_``) is the location. A ``/`` in the location means a shared campaign.
    """
    raw = (name or "").strip()
    tokens = [t.strip() for t in raw.split("_") if t.strip()]
    if not tokens or tokens[0].upper() != "VEG":
        return ParsedCampaign("OTHER", "", "", "", False, False)
    program = tokens[1].upper() if len(tokens) > 1 and tokens[1].upper() in _PROGRAM_TOKENS else "NBS"
    if program == "VEG":
        program = "NBS"
    rest = [t for t in tokens[1:] if t.upper() not in _PROGRAM_TOKENS]
    rest = [t for t in rest if not _TIER_RE.match(t)]
    is_new = any(t.lower() in {"new", "newlaunch", "denovo"} for t in rest)
    variant_parts = [t for t in rest if t.lower() in _VARIANT_TOKENS]
    loc_parts = [t for t in rest if t.lower() not in _VARIANT_TOKENS]
    variant_values = {"alpha", "beta-broad", "beta-exact", "beta", "brand", "exact/phrase", "vrc", "vvc", "vcs"}
    # the LAST variant-valued token wins: "VEG_YT_Brand_Expansion_DallasTX_VRC" is a VRC campaign, not "Brand"
    variant = next((t for t in reversed(variant_parts) if t.lower() in variant_values), "")
    location_name = "_".join(loc_parts)
    shared = "/" in location_name
    if shared:
        # "WashingtonDC_Georgetown/HStreet" -> sides share the prefix before the last "_": WashingtonDC_Georgetown, WashingtonDC_HStreet
        left, right = location_name.split("/", 1)
        if "_" in left and "_" not in right:
            prefix = left.rsplit("_", 1)[0]
            location_name = f"{left}/{prefix}_{right}"
    key = re.sub(r"[^a-z0-9/]", "", location_name.lower())
    if "template" in raw.lower():
        key, location_name = "", ""
    return ParsedCampaign(program, key, location_name, variant, shared, is_new)


def derive_location_map(campaigns: pd.DataFrame) -> pd.DataFrame:
    """Build a provisional mapping table from campaign names.

    campaigns: DataFrame with columns campaign_id, campaign_name.
    Returns columns: campaign_id, location_id, location_name, allocation_weight, program, variant,
    shared, is_new_launch, map_source. Shared campaigns ("A/B") get one row per side at 0.5 weight,
    which is a placeholder until the real table says otherwise.
    """
    rows: List[dict] = []
    display: Dict[str, str] = {}
    for cid, cname in campaigns[["campaign_id", "campaign_name"]].drop_duplicates("campaign_id").itertuples(index=False):
        p = parse_campaign_name(cname)
        if not p.location_key:
            rows.append(dict(campaign_id=cid, location_id="(unmapped)", location_name="(unmapped)", allocation_weight=1.0,
                             program=p.program, variant=p.variant, shared=False, is_new_launch=p.is_new_launch))
            continue
        sides = p.location_key.split("/") if p.shared else [p.location_key]
        names = p.location_name.split("/") if p.shared else [p.location_name]
        w = 1.0 / len(sides)
        for side, nm in zip(sides, names):
            display.setdefault(side, nm)
            rows.append(dict(campaign_id=cid, location_id=side, location_name=display[side], allocation_weight=w,
                             program=p.program, variant=p.variant, shared=p.shared, is_new_launch=p.is_new_launch))
    out = pd.DataFrame(rows)
    out["map_source"] = "derived from campaign name"
    return out


def program_label(code: str) -> str:
    return _PROGRAM_LABEL.get(code, code)
