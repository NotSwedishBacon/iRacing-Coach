"""Track corner segment definitions, Lovely Track Data loader, and lateral-G auto-segmentation.

Corner resolution priority (`get_track_corners`):
1. **Lovely Track Data (`data/track_data/*.json`)**:
   Loads iRacing track corner maps from the `Lovely-Sim-Racing/lovely-track-data`
   submodule (symlinked at `data/track_data -> ../vendor/lovely-track-data/data/iracing`,
   licensed CC BY-NC-SA 4.0) whenever a matching JSON file contains a `"turn"` array.
   Converts `LapDistPct` `[0..1]` turn ranges/markers into meters and applies an entry
   lead margin (clamped to avoid overlapping the prior corner) to capture the full
   braking zone.
2. **Pre-mapped fallback (`PREMAPPED_TRACKS`)**:
   Covers major iRacing circuits whose Lovely JSON currently lacks turn arrays (such as
   Watkins Glen Boot & Classic Boot) or environments where the submodule is not initialized.
3. **Automatic lateral-G segmentation (`auto_segment_corners`)**:
   Detects corners where `|a_y| > 0.5 G` and locates each corner's local minimum speed
   (`v_min`) when no static map is available.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config import settings


@dataclass(frozen=True)
class CornerSegment:
    """Spatial definition of a track corner along the 1.0m distance axis."""

    corner_number: int
    name: str
    start_m: float
    end_m: float
    nominal_apex_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PREMAPPED_TRACKS: dict[str, list[CornerSegment]] = {
    "spa": [
        CornerSegment(1, "La Source", 180.0, 420.0, 295.0),
        CornerSegment(2, "Eau Rouge / Raidillon", 780.0, 1220.0, 980.0),
        CornerSegment(3, "Les Combes (Right)", 1980.0, 2170.0, 2080.0),
        CornerSegment(4, "Les Combes (Left) / Malmedy", 2170.0, 2430.0, 2290.0),
        CornerSegment(5, "Bruxelles / Rivage", 2580.0, 2920.0, 2760.0),
        CornerSegment(6, "Speaker's Corner (No Name)", 3050.0, 3290.0, 3175.0),
        CornerSegment(7, "Pouhon", 3550.0, 4020.0, 3760.0),
        CornerSegment(8, "Les Fagnes (Campus)", 4250.0, 4630.0, 4440.0),
        CornerSegment(9, "Stavelot", 4720.0, 5120.0, 4910.0),
        CornerSegment(10, "Blanchimont", 5850.0, 6220.0, 6040.0),
        CornerSegment(11, "Bus Stop Chicane", 6480.0, 6860.0, 6650.0),
    ],
    "nurburgring-gp": [
        CornerSegment(1, "Yokohama-S (T1 Hairpin)", 520.0, 820.0, 675.0),
        CornerSegment(2, "Mercedes Arena Entry", 830.0, 1080.0, 950.0),
        CornerSegment(3, "Mercedes Arena Exit (T3/T4)", 1080.0, 1380.0, 1210.0),
        CornerSegment(4, "Ford-Kurve", 1520.0, 1790.0, 1660.0),
        CornerSegment(5, "Dunlop-Kehre", 1980.0, 2320.0, 2150.0),
        CornerSegment(6, "Schumacher-S", 2560.0, 2900.0, 2730.0),
        CornerSegment(7, "RTL-Kurve / Warsteiner", 3040.0, 3360.0, 3190.0),
        CornerSegment(8, "ADVAN-Bogen", 3580.0, 3920.0, 3750.0),
        CornerSegment(9, "NGK Chicane", 4420.0, 4740.0, 4580.0),
        CornerSegment(10, "Coca-Cola Kurve (Final Turn)", 4800.0, 5080.0, 4940.0),
    ],
    "watkins-glen": [
        CornerSegment(1, "Turn 1 (The Ninety)", 520.0, 860.0, 690.0),
        CornerSegment(2, "The Esses", 1050.0, 1650.0, 1350.0),
        CornerSegment(3, "Inner Loop (Bus Stop)", 2420.0, 2760.0, 2590.0),
        CornerSegment(4, "Outer Loop (Carousel)", 2820.0, 3260.0, 3040.0),
        CornerSegment(5, "The Chute (T6)", 3450.0, 3780.0, 3610.0),
        CornerSegment(6, "The Toe of the Boot (T7)", 3920.0, 4280.0, 4100.0),
        CornerSegment(7, "The Heel of the Boot (T8)", 4420.0, 4720.0, 4570.0),
        CornerSegment(8, "Off-Camber Left (T9)", 4780.0, 5040.0, 4910.0),
        CornerSegment(9, "Turn 10", 5140.0, 5360.0, 5250.0),
        CornerSegment(10, "Turn 11 (Final Corner)", 5380.0, 5580.0, 5480.0),
    ],
    "watkins-glen-classic-boot": [
        CornerSegment(1, "Turn 1 (The Ninety)", 160.0, 520.0, 345.0),
        CornerSegment(2, "The Esses", 530.0, 1420.0, 1107.0),
        CornerSegment(3, "Turn 5 (Outer Loop / Carousel)", 2020.0, 2520.0, 2261.0),
        CornerSegment(4, "Turn 6 (The Chute)", 2560.0, 2970.0, 2760.0),
        CornerSegment(5, "Turn 7 (Toe of the Boot)", 3060.0, 3480.0, 3267.0),
        CornerSegment(6, "Turn 8 (Heel of the Boot)", 3780.0, 4120.0, 3959.0),
        CornerSegment(7, "Turn 9 (Off-Camber Left)", 4120.0, 4460.0, 4272.0),
        CornerSegment(8, "Turn 10 (Fast Left)", 4480.0, 4760.0, 4580.0),
        CornerSegment(9, "Turn 11 (Final Corner)", 4780.0, 5180.0, 4982.0),
    ],
    "road-america": [
        CornerSegment(1, "Turn 1", 780.0, 1140.0, 960.0),
        CornerSegment(2, "Turn 3", 1420.0, 1760.0, 1590.0),
        CornerSegment(3, "Turn 5 (Moraine Sweep End)", 2560.0, 2920.0, 2740.0),
        CornerSegment(4, "Turn 6 (Toyota Bridge)", 3050.0, 3320.0, 3185.0),
        CornerSegment(5, "Turn 7 (Hurry Downs)", 3360.0, 3640.0, 3500.0),
        CornerSegment(6, "Turn 8", 3860.0, 4160.0, 4010.0),
        CornerSegment(7, "Carousel (T9-T10)", 4220.0, 4760.0, 4490.0),
        CornerSegment(8, "The Kink (T11)", 4920.0, 5180.0, 5050.0),
        CornerSegment(9, "Canada Corner (T12)", 5620.0, 5960.0, 5790.0),
        CornerSegment(10, "Turn 13 (Bill Mitchell Bend)", 6020.0, 6260.0, 6140.0),
        CornerSegment(11, "Turn 14 (Final Corner)", 6320.0, 6580.0, 6450.0),
    ],
}

TRACK_SLUG_ALIASES: dict[str, str] = {
    "spa": "spa",
    "spa-francorchamps": "spa",
    "circuit-de-spa-francorchamps": "spa",
    "nurburgring": "nurburgring-gp",
    "nurburgring-gp": "nurburgring-gp",
    "nurburgring-grand-prix": "nurburgring-gp",
    "watkins-glen": "watkins-glen",
    "watkins-glen-boot": "watkins-glen",
    "watkins-glen-international": "watkins-glen",
    "watkins-glen-international-boot": "watkins-glen",
    "watkins-glen-classic-boot": "watkins-glen-classic-boot",
    "watkins-glen-international-classic-boot": "watkins-glen-classic-boot",
    "watkins-glen-classic": "watkins-glen-classic-boot",
    "road-america": "road-america",
    "roadamerica": "road-america",
}

# Direct canonical aliases to Lovely Track Data iRacing JSON file stems
LOVELY_STEM_ALIASES: dict[str, str] = {
    "spa": "spa-2024-up",
    "spa-francorchamps": "spa-2024-up",
    "circuit-de-spa-francorchamps": "spa-2024-up",
    "spa-grand-prix": "spa-2024-up",
    "nurburgring": "nurburgring-gp",
    "nurburgring-gp": "nurburgring-gp",
    "nurburgring-grand-prix": "nurburgring-gp",
    "road-america": "roadamerica-2026-full",
    "roadamerica": "roadamerica-2026-full",
    "watkins-glen": "watkinsglen-2021-fullcourse",
    "watkins-glen-boot": "watkinsglen-2021-fullcourse",
    "watkins-glen-classic-boot": "watkinsglen-2021-fullnoloop",
    "watkins-glen-classic": "watkinsglen-2021-classic",
    "watkins-glen-cup": "watkinsglen-2021-cupcircuit",
    "imola": "imola-gp",
    "monza": "monza-full",
    "silverstone": "silverstone-2019-gp",
    "suzuka": "suzuka-grandprix",
    "sebring": "sebring-international",
    "laguna-seca": "lagunaseca",
    "interlagos": "interlagos-gp",
    "barcelona": "barcelona-gp",
    "bathurst": "bathurst",
    "mount-panorama": "bathurst",
    "brands-hatch": "brandshatch-grandprix",
    "donington": "donington-gp",
    "hockenheim": "hockenheim-gp",
    "le-mans": "lemans-full",
    "lemans": "lemans-full",
    "mugello": "mugello-gp",
    "zandvoort": "zandvoort-2023-gp",
    "daytona": "daytona-2011-road",
    "cota": "cota-gp",
    "vir": "virginia-2022-full",
    "virginia": "virginia-2022-full",
}

_GENERIC_TRACK_WORDS = frozenset(
    {
        "circuit",
        "de",
        "del",
        "di",
        "international",
        "raceway",
        "racing",
        "course",
        "autodromo",
        "nazionale",
        "park",
        "motorsport",
        "speedway",
        "the",
        "of",
        "and",
        "circuit-de",
    }
)

_LOVELY_INDEX_CACHE: dict[Path, list[dict[str, Any]]] = {}


def _normalize_slug_tokens(text: str) -> list[str]:
    cleaned = (
        text.lower()
        .replace("ü", "u")
        .replace("ö", "o")
        .replace("ä", "a")
        .replace("é", "e")
        .replace("á", "a")
    )
    return [tok for tok in re.split(r"[^a-z0-9]+", cleaned) if tok]


def _get_lovely_index(track_data_dir: Path | None = None) -> list[dict[str, Any]]:
    """Build and cache an index of iRacing JSON files in `data/track_data/`."""
    base_dir = Path(track_data_dir).resolve() if track_data_dir is not None else settings.track_data_path
    if base_dir in _LOVELY_INDEX_CACHE:
        return _LOVELY_INDEX_CACHE[base_dir]

    entries: list[dict[str, Any]] = []
    if base_dir.is_dir():
        for json_file in sorted(base_dir.glob("*.json")):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
            except Exception:
                continue

            stem = json_file.stem.lower()
            name = str(data.get("name") or "")
            track_id = str(data.get("trackId") or "")
            turns = data.get("turn") if isinstance(data.get("turn"), list) else []
            year_matches = re.findall(r"(20\d{2})", f"{stem} {track_id}")
            year = max((int(y) for y in year_matches), default=0)

            entries.append(
                {
                    "path": json_file,
                    "stem": stem,
                    "track_id_slug": "-".join(_normalize_slug_tokens(track_id)),
                    "tokens": set(_normalize_slug_tokens(f"{stem} {track_id} {name}")),
                    "has_turns": len(turns) > 0,
                    "year": year,
                    "data": data,
                }
            )

    _LOVELY_INDEX_CACHE[base_dir] = entries
    return entries


def load_lovely_track_data(
    track_slug: str | None,
    track_data_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Resolve and load a matching Lovely Track Data JSON payload from `data/track_data/`."""
    if not track_slug:
        return None
    entries = _get_lovely_index(track_data_dir=track_data_dir)
    if not entries:
        return None

    normalized = "-".join(_normalize_slug_tokens(track_slug))
    if not normalized:
        return None

    # 1. Exact stem / trackId / alias match
    target_stem = LOVELY_STEM_ALIASES.get(normalized, normalized)
    for entry in entries:
        if entry["stem"] == target_stem or entry["track_id_slug"] == target_stem:
            return entry["data"]
        if entry["stem"] == normalized or entry["track_id_slug"] == normalized:
            return entry["data"]

    # 2. Token-based fuzzy match against stem + trackId + name
    q_tokens = _normalize_slug_tokens(track_slug)
    core_tokens = [t for t in q_tokens if t not in _GENERIC_TRACK_WORDS] or q_tokens
    if not core_tokens:
        return None

    best_score = -1.0
    best_data: dict[str, Any] | None = None
    for entry in entries:
        e_tokens = entry["tokens"]
        e_joined = "".join(sorted(e_tokens))
        core_hits = sum(1 for t in core_tokens if t in e_tokens or any(t in et for et in e_tokens))
        if core_hits == 0:
            continue
        # Require at least the primary track identifier token (or >=50% of core tokens) to match
        if core_hits < max(1, (len(core_tokens) + 1) // 2):
            continue
        all_hits = sum(1 for t in q_tokens if t in e_tokens or any(t in et for et in e_tokens))
        # Prefer exact stem containment, non-empty turns, and newer scans
        stem_compact = entry["stem"].replace("-", "")
        q_compact = "".join(core_tokens)
        compact_bonus = 6.0 if (q_compact in stem_compact or stem_compact in q_compact) else 0.0
        turn_bonus = 5.0 if entry["has_turns"] else 0.0
        year_bonus = (entry["year"] - 2000) * 0.05 if entry["year"] >= 2000 else 0.0
        score = core_hits * 10.0 + all_hits * 2.0 + compact_bonus + turn_bonus + year_bonus
        if score > best_score and e_joined:
            best_score = score
            best_data = entry["data"]

    return best_data


def get_lovely_track_length_m(
    track_slug: str | None,
    track_data_dir: Path | None = None,
) -> float | None:
    """Return official track length in meters from Lovely Track Data if available."""
    data = load_lovely_track_data(track_slug, track_data_dir=track_data_dir)
    if not data:
        return None
    length = data.get("length")
    try:
        val = float(length)
        return val if val > 100.0 else None
    except (TypeError, ValueError):
        return None


def get_lovely_track_corners(
    track_slug: str | None,
    track_length_m: float | None = None,
    entry_lead_m: float = 80.0,
    track_data_dir: Path | None = None,
) -> list[CornerSegment]:
    """Build `CornerSegment` list from Lovely Track Data `turn` entries (`LapDistPct` -> meters).

    Applies `entry_lead_m` ahead of each turn's `start` marker (clamped so it never overlaps
    the previous corner's `end_m`) so the braking zone onset and initial brake hit are
    captured inside the corner segment.
    """
    data = load_lovely_track_data(track_slug, track_data_dir=track_data_dir)
    if not data:
        return []
    turns = data.get("turn")
    if not isinstance(turns, list) or not turns:
        return []

    raw_length = data.get("length")
    if track_length_m is not None and track_length_m > 100.0:
        length_m = float(track_length_m)
    elif raw_length is not None:
        try:
            length_m = float(raw_length)
        except (TypeError, ValueError):
            return []
    else:
        return []

    if length_m <= 100.0:
        return []

    # First pass: extract raw meter spans for all valid turns
    parsed_turns: list[tuple[str, float, float, float]] = []
    for idx, turn in enumerate(turns, start=1):
        if not isinstance(turn, dict):
            continue
        name = str(turn.get("name") or turn.get("naem") or f"Turn {idx}").strip()
        start_pct = turn.get("start")
        end_pct = turn.get("end")
        marker_pct = turn.get("marker")

        if start_pct is not None and end_pct is not None:
            st_p = max(0.0, min(1.0, float(start_pct)))
            en_p = max(0.0, min(1.0, float(end_pct)))
            if en_p < st_p:
                en_p = 1.0
            raw_start = st_p * length_m
            raw_end = en_p * length_m
            if marker_pct is not None:
                apex_m = max(raw_start, min(raw_end, float(marker_pct) * length_m))
            else:
                apex_m = 0.5 * (raw_start + raw_end)
        elif marker_pct is not None:
            apex_m = max(0.0, min(1.0, float(marker_pct))) * length_m
            raw_start = max(0.0, apex_m - 60.0)
            raw_end = min(length_m, apex_m + 60.0)
        else:
            continue

        if raw_end <= raw_start:
            continue
        parsed_turns.append((name, raw_start, raw_end, apex_m))

    if not parsed_turns:
        return []

    parsed_turns.sort(key=lambda item: item[1])

    # Clamp overlapping raw spans (e.g. tight marker-only chicanes like Daytona Bus Stop)
    clamped_turns: list[tuple[str, float, float, float]] = []
    for idx, (name, raw_start, raw_end, apex_m) in enumerate(parsed_turns):
        if idx + 1 < len(parsed_turns):
            next_start = parsed_turns[idx + 1][1]
            next_apex = parsed_turns[idx + 1][3]
            if raw_end > next_start:
                midpoint = 0.5 * (apex_m + next_apex)
                raw_end = max(apex_m + 5.0, min(raw_end, midpoint))
        clamped_turns.append((name, raw_start, raw_end, apex_m))

    segments: list[CornerSegment] = []
    prev_end_m = 0.0
    for idx, (name, raw_start, raw_end, apex_m) in enumerate(clamped_turns, start=1):
        # Expand backward by `entry_lead_m` to include braking zone, clamped at prev corner's end
        start_m = max(prev_end_m, raw_start - entry_lead_m)
        end_m = min(length_m, raw_end)
        if end_m <= start_m:
            start_m = max(prev_end_m, raw_start)
            end_m = min(length_m, max(end_m, start_m + 5.0))
        segments.append(
            CornerSegment(
                corner_number=idx,
                name=name,
                start_m=round(start_m, 1),
                end_m=round(end_m, 1),
                nominal_apex_m=round(apex_m, 1),
            )
        )
        prev_end_m = end_m

    return segments


def auto_segment_corners(
    distance_m: np.ndarray,
    lat_accel_g: np.ndarray,
    speed: np.ndarray,
    lat_g_threshold: float = 0.5,
    min_corner_length_m: float = 25.0,
    entry_margin_m: float = 60.0,
    exit_margin_m: float = 40.0,
) -> list[CornerSegment]:
    """Automatically segment corners where |a_y| > 0.5G and locate local minimum speed v_min.

    Expands each detected corner window backward by `entry_margin_m` (to capture the
    braking hit and initial turn-in) and forward by `exit_margin_m` (to capture exit
    throttle application).
    """
    s = np.asarray(distance_m, dtype=float)
    ay = np.abs(np.asarray(lat_accel_g, dtype=float))
    v = np.asarray(speed, dtype=float)

    if s.size == 0:
        return []

    in_corner = ay > lat_g_threshold
    # Bridge brief 1-5m dips in |a_y| inside the same corner
    padded = np.concatenate(([False], in_corner, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0] - 1

    if len(starts) == 0:
        # Fallback single segment covering the entire lap/sector if no >0.5G region
        apex_idx = int(np.argmin(v))
        return [
            CornerSegment(
                corner_number=1,
                name="Corner 1",
                start_m=float(s[0]),
                end_m=float(s[-1]),
                nominal_apex_m=float(s[apex_idx]),
            )
        ]

    # Merge adjacent lateral-G islands separated by less than 15m
    merged_bounds: list[tuple[int, int]] = []
    for st, en in zip(starts, ends):
        if merged_bounds and (s[st] - s[merged_bounds[-1][1]]) < 15.0:
            merged_bounds[-1] = (merged_bounds[-1][0], int(en))
        else:
            merged_bounds.append((int(st), int(en)))

    segments: list[CornerSegment] = []
    track_min_s = float(s[0])
    track_max_s = float(s[-1])

    corner_idx = 1
    for st, en in merged_bounds:
        span_m = float(s[en] - s[st])
        if span_m < min_corner_length_m:
            continue
        local_slice = slice(st, en + 1)
        local_min_offset = int(np.argmin(v[local_slice]))
        apex_idx = st + local_min_offset
        apex_s = float(s[apex_idx])

        start_s = max(track_min_s, float(s[st]) - entry_margin_m)
        end_s = min(track_max_s, float(s[en]) + exit_margin_m)

        segments.append(
            CornerSegment(
                corner_number=corner_idx,
                name=f"Turn {corner_idx}",
                start_m=round(start_s, 1),
                end_m=round(end_s, 1),
                nominal_apex_m=round(apex_s, 1),
            )
        )
        corner_idx += 1

    if not segments:
        apex_idx = int(np.argmin(v))
        segments.append(
            CornerSegment(
                corner_number=1,
                name="Turn 1",
                start_m=track_min_s,
                end_m=track_max_s,
                nominal_apex_m=float(s[apex_idx]),
            )
        )

    return segments


def get_track_corners(
    track_slug: str | None,
    distance_m: np.ndarray | None = None,
    lat_accel_g: np.ndarray | None = None,
    speed: np.ndarray | None = None,
    track_data_dir: Path | None = None,
) -> list[CornerSegment]:
    """Return corner segments for a track using Lovely Track Data -> premapped -> auto-segmentation."""
    max_s = float(np.max(distance_m)) if (distance_m is not None and len(distance_m) > 0) else None

    if track_slug:
        # 1. Lovely Track Data (`data/track_data/*.json`, 82+ iRacing circuits with turn definitions)
        lovely_corners = get_lovely_track_corners(
            track_slug=track_slug,
            track_length_m=max_s,
            track_data_dir=track_data_dir,
        )
        if lovely_corners:
            if max_s is not None:
                in_range = [c for c in lovely_corners if c.start_m < max_s]
                if in_range:
                    return in_range
            else:
                return lovely_corners

        # 2. Pre-mapped curated fallback (e.g., Watkins Glen Boot & Classic Boot)
        normalized = track_slug.strip().lower().replace("_", "-").replace(" ", "-")
        canonical = TRACK_SLUG_ALIASES.get(normalized, normalized)
        if canonical in PREMAPPED_TRACKS:
            corners = PREMAPPED_TRACKS[canonical]
            if max_s is not None:
                in_range = [c for c in corners if c.start_m < max_s]
                if in_range:
                    return in_range
            else:
                return corners

    # 3. Automatic lateral-G (>0.5G) segmentation fallback
    if distance_m is not None and lat_accel_g is not None and speed is not None:
        return auto_segment_corners(distance_m, lat_accel_g, speed)

    return []
