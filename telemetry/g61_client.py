"""Garage61 REST API v1 telemetry client.

Base URL: `https://garage61.net/api/v1`

Provides authenticated OpenAPI v1 endpoints plus high-level coaching helpers:
- `get_my_latest_stint(car_slug: str = None, track_slug: str = None) -> dict`
- `get_my_latest_lap(car_slug: str = None, track_slug: str = None) -> dict`
- `get_fastest_comparison_lap(car_slug: str, track_slug: str, team_id: str = None) -> dict`
- `download_lap_csv(lap_id: str, track_length_m: float = None) -> pd.DataFrame`

Live API v1 behaviors handled automatically:
- `/events` requires the user's `slug` from `/me` (not `user=me`).
- `/laps` accepts `drivers=me` (not user slug), requires integer `cars` and `tracks` IDs,
  uses `group=none` for full lap lists, and returns `canViewTelemetry` per lap without
  requiring `seeTelemetry=true` (which returns HTTP 403 on Free accounts).
- Automatic retry/backoff on HTTP 429 rate-limit responses.
- Optional local gitignored cache under `.cache/g61/` for catalog metadata and lap CSVs.
- Automatic `LapDistPct` -> `distance_m` conversion (with S/F wraparound trimming) and
  boolean `ABSActive` -> float normalization.
"""

from __future__ import annotations

import io
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from config import settings

logger = logging.getLogger(__name__)


class Garage61Error(RuntimeError):
    """Raised when a Garage61 API request fails or returns no matching laps."""


def _tokenize(text: str) -> list[str]:
    """Split a car/track query or name into lowercase alphanumeric tokens."""
    cleaned = text.lower().replace("á", "a").replace("ü", "u").replace("ö", "o").replace("é", "e")
    return [tok for tok in re.split(r"[^a-z0-9]+", cleaned) if tok]


def resolve_track_slug(track: dict[str, Any] | str | None) -> str:
    """Resolve a Garage 61 track object or string into a variant-aware canonical slug."""
    if track is None:
        return "spa"
    if isinstance(track, str):
        raw = track.strip()
        return raw if raw else "spa"

    name = str(track.get("name") or track.get("slug") or "").strip()
    variant = str(track.get("variant") or "").strip()
    combined = f"{name} {variant}".strip().lower()

    if "watkins" in combined:
        if "classic" in combined and "boot" in combined:
            return "watkins-glen-classic-boot"
        if "classic" in combined:
            return "watkins-glen-classic-boot"
        return "watkins-glen"
    if "spa" in combined:
        return "spa"
    if "nurburgring" in combined or "nürburgring" in combined:
        return "nurburgring-gp"
    if "road america" in combined or "road-america" in combined:
        return "road-america"

    slug_base = "-".join(_tokenize(f"{name} {variant}"))
    return slug_base or str(track.get("id") or "unknown")


class Garage61Client:
    """Authenticated HTTP client for Garage61 API v1 (`https://garage61.net/api/v1`)."""

    BASE_URL = "https://garage61.net/api/v1"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        session: requests.Session | None = None,
        timeout: float = 30.0,
        cache_dir: str | Path | None = None,
        use_cache: bool | None = None,
        cache_ttl_s: int | None = None,
        max_retries: int = 3,
        retry_backoff_s: float = 0.5,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.GARAGE61_API_KEY).strip()
        self.base_url = (base_url or settings.GARAGE61_BASE_URL or self.BASE_URL).rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        # Disable disk/memory caching automatically when a custom test session is injected
        # unless the caller explicitly sets `use_cache=True` or provides `cache_dir`.
        if use_cache is None:
            self.use_cache = (session is None) or (cache_dir is not None)
        else:
            self.use_cache = bool(use_cache)
        self.cache_dir = Path(cache_dir).resolve() if cache_dir is not None else settings.g61_cache_path
        self.cache_ttl_s = int(cache_ttl_s if cache_ttl_s is not None else settings.G61_CACHE_TTL_SECONDS)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = float(retry_backoff_s)

        # In-memory session caches
        self._mem_catalog: dict[str, Any] = {}

        if self.api_key:
            self.session.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Accept": "application/json",
                }
            )

    def _headers(self, accept: str = "application/json") -> dict[str, str]:
        headers = {"Accept": accept}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _csv_param(value: list[Any] | tuple[Any, ...] | str | int | None) -> str | None:
        """Serialize a list or scalar parameter into a comma-separated string (`explode=false`)."""
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return ",".join(str(v) for v in value)
        return str(value)

    @staticmethod
    def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
        """Filter out None values from query parameters and format booleans as lowercase."""
        cleaned: dict[str, Any] = {}
        for k, v in params.items():
            if v is None:
                continue
            if isinstance(v, bool):
                cleaned[k] = "true" if v else "false"
            else:
                cleaned[k] = v
        return cleaned

    # -------------------------------------------------------------------------
    # Local cache helpers (.cache/g61/catalog and .cache/g61/laps)
    # -------------------------------------------------------------------------

    def _read_json_cache(self, name: str) -> Any | None:
        if not self.use_cache:
            return None
        if name in self._mem_catalog:
            return self._mem_catalog[name]
        path = self.cache_dir / "catalog" / f"{name}.json"
        if not path.is_file():
            return None
        try:
            age_s = time.time() - path.stat().st_mtime
            if self.cache_ttl_s > 0 and age_s > self.cache_ttl_s:
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
            self._mem_catalog[name] = data
            return data
        except Exception:
            return None

    def _write_json_cache(self, name: str, data: Any) -> None:
        if not self.use_cache:
            return
        self._mem_catalog[name] = data
        try:
            path = self.cache_dir / "catalog" / f"{name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed writing Garage61 JSON cache %s: %s", name, exc)

    def _read_csv_cache(self, lap_id: str) -> str | None:
        if not self.use_cache:
            return None
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(lap_id))
        path = self.cache_dir / "laps" / f"{safe_id}.csv"
        if not path.is_file() or path.stat().st_size == 0:
            return None
        try:
            return path.read_text(encoding="utf-8")
        except Exception:
            return None

    def _write_csv_cache(self, lap_id: str, csv_text: str) -> None:
        if not self.use_cache or not csv_text:
            return
        try:
            safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(lap_id))
            path = self.cache_dir / "laps" / f"{safe_id}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(csv_text, encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed writing Garage61 CSV cache %s: %s", lap_id, exc)

    # -------------------------------------------------------------------------
    # HTTP execution with HTTP 429 retry/backoff
    # -------------------------------------------------------------------------

    def _execute_http(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> requests.Response:
        """Execute an HTTP request with automatic retry/backoff on HTTP 429 rate limits."""
        method_upper = method.upper()
        http_fn = getattr(self.session, method_upper.lower(), None)

        response: Any = None
        for attempt in range(self.max_retries + 1):
            if http_fn is not None and method_upper in ("GET", "POST", "DELETE", "PUT", "PATCH"):
                response = http_fn(url, **kwargs)
            else:
                response = self.session.request(method_upper, url, **kwargs)

            status = getattr(response, "status_code", 200)
            if status == 429 and attempt < self.max_retries:
                retry_after_hdr = None
                headers = getattr(response, "headers", None)
                if headers and hasattr(headers, "get"):
                    retry_after_hdr = headers.get("Retry-After")
                delay = self.retry_backoff_s * (2 ** attempt)
                if retry_after_hdr is not None:
                    try:
                        delay = max(0.0, float(retry_after_hdr))
                    except ValueError:
                        pass
                logger.warning("Garage61 HTTP 429 on %s; retrying in %.2fs (%d/%d).", url, delay, attempt + 1, self.max_retries)
                if delay > 0:
                    time.sleep(delay)
                continue
            break

        return response

    def _request_json(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any] | list[Any]:
        """Execute an HTTP request against Garage 61 API v1 and return parsed JSON or status."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        clean_q = self._clean_params(params) if params else None

        kwargs: dict[str, Any] = {
            "headers": self._headers(),
            "timeout": self.timeout,
        }
        if clean_q:
            kwargs["params"] = clean_q
        if json_body is not None:
            kwargs["json"] = json_body

        response = self._execute_http(method, url, **kwargs)
        response.raise_for_status()
        if getattr(response, "status_code", 200) in (201, 204) and not getattr(response, "text", "").strip():
            return {"status": "success", "status_code": response.status_code}
        try:
            return response.json()
        except Exception:
            return {"status": "success", "status_code": getattr(response, "status_code", 200)}

    def _request_bytes(self, path: str, accept: str = "application/octet-stream, */*") -> bytes:
        """Execute a GET request returning raw binary bytes."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        response = self._execute_http(
            "GET",
            url,
            headers=self._headers(accept=accept),
            timeout=self.timeout,
        )
        response.raise_for_status()
        content = getattr(response, "content", None)
        if isinstance(content, bytes):
            return content
        text = getattr(response, "text", "")
        return text.encode("utf-8") if isinstance(text, str) else b""

    def _request_text(self, path: str, accept: str = "text/csv, application/octet-stream, */*") -> str:
        """Execute a GET request returning raw text (e.g., CSV)."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        response = self._execute_http(
            "GET",
            url,
            headers=self._headers(accept=accept),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.text

    @staticmethod
    def _extract_items(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in ("items", "laps", "events", "cars", "tracks", "data", "results"):
                val = payload.get(key)
                if isinstance(val, list):
                    return val
            if "id" in payload:
                return [payload]
        return []

    @staticmethod
    def _is_complete_lap(lap: dict[str, Any]) -> bool:
        """Return True if a Garage 61 lap metadata record is a full, timed flying lap."""
        if lap.get("incomplete") is True:
            return False
        if lap.get("pitOut") is True or lap.get("pitIn") is True or lap.get("pitlane") is True:
            return False
        lap_time = lap.get("lapTime") or lap.get("lap_time")
        if lap_time is not None:
            try:
                if float(lap_time) < 20.0:
                    return False
            except (TypeError, ValueError):
                return False
        return True

    # -------------------------------------------------------------------------
    # Catalog & Entity Resolution Helpers
    # -------------------------------------------------------------------------

    def get_my_slug(self) -> str:
        """Return the authenticated user's Garage 61 slug (required by `GET /events?user=...`)."""
        me = self.get_me()
        if isinstance(me, dict):
            slug = me.get("slug") or me.get("username") or me.get("id")
            if slug:
                return str(slug)
        raise Garage61Error("Unable to resolve authenticated user slug from GET /me.")

    def resolve_car_ids(self, car_query: str | int | list[int] | None) -> list[int]:
        """Resolve a car name, slug, or integer ID into Garage 61 integer car IDs."""
        if car_query is None:
            return []
        if isinstance(car_query, int):
            return [car_query]
        if isinstance(car_query, (list, tuple)):
            out_ids: list[int] = []
            for item in car_query:
                out_ids.extend(self.resolve_car_ids(item))
            return out_ids
        q_str = str(car_query).strip()
        if not q_str:
            return []
        if q_str.isdigit() or (q_str.startswith("-") and q_str[1:].isdigit()):
            return [int(q_str)]

        cars = self._extract_items(self.find_cars())
        q_tokens = _tokenize(q_str)
        # Map common nicknames ("lambo" -> "lamborghini", "merc" -> "mercedes", "fezza" -> "ferrari")
        alias_map = {"lambo": "lamborghini", "merc": "mercedes", "porche": "porsche", "macca": "mclaren"}
        q_tokens = [alias_map.get(t, t) for t in q_tokens]

        scored: list[tuple[int, int]] = []
        for car in cars:
            cid = car.get("id")
            if cid is None:
                continue
            name_str = str(car.get("name") or "")
            name_tokens = _tokenize(name_str)
            name_joined = " ".join(name_tokens)
            hits = sum(1 for t in q_tokens if t in name_tokens or any(t in nt for nt in name_tokens))
            if hits == len(q_tokens) and hits > 0:
                # Exact full-token match ranks highest
                scored.append((hits + (2 if " ".join(q_tokens) in name_joined else 0), int(cid)))
        if not scored and q_tokens:
            # Partial match fallback
            for car in cars:
                cid = car.get("id")
                if cid is None:
                    continue
                name_tokens = _tokenize(str(car.get("name") or ""))
                hits = sum(1 for t in q_tokens if any(t in nt for nt in name_tokens))
                if hits > 0:
                    scored.append((hits, int(cid)))

        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            return []
        top_score = scored[0][0]
        return [cid for sc, cid in scored if sc == top_score]

    def resolve_track_ids(self, track_query: str | int | list[int] | None) -> list[int]:
        """Resolve a track name, variant, slug, or integer ID into Garage 61 integer track IDs."""
        if track_query is None:
            return []
        if isinstance(track_query, int):
            return [track_query]
        if isinstance(track_query, (list, tuple)):
            out_ids: list[int] = []
            for item in track_query:
                out_ids.extend(self.resolve_track_ids(item))
            return out_ids
        q_str = str(track_query).strip()
        if not q_str:
            return []
        if q_str.isdigit():
            return [int(q_str)]

        tracks = self._extract_items(self.find_tracks())
        q_tokens = _tokenize(q_str)
        scored: list[tuple[int, int]] = []
        for track in tracks:
            tid = track.get("id")
            if tid is None:
                continue
            full_name = f"{track.get('name', '')} {track.get('variant', '')}"
            t_tokens = _tokenize(full_name)
            hits = sum(1 for t in q_tokens if t in t_tokens or any(t in tt for tt in t_tokens))
            if hits == len(q_tokens) and hits > 0:
                # Prefer current (non-2008 / non-legacy) layouts slightly when unscoped
                bonus = 0 if ("2008" in t_tokens or "legacy" in t_tokens) else 1
                scored.append((hits * 10 + bonus, int(tid)))

        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            return []
        # Return all matching IDs at the highest match tier (or all matching modern variants)
        return [tid for _, tid in scored]

    # -------------------------------------------------------------------------
    # High-level coaching convenience methods (Live OpenAPI v1 compliant)
    # -------------------------------------------------------------------------

    def get_my_recent_events(
        self,
        car_slug: str | int | None = None,
        track_slug: str | int | None = None,
        limit: int = 50,
        require_laps: bool = True,
    ) -> list[dict[str, Any]]:
        """List the authenticated user's recent Garage 61 events, optionally filtered by car/track."""
        user_slug = self.get_my_slug()
        car_ids = set(self.resolve_car_ids(car_slug)) if car_slug is not None else set()
        track_ids = set(self.resolve_track_ids(track_slug)) if track_slug is not None else set()

        # Pass single car/track ID directly to API when uniquely resolved; otherwise filter locally
        api_car = next(iter(car_ids)) if len(car_ids) == 1 else None
        api_track = next(iter(track_ids)) if len(track_ids) == 1 else None

        events = self._extract_items(
            self.find_events(user=user_slug, car=api_car, track=api_track, limit=limit)
        )

        matched: list[dict[str, Any]] = []
        for ev in events:
            if require_laps and int(ev.get("lapCount") or 0) <= 0:
                continue
            ev_car = ev.get("car")
            ev_car_id = ev_car.get("id") if isinstance(ev_car, dict) else ev_car
            ev_track = ev.get("track")
            ev_track_id = ev_track.get("id") if isinstance(ev_track, dict) else ev_track

            if car_ids and ev_car_id not in car_ids:
                continue
            if track_ids and ev_track_id not in track_ids:
                continue
            matched.append(ev)

        return matched

    def get_my_latest_stint(
        self,
        car_slug: str | int | None = None,
        track_slug: str | int | None = None,
        event_limit: int = 50,
        event_offset: int = 0,
    ) -> dict[str, Any]:
        """Resolve the user's latest (or offset-th previous) stint via `GET /events` + `GET /events/{id}`.

        Returns a dict containing:
        - `event`: full event metadata from `GET /events/{id}`
        - `all_laps`: all laps recorded in the event
        - `complete_laps`: non-pit, non-incomplete timed flying laps sorted chronologically
        - `best_lap`: fastest clean complete lap (or fastest complete lap if all had off-tracks)
        - `car_id`, `car_name`, `track_id`, `track_name`, `track_variant`, `track_slug`
        """
        events = self.get_my_recent_events(
            car_slug=car_slug,
            track_slug=track_slug,
            limit=event_limit,
            require_laps=True,
        )
        if len(events) <= event_offset:
            raise Garage61Error(
                f"No matching Garage 61 events found for car={car_slug!r}, track={track_slug!r} (offset={event_offset})."
            )

        target_summary = events[event_offset]
        ev_id = str(target_summary["id"])
        full_event = self.get_event(ev_id)
        if not isinstance(full_event, dict):
            full_event = dict(target_summary)

        all_laps = full_event.get("laps") if isinstance(full_event.get("laps"), list) else []
        complete_laps = [lap for lap in all_laps if self._is_complete_lap(lap)]
        if not complete_laps:
            complete_laps = [lap for lap in all_laps if lap.get("id")]

        if not complete_laps:
            raise Garage61Error(f"Event {ev_id} contains no downloadable laps.")

        clean_laps = [lap for lap in complete_laps if lap.get("clean") is True]
        pool = clean_laps if clean_laps else complete_laps
        best_lap = min(pool, key=lambda l: float(l.get("lapTime") or l.get("lap_time") or 99999.0))

        car_obj = full_event.get("car") if isinstance(full_event.get("car"), dict) else {}
        track_obj = full_event.get("track") if isinstance(full_event.get("track"), dict) else {}

        return {
            "event": full_event,
            "event_id": ev_id,
            "all_laps": all_laps,
            "complete_laps": complete_laps,
            "best_lap": best_lap,
            "car_id": car_obj.get("id"),
            "car_name": car_obj.get("name"),
            "track_id": track_obj.get("id"),
            "track_name": track_obj.get("name"),
            "track_variant": track_obj.get("variant"),
            "track_slug": resolve_track_slug(track_obj),
        }

    def get_my_latest_lap(
        self,
        car_slug: str | int | None = None,
        track_slug: str | int | None = None,
    ) -> dict[str, Any]:
        """Resolve the authenticated user's latest timed lap via OpenAPI v1 `/events` + `/events/{id}`.

        Falls back to `GET /laps?drivers=me&cars=...&tracks=...&group=none&unclean=true` when
        events discovery is unavailable.
        """
        try:
            stint = self.get_my_latest_stint(car_slug=car_slug, track_slug=track_slug)
            lap = dict(stint["best_lap"])
            if "track_slug" not in lap:
                lap["track_slug"] = stint["track_slug"]
            if "car_id" not in lap and stint["car_id"] is not None:
                lap["car_id"] = stint["car_id"]
            if "track_id" not in lap and stint["track_id"] is not None:
                lap["track_id"] = stint["track_id"]
            return lap
        except Garage61Error:
            raise
        except Exception as exc:
            logger.debug("Event-based latest lap lookup failed (%s); falling back to /laps.", exc)

        car_ids = self.resolve_car_ids(car_slug) if car_slug is not None else []
        track_ids = self.resolve_track_ids(track_slug) if track_slug is not None else []
        if not track_ids:
            raise Garage61Error(
                f"No laps found for car={car_slug!r}, track={track_slug!r} (track ID required for /laps fallback)."
            )

        laps = self._extract_items(
            self.find_laps(
                drivers="me",
                cars=car_ids or None,
                tracks=track_ids,
                unclean=True,
                group="none",
                limit=25,
            )
        )
        complete = [lap for lap in laps if self._is_complete_lap(lap)] or laps
        if not complete:
            raise Garage61Error(f"No laps found at /laps for car={car_slug!r}, track={track_slug!r}.")
        complete.sort(key=lambda l: str(l.get("startTime") or ""), reverse=True)
        return complete[0]

    def get_fastest_comparison_lap(
        self,
        car_slug: str | int,
        track_slug: str | int,
        team_id: str | None = None,
        exclude_driver_slug: str | None = None,
    ) -> dict[str, Any]:
        """Resolve the fastest telemetry-accessible comparison lap for the given car and track.

        Uses Garage 61 API v1 integer `cars` and `tracks` IDs and filters `canViewTelemetry`
        locally instead of passing `seeTelemetry=true` (which returns HTTP 403 on Free accounts).

        1. First checks team laps when `team_id` is provided (gracefully ignoring 403/404).
        2. Falls back to the fastest clean public lap with accessible telemetry.
        """
        car_ids = self.resolve_car_ids(car_slug)
        track_ids = self.resolve_track_ids(track_slug)
        cars_param: list[int] | str | int = car_ids if car_ids else car_slug
        tracks_param: list[int] | str | int = track_ids if track_ids else track_slug

        def _pick_best(laps: list[dict[str, Any]]) -> dict[str, Any] | None:
            eligible: list[dict[str, Any]] = []
            for lap in laps:
                # Default True if key omitted in minimal test payloads
                if lap.get("canViewTelemetry") is False:
                    continue
                if exclude_driver_slug:
                    drv = lap.get("driver")
                    drv_slug = drv.get("slug") if isinstance(drv, dict) else drv
                    if drv_slug == exclude_driver_slug:
                        continue
                eligible.append(lap)
            if not eligible:
                return None
            return min(
                eligible,
                key=lambda l: float(l.get("lapTime") or l.get("lap_time") or 99999.0),
            )

        if team_id:
            try:
                team_laps = self._extract_items(
                    self.find_laps(
                        cars=cars_param,
                        tracks=tracks_param,
                        teams=team_id,
                        limit=20,
                    )
                )
                best_team = _pick_best(team_laps)
                if best_team is not None:
                    return best_team
            except requests.HTTPError as exc:
                logger.debug("Team comparison lap query skipped (%s); falling back to public.", exc)

        public_laps = self._extract_items(
            self.find_laps(
                cars=cars_param,
                tracks=tracks_param,
                limit=25,
            )
        )
        best_pub = _pick_best(public_laps)
        if best_pub is None:
            raise Garage61Error(
                f"No telemetry-accessible comparison laps found for car={car_slug!r}, track={track_slug!r}."
            )
        return best_pub

    def download_lap_csv(self, lap_id: str, track_length_m: float | None = None) -> pd.DataFrame:
        """Download (or load from local cache) and parse the 60 Hz telemetry CSV stream."""
        csv_text = self.get_lap_csv(lap_id)
        df = pd.read_csv(io.StringIO(csv_text))
        return normalize_telemetry_columns(df, track_length_m=track_length_m)

    # -------------------------------------------------------------------------
    # Garage 61 OpenAPI v1 Endpoints (16 Core Driving Data, Content, User & Team Endpoints)
    # -------------------------------------------------------------------------

    # 1. GET /car-groups (operationId: findCarGroups)
    def find_car_groups(self) -> dict[str, Any] | list[Any]:
        """Available car groups (`GET /car-groups`)."""
        return self._request_json("GET", "/car-groups")

    # 2. GET /cars (operationId: findCars)
    def find_cars(self) -> dict[str, Any] | list[Any]:
        """Available cars (`GET /cars`), cached locally when caching is enabled."""
        cached = self._read_json_cache("cars")
        if cached is not None:
            return cached
        data = self._request_json("GET", "/cars")
        self._write_json_cache("cars", data)
        return data

    # 3. GET /events (operationId: findEvents)
    def find_events(
        self,
        platform: str | None = None,
        platform_event: str | None = None,
        after: str | None = None,
        before: str | None = None,
        car: int | None = None,
        track: int | None = None,
        user: str | None = None,
        team: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> dict[str, Any] | list[Any]:
        """Find events (`GET /events`). Automatically resolves `user='me'` to the user's slug."""
        resolved_user = user
        if resolved_user == "me":
            resolved_user = self.get_my_slug()
        return self._request_json(
            "GET",
            "/events",
            params={
                "platform": platform,
                "platformEvent": platform_event,
                "after": after,
                "before": before,
                "car": car,
                "track": track,
                "user": resolved_user,
                "team": team,
                "limit": limit,
                "offset": offset,
            },
        )

    # 4. GET /events/{id} (operationId: getEvent)
    def get_event(self, id: str) -> dict[str, Any] | list[Any]:
        """Get event details (`GET /events/{id}`)."""
        return self._request_json("GET", f"/events/{id}")

    # 5. GET /laps (operationId: findLaps)
    def find_laps(
        self,
        tracks: list[int] | str | int | None = None,
        cars: list[int] | str | int | None = None,
        seasons: list[int] | str | int | None = None,
        drivers: list[str] | str | None = None,
        teams: list[str] | str | None = None,
        extra_drivers: list[str] | str | None = None,
        age: int | None = None,
        after: str | None = None,
        session_types: list[int] | str | int | None = None,
        session_setup_types: list[int] | str | int | None = None,
        see_telemetry: bool | None = None,
        see_ghost_lap: bool | None = None,
        see_setup: bool | None = None,
        lap_types: list[int] | str | int | None = None,
        push_to_pass: bool | None = None,
        event: str | None = None,
        unclean: bool | None = None,
        min_weight_penalty: float | None = None,
        max_weight_penalty: float | None = None,
        min_power_adjust: float | None = None,
        max_power_adjust: float | None = None,
        min_rating: int | None = None,
        max_rating: int | None = None,
        min_fuel: float | None = None,
        max_fuel: float | None = None,
        min_fuel_used: float | None = None,
        max_fuel_used: float | None = None,
        min_lap_time: float | None = None,
        max_lap_time: float | None = None,
        min_conditions_track_usage: int | None = None,
        max_conditions_track_usage: int | None = None,
        min_conditions_track_wetness: int | None = None,
        max_conditions_track_wetness: int | None = None,
        min_conditions_track_temp: float | None = None,
        max_conditions_track_temp: float | None = None,
        min_conditions_air_temp: float | None = None,
        max_conditions_air_temp: float | None = None,
        min_conditions_wind_vel: float | None = None,
        max_conditions_wind_vel: float | None = None,
        min_conditions_relative_humidity: float | None = None,
        max_conditions_relative_humidity: float | None = None,
        min_conditions_fog_level: float | None = None,
        max_conditions_fog_level: float | None = None,
        min_conditions_precipitation: float | None = None,
        max_conditions_precipitation: float | None = None,
        min_conditions_cloud: int | None = None,
        max_conditions_cloud: int | None = None,
        conditions_wind_dir: list[int] | str | int | None = None,
        round_units: str | None = None,
        group: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> dict[str, Any] | list[Any]:
        """Find laps and lap records (`GET /laps`)."""
        return self._request_json(
            "GET",
            "/laps",
            params={
                "cars": self._csv_param(cars),
                "tracks": self._csv_param(tracks),
                "seasons": self._csv_param(seasons),
                "drivers": self._csv_param(drivers),
                "teams": self._csv_param(teams),
                "extraDrivers": self._csv_param(extra_drivers),
                "age": age,
                "after": after,
                "sessionTypes": self._csv_param(session_types),
                "sessionSetupTypes": self._csv_param(session_setup_types),
                "seeTelemetry": see_telemetry,
                "seeGhostLap": see_ghost_lap,
                "seeSetup": see_setup,
                "lapTypes": self._csv_param(lap_types),
                "pushToPass": push_to_pass,
                "event": event,
                "unclean": unclean,
                "minWeightPenalty": min_weight_penalty,
                "maxWeightPenalty": max_weight_penalty,
                "minPowerAdjust": min_power_adjust,
                "maxPowerAdjust": max_power_adjust,
                "minRating": min_rating,
                "maxRating": max_rating,
                "minFuel": min_fuel,
                "maxFuel": max_fuel,
                "minFuelUsed": min_fuel_used,
                "maxFuelUsed": max_fuel_used,
                "minLapTime": min_lap_time,
                "maxLapTime": max_lap_time,
                "minConditionsTrackUsage": min_conditions_track_usage,
                "maxConditionsTrackUsage": max_conditions_track_usage,
                "minConditionsTrackWetness": min_conditions_track_wetness,
                "maxConditionsTrackWetness": max_conditions_track_wetness,
                "minConditionsTrackTemp": min_conditions_track_temp,
                "maxConditionsTrackTemp": max_conditions_track_temp,
                "minConditionsAirTemp": min_conditions_air_temp,
                "maxConditionsAirTemp": max_conditions_air_temp,
                "minConditionsWindVel": min_conditions_wind_vel,
                "maxConditionsWindVel": max_conditions_wind_vel,
                "minConditionsRelativeHumidity": min_conditions_relative_humidity,
                "maxConditionsRelativeHumidity": max_conditions_relative_humidity,
                "minConditionsFogLevel": min_conditions_fog_level,
                "maxConditionsFogLevel": max_conditions_fog_level,
                "minConditionsPrecipitation": min_conditions_precipitation,
                "maxConditionsPrecipitation": max_conditions_precipitation,
                "minConditionsCloud": min_conditions_cloud,
                "maxConditionsCloud": max_conditions_cloud,
                "conditionsWindDir": self._csv_param(conditions_wind_dir),
                "round": round_units,
                "group": group,
                "limit": limit,
                "offset": offset,
            },
        )

    # 6. GET /laps/{id} (operationId: getLap)
    def get_lap(self, id: str) -> dict[str, Any] | list[Any]:
        """Get information about a specific lap (`GET /laps/{id}`)."""
        return self._request_json("GET", f"/laps/{id}")

    # 7. GET /laps/{id}/csv (operationId: getLapCSV)
    def get_lap_csv(self, id: str) -> str:
        """Export the telemetry for a lap as a CSV file (`GET /laps/{id}/csv`), cached locally."""
        cached = self._read_csv_cache(id)
        if cached is not None:
            return cached
        csv_text = self._request_text(f"/laps/{id}/csv", accept="text/csv, application/octet-stream, */*")
        self._write_csv_cache(id, csv_text)
        return csv_text

    # 8. GET /laps/{id}/ghost.bin (operationId: getLapGhost)
    def get_lap_ghost(self, id: str) -> bytes:
        """Download the ghost lap file for a lap (`GET /laps/{id}/ghost.bin`)."""
        return self._request_bytes(f"/laps/{id}/ghost.bin")

    # 9. GET /me (operationId: me)
    def get_me(self) -> dict[str, Any] | list[Any]:
        """Information about the currently authenticated user (`GET /me`), cached locally."""
        cached = self._read_json_cache("me")
        if cached is not None:
            return cached
        data = self._request_json("GET", "/me")
        self._write_json_cache("me", data)
        return data

    # 10. GET /me/accounts (operationId: getAccounts)
    def get_accounts(self, rating_history: bool | None = None) -> dict[str, Any] | list[Any]:
        """Get linked accounts for the current user (`GET /me/accounts`)."""
        return self._request_json(
            "GET",
            "/me/accounts",
            params={"ratingHistory": rating_history},
        )

    # 11. GET /me/statistics (operationId: getStatistics)
    def get_statistics(
        self,
        start: str | None = None,
        end: str | None = None,
        cars: list[int] | str | int | None = None,
        tracks: list[int] | str | int | None = None,
    ) -> dict[str, Any] | list[Any]:
        """Get personal driving statistics (`GET /me/statistics`)."""
        return self._request_json(
            "GET",
            "/me/statistics",
            params={
                "start": start,
                "end": end,
                "cars": self._csv_param(cars),
                "tracks": self._csv_param(tracks),
            },
        )

    # 12. GET /platforms (operationId: findPlatforms)
    def find_platforms(self) -> dict[str, Any] | list[Any]:
        """Available platforms (`GET /platforms`)."""
        return self._request_json("GET", "/platforms")

    # 13. GET /teams (operationId: findTeams)
    def find_teams(self) -> dict[str, Any] | list[Any]:
        """Joined teams (`GET /teams`)."""
        return self._request_json("GET", "/teams")

    # 14. GET /teams/{id} (operationId: getTeam)
    def get_team(self, id: str) -> dict[str, Any] | list[Any]:
        """Get information about a specific team (`GET /teams/{id}`)."""
        return self._request_json("GET", f"/teams/{id}")

    # 15. GET /teams/{team}/statistics (operationId: getTeamStatistics)
    def get_team_statistics(
        self,
        team: str,
        start: str | None = None,
        end: str | None = None,
        cars: list[int] | str | int | None = None,
        tracks: list[int] | str | int | None = None,
    ) -> dict[str, Any] | list[Any]:
        """Get team driving statistics (`GET /teams/{team}/statistics`)."""
        return self._request_json(
            "GET",
            f"/teams/{team}/statistics",
            params={
                "start": start,
                "end": end,
                "cars": self._csv_param(cars),
                "tracks": self._csv_param(tracks),
            },
        )

    # 16. GET /tracks (operationId: findTracks)
    def find_tracks(self) -> dict[str, Any] | list[Any]:
        """Available tracks (`GET /tracks`), cached locally when caching is enabled."""
        cached = self._read_json_cache("tracks")
        if cached is not None:
            return cached
        data = self._request_json("GET", "/tracks")
        self._write_json_cache("tracks", data)
        return data


COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "distance_m": ("distance_m", "LapDist", "Dist", "Distance", "s", "lap_distance"),
    "lap_dist_pct": ("lap_dist_pct", "LapDistPct"),
    "time_s": ("time_s", "SessionTime", "Time", "LapCurrentLapTime", "t", "time"),
    "speed": ("speed", "Speed", "Velocity", "v", "speed_mps", "speed_kph"),
    "brake": ("brake", "Brake", "BrakeRaw", "brake_pct"),
    "throttle": ("throttle", "Throttle", "ThrottleRaw", "throttle_pct"),
    "steering_deg": ("steering_deg", "SteeringWheelAngle", "Steer", "steering", "delta_deg"),
    "lat_accel_g": ("lat_accel_g", "LatAccel", "ay", "lat_g", "G_lat"),
    "lon_accel_g": ("lon_accel_g", "LongAccel", "ax", "lon_g", "G_lon"),
    "yaw_rate_rad_s": ("yaw_rate_rad_s", "YawRate", "yaw_rate", "psi_dot"),
    "abs_active": ("abs_active", "BrakeABSactive", "ABSActive", "ABS", "abs"),
    "gear": ("gear", "Gear", "gear_num"),
    "rpm": ("rpm", "RPM", "EngineRPM"),
}


def normalize_telemetry_columns(
    df: pd.DataFrame,
    track_length_m: float | None = None,
) -> pd.DataFrame:
    """Standardize Garage61 / iRacing telemetry column names onto canonical names.

    Canonical columns:
    - `distance_m`: meters from start/finish line (derived from `LapDistPct` if `LapDist` absent)
    - `lap_dist_pct`: normalized [0.0, 1.0] track progress (when `LapDistPct` is present)
    - `time_s`: elapsed lap time in seconds (60 Hz default if absent)
    - `speed`: speed in m/s (or consistent units)
    - `brake`: normalized [0.0, 1.0] brake pedal position
    - `throttle`: normalized [0.0, 1.0] throttle pedal position
    - `steering_deg`: steering wheel angle in degrees
    - `lat_accel_g`: lateral acceleration in G
    - `lon_accel_g`: longitudinal acceleration in G
    - `abs_active`: float [0.0, 1.0] ABS intervention flag (casts boolean `ABSActive` safely)
    """
    out = df.copy()
    existing_lower = {c.lower(): c for c in out.columns}
    had_raw_time = any(alias.lower() in existing_lower for alias in COLUMN_ALIASES["time_s"])

    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in out.columns:
            continue
        for alias in aliases:
            match_col = out.columns[out.columns == alias]
            if len(match_col) > 0:
                out[canonical] = out[match_col[0]]
                break
            if alias.lower() in existing_lower:
                out[canonical] = out[existing_lower[alias.lower()]]
                break

    # Convert iRacing SI units when raw iRacing column names are used:
    # iRacing SteeringWheelAngle is in radians; LatAccel/LongAccel are in m/s^2.
    if "SteeringWheelAngle" in df.columns and "steering_deg" not in df.columns:
        out["steering_deg"] = np.degrees(df["SteeringWheelAngle"].astype(float))
    if "LatAccel" in df.columns and "lat_accel_g" not in df.columns:
        lat_vals = df["LatAccel"].astype(float)
        out["lat_accel_g"] = lat_vals / 9.80665 if lat_vals.abs().max() > 6.0 else lat_vals
    if "LongAccel" in df.columns and "lon_accel_g" not in df.columns:
        lon_vals = df["LongAccel"].astype(float)
        out["lon_accel_g"] = lon_vals / 9.80665 if lon_vals.abs().max() > 6.0 else lon_vals

    # Normalize brake and throttle to [0.0, 1.0] if reported in [0, 100]%
    for pedal_col in ("brake", "throttle"):
        if pedal_col in out.columns:
            vals = out[pedal_col].astype(float)
            if len(vals) > 0 and float(vals.max()) > 1.5:
                out[pedal_col] = vals / 100.0

    # Cast boolean ABSActive -> float so numeric channel filters never drop it
    if "abs_active" in out.columns:
        out["abs_active"] = out["abs_active"].astype(float)

    # Derive `distance_m` from `LapDistPct` when `LapDist` / `distance_m` is absent (live Garage 61 CSVs)
    if "distance_m" not in out.columns and "lap_dist_pct" in out.columns and len(out) > 0:
        pct = out["lap_dist_pct"].astype(float).to_numpy()
        valid = np.ones(len(pct), dtype=bool)
        if len(pct) > 20:
            # Trim leading S/F wraparound rows (e.g. initial samples at 0.999 before crossing line)
            if pct[0] > 0.5:
                first_zero = np.where(pct < 0.1)[0]
                if first_zero.size > 0 and first_zero[0] > 0:
                    valid[: first_zero[0]] = False
            # Trim trailing S/F wraparound rows (pct dropping from >0.9 back to <0.1 AFTER valid start)
            late_high = np.where(valid & (pct > 0.9))[0]
            if late_high.size > 0:
                after_high = np.where(valid & (np.arange(len(pct)) > late_high[0]) & (pct < 0.1))[0]
                if after_high.size > 0:
                    valid[after_high[0] :] = False
        if not np.all(valid):
            out = out.loc[valid].reset_index(drop=True)

        if not had_raw_time:
            out["time_s"] = np.arange(len(out), dtype=float) / 60.0

        pct_clean = out["lap_dist_pct"].astype(float).to_numpy()
        if track_length_m is None:
            if "speed" in out.columns and len(out) >= 2:
                v = out["speed"].astype(float).to_numpy()
                if "time_s" in out.columns:
                    dt = np.diff(out["time_s"].astype(float).to_numpy(), prepend=0.0)
                    if len(dt) > 1:
                        dt[0] = dt[1]
                    integrated_m = float(np.sum(np.maximum(v, 0.0) * np.maximum(dt, 0.0)))
                else:
                    integrated_m = float(np.sum(np.maximum(v, 0.0)) / 60.0)
                pct_span = max(0.5, float(pct_clean[-1] - pct_clean[0]))
                resolved_len = integrated_m / pct_span
            else:
                resolved_len = 5000.0
        else:
            resolved_len = float(track_length_m)
        out["distance_m"] = pct_clean * resolved_len

    if "time_s" not in out.columns and len(out) > 0:
        out["time_s"] = np.arange(len(out), dtype=float) / 60.0

    return out


# Module-level convenience functions matching the specification signature
def get_my_latest_lap(car_slug: str | None = None, track_slug: str | None = None) -> dict[str, Any]:
    """Resolve the user's latest lap via OpenAPI v1."""
    return Garage61Client().get_my_latest_lap(car_slug=car_slug, track_slug=track_slug)


def get_fastest_comparison_lap(
    car_slug: str,
    track_slug: str,
    team_id: str | None = None,
) -> dict[str, Any]:
    """Resolve the fastest comparison lap (team first, then fastest clean public lap)."""
    return Garage61Client().get_fastest_comparison_lap(
        car_slug=car_slug,
        track_slug=track_slug,
        team_id=team_id,
    )


def download_lap_csv(lap_id: str, track_length_m: float | None = None) -> pd.DataFrame:
    """Download and parse the 60 Hz telemetry CSV stream (`/laps/{lap_id}/csv`)."""
    return Garage61Client().download_lap_csv(lap_id=lap_id, track_length_m=track_length_m)
