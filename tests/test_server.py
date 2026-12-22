"""Unit tests for the FastMCP server (`mcp_server/server.py`), RAG store (`rag/vector_store.py`), and Garage61 client (`telemetry/g61_client.py`)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd

from mcp_server import server
from mcp_server.server import analyze_last_session, analyze_stint_braking, mcp, query_setup_guide
from rag.vector_store import query_setup_advice
from scraper.ingest_rag import VALID_COMPONENTS, VALID_PHASES, VALID_SYMPTOMS, load_and_chunk_directory
from telemetry.g61_client import Garage61Client
from tests.test_math import make_reference_corner_lap


def test_rag_chunking_and_metadata_tags() -> None:
    """Verify all GitBook markdown chunks are split on ##/### headers and tagged with valid metadata."""
    chunks = load_and_chunk_directory()
    assert len(chunks) > 5
    for chunk in chunks:
        meta = chunk["metadata"]
        assert meta["phase"] in VALID_PHASES
        assert meta["symptom"] in VALID_SYMPTOMS
        assert meta["component"] in VALID_COMPONENTS


def test_query_setup_guide_tool() -> None:
    """Verify `query_setup_guide` returns relevant setup recommendations from the vector store."""
    results = query_setup_guide(corner_phase="entry", symptom="understeer", component="arb")
    assert isinstance(results, list)
    assert len(results) >= 1
    assert any("arb" in r["text"].lower() or "anti-roll" in r["text"].lower() for r in results)

    direct = query_setup_advice("front anti-roll bar entry understeer", phase="entry", symptom="understeer", top_k=2)
    assert len(direct) == 2


def test_analyze_last_session_holds_setup_when_driver_fault_isolated() -> None:
    """Verify `analyze_last_session` sets `allow_setup_adjustments: False` when driver faults exist."""
    ref_dict = make_reference_corner_lap()
    user_dict = make_reference_corner_lap()
    # Inject lazy brake hit into user lap
    s = user_dict["distance_m"]
    user_dict["brake"] *= 0.0
    user_dict["brake"][(s >= 45.0) & (s <= 68.0)] = 0.85 * ((s[(s >= 45.0) & (s <= 68.0)] - 45.0) / 23.0)
    user_dict["brake"][(s > 68.0) & (s <= 150.0)] = 0.50

    mock_client = MagicMock(spec=Garage61Client)
    mock_client.get_my_latest_lap.return_value = {
        "id": "lap_user_101",
        "car_slug": "porsche-992-gt3-r",
        "track_slug": "unmapped-test-track",
    }
    mock_client.get_fastest_comparison_lap.return_value = {
        "id": "lap_ref_999",
    }
    mock_client.download_lap_csv.side_effect = [
        pd.DataFrame(user_dict),
        pd.DataFrame(ref_dict),
    ]

    with patch("mcp_server.server.Garage61Client", return_value=mock_client):
        result = analyze_last_session(
            car="porsche-992-gt3-r",
            track="unmapped-test-track",
            specific_corner=1,
        )

    assert result["technique_fault_isolated"] is True
    assert result["allow_setup_adjustments"] is False
    assert result["setup_recommendations"] == []
    assert len(result["flaws"]) >= 1
    assert "HOLD SETUP CHANGES" in result["coaching_diagnostics"]


def test_analyze_last_session_unlocks_setup_when_driving_is_clean() -> None:
    """Verify `analyze_last_session` sets `allow_setup_adjustments: True` and queries RAG when driving is clean."""
    ref_dict = make_reference_corner_lap()
    user_dict = make_reference_corner_lap()
    # Clean inputs, slightly lower apex speed (vehicle balance limited)
    user_dict["speed"] = user_dict["speed"] - 0.5

    mock_client = MagicMock(spec=Garage61Client)
    mock_client.get_my_latest_lap.return_value = {
        "id": "lap_user_clean",
        "car_slug": "ferrari-296-gt3",
        "track_slug": "unmapped-test-track",
    }
    mock_client.get_fastest_comparison_lap.return_value = {
        "id": "lap_ref_clean",
    }
    mock_client.download_lap_csv.side_effect = [
        pd.DataFrame(user_dict),
        pd.DataFrame(ref_dict),
    ]

    with patch("mcp_server.server.Garage61Client", return_value=mock_client):
        result = analyze_last_session(
            car="ferrari-296-gt3",
            track="unmapped-test-track",
            specific_corner=1,
            symptom="understeer",
            corner_phase="entry",
        )

    assert result["technique_fault_isolated"] is False
    assert result["allow_setup_adjustments"] is True
    assert len(result["setup_recommendations"]) >= 1
    assert "INPUTS VERIFIED CLEAN" in result["coaching_diagnostics"]


def test_garage61_client_endpoints_and_fallback() -> None:
    """Verify Garage61Client resolves IDs via OpenAPI v1, falls back from 403 team laps to public, and parses LapDistPct CSV."""
    import requests

    mock_session = MagicMock()

    def _resp(payload=None, text="", status_code=200, raise_http=False):
        r = MagicMock()
        r.status_code = status_code
        r.ok = 200 <= status_code < 300
        r.text = text
        r.headers = {}
        r.json.return_value = payload if payload is not None else {}
        if raise_http:
            r.raise_for_status.side_effect = requests.HTTPError(f"{status_code} Error")
        return r

    # Sequence for get_my_latest_lap(car_slug="lambo", track_slug="watkins glen classic boot"):
    # 1. GET /me -> slug
    r_me = _resp({"id": "u1", "slug": "matt-bacon"})
    # 2. GET /cars -> Lambo id=205
    r_cars = _resp({"items": [{"id": 205, "name": "Lamborghini Temerario GT3"}]})
    # 3. GET /tracks -> WG Classic Boot id=329
    r_tracks = _resp({"items": [{"id": 329, "name": "Watkins Glen International", "variant": "Classic Boot"}]})
    # 4. GET /events?user=matt-bacon&car=205&track=329 -> event summary
    r_events = _resp({"items": [{"id": "ev_1", "lapCount": 2, "car": {"id": 205}, "track": {"id": 329}}]})
    # 5. GET /events/ev_1 -> full stint laps
    r_ev_detail = _resp(
        {
            "id": "ev_1",
            "car": {"id": 205, "name": "Lamborghini Temerario GT3"},
            "track": {"id": 329, "name": "Watkins Glen International", "variant": "Classic Boot"},
            "laps": [
                {"id": "outlap", "lapTime": 116.0, "pitOut": True, "incomplete": False, "clean": True},
                {"id": "my_lap_1", "lapTime": 101.4, "pitOut": False, "incomplete": False, "clean": True},
            ],
        }
    )
    # Sequence for get_fastest_comparison_lap(car_slug=205, track_slug=329, team_id="team_42"):
    # 6. GET /laps?cars=205&tracks=329&teams=team_42 -> 403 Forbidden (triggers public fallback)
    r_team_403 = _resp(status_code=403, raise_http=True)
    # 7. GET /laps?cars=205&tracks=329 -> public laps (first has canViewTelemetry=False, second is accessible)
    r_pub = _resp(
        {
            "items": [
                {"id": "private_fast", "lapTime": 99.1, "canViewTelemetry": False},
                {"id": "pub_lap_fast", "lapTime": 99.8, "canViewTelemetry": True},
            ]
        }
    )
    # 8. GET /laps/pub_lap_fast/csv -> LapDistPct + bool ABSActive
    r_csv = _resp(
        text="LapDistPct,Speed,Brake,Throttle,SteeringWheelAngle,LatAccel,LongAccel,ABSActive\n"
        "0.0,50,0,100,0,0,0,False\n"
        "0.5,52,80,0,0.1,4.9,-12.0,True\n"
        "1.0,55,0,100,0,0,2.0,False\n"
    )

    mock_session.get.side_effect = [r_me, r_cars, r_tracks, r_events, r_ev_detail, r_team_403, r_pub, r_csv]

    client = Garage61Client(api_key="test_token_123", session=mock_session)
    my_lap = client.get_my_latest_lap(car_slug="lambo", track_slug="watkins glen classic boot")
    assert my_lap["id"] == "my_lap_1"
    assert my_lap["track_slug"] == "watkins-glen-classic-boot"

    comp_lap = client.get_fastest_comparison_lap(car_slug=205, track_slug=329, team_id="team_42")
    assert comp_lap["id"] == "pub_lap_fast"
    # Verify seeTelemetry was NOT sent in the public fallback params
    pub_call_params = mock_session.get.call_args_list[6].kwargs.get("params", {})
    assert "seeTelemetry" not in pub_call_params

    df = client.download_lap_csv("pub_lap_fast")
    assert "distance_m" in df.columns
    assert "steering_deg" in df.columns
    assert df["throttle"].max() <= 1.0
    assert df["abs_active"].sum() == 1.0


def test_garage61_429_retry_and_local_cache(tmp_path) -> None:
    """Verify HTTP 429 retry/backoff, `find_events(user='me')` slug resolution, and local disk caching."""
    mock_session = MagicMock()

    r_429 = MagicMock()
    r_429.status_code = 429
    r_429.headers = {"Retry-After": "0"}

    r_me = MagicMock()
    r_me.status_code = 200
    r_me.headers = {}
    r_me.json.return_value = {"id": "u1", "slug": "matt-bacon"}

    r_events = MagicMock()
    r_events.status_code = 200
    r_events.headers = {}
    r_events.json.return_value = {"items": [{"id": "ev_cached"}]}

    r_csv = MagicMock()
    r_csv.status_code = 200
    r_csv.headers = {}
    r_csv.text = "LapDist,Speed,Brake,Throttle\n0,50,0,1\n10,50,0,1\n"

    # First call hits 429, second succeeds for /me, third for /events, fourth for /laps/lap_x/csv
    mock_session.get.side_effect = [r_429, r_me, r_events, r_csv]

    client1 = Garage61Client(
        api_key="test_key",
        session=mock_session,
        cache_dir=tmp_path,
        use_cache=True,
        retry_backoff_s=0.0,
    )
    events = client1.find_events(user="me", limit=5)
    assert events == {"items": [{"id": "ev_cached"}]}
    # Confirm /events received resolved slug "matt-bacon", not "me"
    events_call_params = mock_session.get.call_args_list[2].kwargs.get("params", {})
    assert events_call_params["user"] == "matt-bacon"

    csv_text = client1.get_lap_csv("lap_x")
    assert "LapDist" in csv_text
    assert mock_session.get.call_count == 4

    # New client pointing at same cache_dir should serve /me and lap_x CSV from disk with 0 HTTP calls
    mock_session2 = MagicMock()
    client2 = Garage61Client(
        api_key="test_key",
        session=mock_session2,
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert client2.get_me()["slug"] == "matt-bacon"
    assert "LapDist" in client2.get_lap_csv("lap_x")
    assert mock_session2.get.call_count == 0


def test_analyze_stint_braking_tool() -> None:
    """Verify `analyze_stint_braking` compares a full stint against prior baseline + reference and holds setup."""
    ref_dict = make_reference_corner_lap()
    ref_dict["abs_active"] = pd.Series([0.0] * len(ref_dict["distance_m"])).to_numpy()

    user_dict = make_reference_corner_lap()
    s = user_dict["distance_m"]
    user_dict["brake"] = user_dict["brake"] * 0.0
    user_dict["brake"][(s >= 60.0) & (s < 62.0)] = 0.95
    user_dict["brake"][(s >= 62.0) & (s <= 72.0)] = 0.65
    user_dict["brake"][(s > 72.0) & (s <= 150.0)] = 0.25
    user_dict["abs_active"] = ((s >= 62.0) & (s <= 90.0)).astype(float)

    mock_client = MagicMock(spec=Garage61Client)
    mock_client.get_my_slug.return_value = "matt-bacon"
    mock_client.get_my_latest_stint.side_effect = [
        # Current stint
        {
            "event_id": "ev_now",
            "car_id": 205,
            "car_name": "Lamborghini Temerario GT3",
            "track_id": 329,
            "track_name": "Watkins Glen International",
            "track_slug": "unmapped-test-track",
            "complete_laps": [{"id": "lap_now_1", "lapTime": 101.4}],
            "best_lap": {"id": "lap_now_1", "lapTime": 101.4},
        },
        # Baseline stint
        {
            "event_id": "ev_prev",
            "car_id": 205,
            "car_name": "Lamborghini Temerario GT3",
            "track_id": 444,
            "track_name": "Circuit de Spa-Francorchamps",
            "track_slug": "spa",
            "complete_laps": [{"id": "lap_prev_1", "lapTime": 137.7}],
            "best_lap": {"id": "lap_prev_1", "lapTime": 137.7},
        },
    ]
    mock_client.get_fastest_comparison_lap.return_value = {"id": "lap_ref_1"}
    mock_client.download_lap_csv.side_effect = [
        pd.DataFrame(ref_dict),
        pd.DataFrame(user_dict),
        pd.DataFrame(ref_dict),
    ]

    with patch("mcp_server.server.Garage61Client", return_value=mock_client):
        result = analyze_stint_braking(car="lambo", track="watkins glen classic boot")

    assert result["event_id"] == "ev_now"
    assert result["baseline_event_id"] == "ev_prev"
    assert result["technique_fault_isolated"] is True
    assert result["allow_setup_adjustments"] is False
    assert result["brake_comparison"]["after_summary"]["zone_count"] >= 1
    assert result["brake_comparison"]["before_summary"]["zone_count"] >= 1
    assert result["brake_comparison"]["deltas_vs_before"]["lap_abs_pct_delta"] > 0.0


def test_fastmcp_server_name() -> None:
    """Verify the FastMCP server is initialized with the required name."""
    assert mcp.name == "iracing-setup-engineer"


def test_garage61_scoped_openapi_endpoints_and_mcp_tools() -> None:
    """Verify the 16 in-scope Garage 61 OpenAPI v1 operations are implemented and out-of-scope endpoints are removed."""
    mock_session = MagicMock()

    def make_json_resp(status_code: int = 200, payload: dict | None = None, text: str = '{"ok": true}') -> MagicMock:
        r = MagicMock()
        r.status_code = status_code
        r.text = text
        r.content = b"\x00\x01\x02\x03"
        r.json.return_value = payload if payload is not None else {"ok": True}
        return r

    mock_session.get.return_value = make_json_resp(200, {"items": []}, "col1,col2\n1,2\n")

    client = Garage61Client(api_key="unit_test_key", session=mock_session)

    with patch("mcp_server.server.Garage61Client", return_value=client):
        # 1. GET /car-groups
        assert server.g61_find_car_groups() == {"items": []}
        # 2. GET /cars
        assert server.g61_find_cars() == {"items": []}
        # 3. GET /events
        assert server.g61_find_events(platform="iracing", car=153, track=498, limit=5) == {"items": []}
        # 4. GET /events/{id}
        assert server.g61_get_event(id="ev_1") == {"items": []}
        # 5. GET /laps
        assert server.g61_find_laps(
            tracks=[498],
            cars=[153, -4],
            drivers=["me"],
            session_types=[1, 3],
            conditions_wind_dir=[1, 2],
            group="driver",
            limit=50,
        ) == {"items": []}
        # 6. GET /laps/{id}
        assert server.g61_get_lap(id="lap_1") == {"items": []}
        # 7. GET /laps/{id}/csv
        assert "col1,col2" in server.g61_get_lap_csv(id="lap_1")
        # 8. GET /laps/{id}/ghost.bin
        ghost = server.g61_get_lap_ghost(id="lap_1")
        assert ghost["lap_id"] == "lap_1"
        assert ghost["size_bytes"] == 4
        # 9. GET /me
        assert server.g61_get_me() == {"items": []}
        # 10. GET /me/accounts
        assert server.g61_get_accounts(rating_history=True) == {"items": []}
        # 11. GET /me/statistics
        assert server.g61_get_statistics(cars=[153], tracks=[498]) == {"items": []}
        # 12. GET /platforms
        assert server.g61_find_platforms() == {"items": []}
        # 13. GET /teams
        assert server.g61_find_teams() == {"items": []}
        # 14. GET /teams/{id}
        assert server.g61_get_team(id="team_1") == {"items": []}
        # 15. GET /teams/{team}/statistics
        assert server.g61_get_team_statistics(team="team_1", cars=[153], tracks=[498]) == {"items": []}
        # 16. GET /tracks
        assert server.g61_find_tracks() == {"items": []}

    # Verify total calls across all 16 in-scope GET endpoints:
    assert mock_session.get.call_count == 16

    # Verify out-of-scope endpoints (analyses, datapacks_subscriptions, team_datapacks_*,
    # team_trainingplans_read, team_members) are removed from both server and client:
    removed_tools = [
        "g61_find_analyses",
        "g61_get_analysis",
        "g61_create_user_data_pack_group",
        "g61_delete_user_data_pack_group",
        "g61_create_user_data_pack",
        "g61_delete_user_data_pack",
        "g61_get_team_data_pack_groups",
        "g61_get_team_data_pack_group",
        "g61_create_data_pack_group_member",
        "g61_delete_data_pack_group_member",
        "g61_delete_data_pack_group_subscriber",
        "g61_get_team_data_packs",
        "g61_get_team_data_pack",
        "g61_update_team_data_pack",
        "g61_create_team_data_pack_content",
        "g61_update_team_data_pack_content",
        "g61_delete_team_data_pack_content",
        "g61_get_team_data_pack_content_ghost_lap_bin",
        "g61_get_team_data_pack_content_lap_csv",
        "g61_move_team_data_pack_content",
        "g61_get_team_data_pack_content_replay_bin",
        "g61_get_team_data_pack_content_setup_sto",
        "g61_delete_data_pack_subscriber",
        "g61_create_team_invite",
        "g61_delete_team_member",
        "g61_get_team_training_plans",
        "g61_get_team_training_plan",
    ]
    for tool_name in removed_tools:
        assert not hasattr(server, tool_name), f"{tool_name} should be removed from server"
        method_name = tool_name.removeprefix("g61_")
        assert not hasattr(client, method_name), f"{method_name} should be removed from Garage61Client"


def test_antigravity_env_setup_files() -> None:
    """Verify Antigravity `.agents/environment.json`, setup script, and skill manifest are valid."""
    import json
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    env_json = repo_root / ".agents" / "environment.json"
    setup_script = repo_root / ".agents" / "scripts" / "setup-mcp-env.sh"
    skill_md = repo_root / ".agents" / "skills" / "iracing-engineer-mcp" / "SKILL.md"

    assert env_json.is_file()
    data = json.loads(env_json.read_text(encoding="utf-8"))
    assert data.get("install") == "bash .agents/scripts/setup-mcp-env.sh"

    assert setup_script.is_file()
    script_text = setup_script.read_text(encoding="utf-8")
    assert "mcp_config.json" in script_text
    assert "iracing-setup-engineer" in script_text

    assert skill_md.is_file()
    skill_text = skill_md.read_text(encoding="utf-8")
    assert skill_text.startswith("---\nname: iracing-engineer-mcp\n")


def test_plain_english_coaching_standards() -> None:
    """Verify persona prompt, SKILL.md, and AGENTS.md enforce plain-English coaching without LaTeX math."""
    from pathlib import Path

    from mcp_server.persona_prompts import RACE_ENGINEER_SYSTEM_PROMPT

    repo_root = Path(__file__).resolve().parent.parent
    skill_text = (repo_root / ".agents" / "skills" / "iracing-engineer-mcp" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    agents_text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")

    assert "$" not in RACE_ENGINEER_SYSTEM_PROMPT
    assert "\\(" not in RACE_ENGINEER_SYSTEM_PROMPT
    assert "\\[" not in RACE_ENGINEER_SYSTEM_PROMPT
    assert "car lengths" in RACE_ENGINEER_SYSTEM_PROMPT.lower()
    assert "plain driver feel" in RACE_ENGINEER_SYSTEM_PROMPT.lower()

    assert "Plain-English Driver-Feel Coaching" in skill_text
    assert "car lengths" in skill_text.lower()
    assert "Coaching Communication Standards" in agents_text
    assert "car lengths" in agents_text.lower()




