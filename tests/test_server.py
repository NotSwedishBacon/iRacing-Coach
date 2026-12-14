"""Unit tests for the FastMCP server (`mcp_server/server.py`), RAG store (`rag/vector_store.py`), and Garage61 client (`telemetry/g61_client.py`)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd

from mcp_server import server
from mcp_server.server import analyze_last_session, mcp, query_setup_guide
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
    """Verify Garage61Client calls `/me/laps`, falls back from team laps to public laps, and parses CSV."""
    mock_session = MagicMock()

    # 1. /me/laps response
    resp_me = MagicMock()
    resp_me.json.return_value = {"items": [{"id": "my_lap_1", "car": "gt3", "track": "spa"}]}

    # 2. /laps?team=... empty response -> triggers fallback to public clean lap
    resp_team = MagicMock()
    resp_team.ok = True
    resp_team.json.return_value = {"items": []}

    # 3. /laps?clean=true public response
    resp_pub = MagicMock()
    resp_pub.json.return_value = {"items": [{"id": "pub_lap_fast", "lap_time": 136.4}]}

    # 4. /laps/{id}/csv response
    resp_csv = MagicMock()
    resp_csv.text = "LapDist,Speed,Brake,Throttle,SteeringWheelAngle,LatAccel,LongAccel\n0,50,0,100,0,0,0\n10,52,0,100,0.1,4.9,1.0\n"

    mock_session.get.side_effect = [resp_me, resp_team, resp_pub, resp_csv]

    client = Garage61Client(api_key="test_token_123", session=mock_session)
    my_lap = client.get_my_latest_lap(car_slug="gt3", track_slug="spa")
    assert my_lap["id"] == "my_lap_1"

    comp_lap = client.get_fastest_comparison_lap(car_slug="gt3", track_slug="spa", team_id="team_42")
    assert comp_lap["id"] == "pub_lap_fast"

    df = client.download_lap_csv("pub_lap_fast")
    assert "distance_m" in df.columns
    assert "steering_deg" in df.columns
    assert df["throttle"].max() <= 1.0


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
    assert "Zero Algebra" in skill_text


def test_a_vs_b_coaching_persona_and_no_algebra_translations() -> None:
    """Verify coaching prompt and diagnostics show concrete 'You vs. Benchmark' numbers with zero algebra or workings-out."""
    from mcp_server.persona_prompts import (
        RACE_ENGINEER_SYSTEM_PROMPT,
        format_coaching_brief,
        translate_flaw_to_plain_english,
    )

    assert "ZERO ALGEBRA" in RACE_ENGINEER_SYSTEM_PROMPT
    assert "You vs. Benchmark" in RACE_ENGINEER_SYSTEM_PROMPT
    assert "FORBIDDEN" in RACE_ENGINEER_SYSTEM_PROMPT

    turn_2_corner = {
        "corner_number": 2,
        "corner_name": "Turn 2",
        "user_v_min": 28.7222,  # 103.4 km/h
        "ref_v_min": 30.5278,   # 109.9 km/h
        "user_v_exit": 40.0,    # 144.0 km/h
        "ref_v_exit": 42.5,     # 153.0 km/h
        "full_throttle_offset_m": 14.0,
        "user_min_gear": 2,
        "ref_min_gear": 3,
    }

    sample_flaws = [
        {"code": "g_sum_sag", "corner_number": 2, "corner_name": "Turn 2", "metric_value": 0.84, "reference_value": 1.25},
        {"code": "steering_scrub", "corner_number": 2, "corner_name": "Turn 2", "metric_value": 15.4, "reference_value": 0.0},
        {"code": "excessive_abs_intervention", "corner_number": 2, "corner_name": "Turn 2", "metric_value": 78.0, "reference_value": 38.0},
        {"code": "missing_trail_brake_overlap", "corner_number": 2, "corner_name": "Turn 2", "metric_value": 3.2, "reference_value": 20.0},
        {"code": "overslow_exit_compromise", "corner_number": 2, "corner_name": "Turn 2", "metric_value": -2.5, "reference_value": 0.0},
    ]

    for flaw in sample_flaws:
        tip = translate_flaw_to_plain_english(flaw, corner=turn_2_corner)
        lowered = tip.lower()
        assert "v_min" not in lowered
        assert "sqrt" not in lowered
        assert "a_x" not in lowered
        assert "g*m" not in lowered
        assert "threshold" not in lowered

    # Verify concrete A-vs-B telemetry numbers are preserved
    g_tip = translate_flaw_to_plain_english(sample_flaws[0], corner=turn_2_corner)
    assert "0.84G vs. 1.25G" in g_tip

    scrub_tip = translate_flaw_to_plain_english(sample_flaws[1], corner=turn_2_corner)
    assert "+15.4°" in scrub_tip
    assert "103.4 km/h vs. 109.9 km/h" in scrub_tip
    assert "-6.5 km/h" in scrub_tip

    abs_tip = translate_flaw_to_plain_english(sample_flaws[2], corner=turn_2_corner)
    assert "78m vs. 38m" in abs_tip

    brief = format_coaching_brief(
        {
            "allow_setup_adjustments": False,
            "flaws": sample_flaws,
            "corners": [turn_2_corner],
            "top_time_loss_corners": [
                {
                    "corner_name": "Turn 2",
                    "combined_time_loss_s": 0.231,
                    "time_loss_entry_s": 0.000,
                    "time_loss_mid_s": 0.102,
                    "time_loss_exit_s": 0.129,
                    "time_loss_straight_s": 0.000,
                }
            ],
        }
    )
    assert "HOLD SETUP CHANGES" in brief
    assert "+0.231s total" in brief
    assert "Mid-corner +0.102s" in brief
    assert "Exit +0.129s" in brief
    assert "103.4 km/h vs. 109.9 km/h" in brief
    assert "| Metric | Your Lap | Benchmark | Difference |" in brief
    assert "v_min" not in brief.lower()
    assert "g*m" not in brief.lower()


def test_markdown_comparison_tables_and_lap_overview() -> None:
    """Verify per-corner You-vs-Benchmark tables and multi-corner overview tables format cleanly with zero algebra."""
    from mcp_server.persona_prompts import (
        build_comparison_tables,
        format_corner_comparison_table,
        format_lap_overview_table,
    )

    corner_1 = {
        "corner_number": 1,
        "corner_name": "Turn 1",
        "time_loss_total_s": 0.273,
        "time_loss_entry_s": 0.042,
        "time_loss_mid_s": 0.102,
        "time_loss_exit_s": 0.129,
        "time_loss_straight_s": 0.065,
        "user_brake_onset_s_m": 53.0,
        "ref_brake_onset_s_m": 60.0,
        "brake_point_offset_m": -7.0,
        "user_peak_brake_pct": 88.0,
        "ref_peak_brake_pct": 92.0,
        "user_brake_rise_time_s": 0.14,
        "ref_brake_rise_time_s": 0.08,
        "user_trail_off_gradient_pct_per_m": 18.5,
        "ref_trail_off_gradient_pct_per_m": 2.1,
        "trail_off_warning": True,
        "user_trail_brake_overlap_gs_m": 4.8,
        "ref_trail_brake_overlap_gs_m": 20.0,
        "user_coasting_distance_m": 14.0,
        "ref_coasting_distance_m": 2.0,
        "user_min_g_sum_transition": 0.76,
        "ref_min_g_sum_transition": 1.46,
        "g_sum_sag": True,
        "user_grip_utilization_pct": 74.0,
        "ref_grip_utilization_pct": 91.0,
        "user_v_min": 17.5,       # 63.0 km/h
        "ref_v_min": 16.6389,     # 59.9 km/h
        "user_apex_s_m": 134.0,
        "ref_apex_s_m": 150.0,
        "delta_s_apex_m": -16.0,
        "user_v_exit": 25.25,     # 90.9 km/h
        "ref_v_exit": 25.9722,    # 93.5 km/h
        "user_full_throttle_s_m": 234.0,
        "ref_full_throttle_s_m": 220.0,
        "full_throttle_offset_m": 14.0,
        "user_mean_abs_steering_deg": 41.9,
        "ref_mean_abs_steering_deg": 30.0,
        "steering_scrub_delta_deg": 11.9,
        "user_throttle_hesitation_pct": 15.0,
        "ref_throttle_hesitation_pct": 1.0,
        "user_min_gear": 2,
        "ref_min_gear": 3,
    }
    corner_2 = {
        "corner_number": 2,
        "corner_name": "Turn 2",
        "time_loss_total_s": 0.050,
        "time_loss_entry_s": 0.010,
        "time_loss_mid_s": 0.020,
        "time_loss_exit_s": 0.020,
        "time_loss_straight_s": 0.010,
        "user_v_min": 30.0,
        "ref_v_min": 30.5,
        "user_v_exit": 40.0,
        "ref_v_exit": 40.5,
    }

    table_md = format_corner_comparison_table(corner_1)
    assert "| Metric | Your Lap | Benchmark | Difference |" in table_md
    assert "7m earlier" in table_md
    assert "0.76G" in table_md and "1.46G" in table_md
    assert "63.0 km/h" in table_md and "59.9 km/h" in table_md
    assert "16m earlier" in table_md
    assert "90.9 km/h" in table_md and "93.5 km/h" in table_md
    assert "+11.9° more lock" in table_md
    assert "15%" in table_md and "1%" in table_md
    assert "2nd" in table_md and "3rd" in table_md
    assert "g*m" not in table_md.lower()
    assert "v_min" not in table_md.lower()

    overview_md = format_lap_overview_table([corner_2, corner_1])
    assert "| Corner | Entry | Mid-Corner | Exit | Next Straight | Total Delta |" in overview_md
    # Turn 1 lost more time so it should be sorted above Turn 2
    assert overview_md.index("**Turn 1**") < overview_md.index("**Turn 2**")

    tables = build_comparison_tables({"corners": [corner_1, corner_2], "top_time_loss_corners": []})
    assert tables["lap_overview_markdown"]
    assert "Turn 1" in tables["corner_tables_markdown"]
    assert "Turn 2" in tables["corner_tables_markdown"]


def test_visualizer_extracts_all_20_overlay_graphs_and_renders_svg_and_html(tmp_path) -> None:
    """Verify full-channel trace extraction (all 20 graph types), SVG rendering, and interactive HTML dashboard."""
    import numpy as np

    from telemetry.signal_math import align_laps_spatially
    from telemetry.visualizer import (
        GRAPH_CATALOG,
        extract_overlay_traces,
        render_multi_panel_svg,
        render_telemetry_dashboard_html,
    )

    ref = make_reference_corner_lap()
    user = make_reference_corner_lap()
    s = ref["distance_m"]

    # Add ALL optional channels (gear, rpm, abs_active, yaw_rate, clutch, GPS Lat/Lon)
    for lap, offset in ((ref, 0.0), (user, 0.00003)):
        lap["gear"] = np.where(s < 80, 4.0, np.where(s < 190, 2.0, 3.0))
        lap["rpm"] = 5500.0 + 1800.0 * np.sin(s / 80.0)
        lap["abs_active"] = ((s >= 65.0) & (s <= 95.0)).astype(float)
        lap["yaw_rate_rad_s"] = 0.4 * np.exp(-0.5 * np.square((s - 145.0) / 35.0))
        lap["clutch"] = np.where((s >= 75.0) & (s <= 82.0), 0.5, 0.0)
        lap["gps_lat"] = 50.437 + (s / 111320.0) * 0.8 + offset
        lap["gps_lon"] = 5.971 + (np.sin(s / 120.0) * 40.0) / (111320.0 * np.cos(np.radians(50.437)))

    # Modify user speed/brake slightly to create realistic delta
    user["speed"] = user["speed"] - 1.5 * np.exp(-0.5 * np.square((s - 150.0) / 40.0))

    u_aligned, r_aligned = align_laps_spatially(user, ref, step_m=1.0)
    traces = extract_overlay_traces(
        user_aligned=u_aligned,
        ref_aligned=r_aligned,
        start_m=0.0,
        end_m=300.0,
        corner_name="Turn 1",
        corner_number=1,
        max_points=100,
    )

    avail_keys = {g["key"] for g in traces["available_graphs"]}
    expected_all_keys = {g["key"] for g in GRAPH_CATALOG}
    assert avail_keys == expected_all_keys
    assert traces["sample_count"] == 100
    assert len(traces["distance_m"]) == 100
    assert len(traces["series"]["time_delta_s"]) == 100
    assert len(traces["series"]["user_line_x_m"]) == 100
    assert "user_abs_ranges_m" in traces["zones"]

    svg = render_multi_panel_svg(traces)
    assert svg.startswith("<svg")
    assert "Turn 1 — Your Lap vs. Benchmark" in svg
    assert "Friction Circle (G-G Diagram)" in svg
    assert svg.endswith("</svg>")

    html_doc = render_telemetry_dashboard_html(
        {
            "car": "Porsche 992 GT3 R",
            "track": "Spa",
            "user_lap_id": "lap_u",
            "reference_lap_id": "lap_r",
            "corners_traces": [traces],
        }
    )
    assert "<!DOCTYPE html>" in html_doc
    assert "tailwindcss.min.js" in html_doc
    assert "Friction Circle (G-G Diagram)" in html_doc
    assert "2D Racing Line Overlay (GPS)" in html_doc
    assert "themechange" in html_doc


def test_get_telemetry_overlay_mcp_tool_and_analyze_last_session_traces(tmp_path) -> None:
    """Verify `analyze_last_session` returns tables + traces and `get_telemetry_overlay` works end-to-end."""
    ref_dict = make_reference_corner_lap()
    user_dict = make_reference_corner_lap()
    user_dict["speed"] = user_dict["speed"] - 1.0

    mock_client = MagicMock(spec=Garage61Client)
    mock_client.get_my_latest_lap.return_value = {
        "id": "lap_u_overlay",
        "car_slug": "porsche-992-gt3-r",
        "track_slug": "unmapped-test-track",
    }
    mock_client.get_fastest_comparison_lap.return_value = {"id": "lap_r_overlay"}
    mock_client.download_lap_csv.side_effect = [
        pd.DataFrame(user_dict),
        pd.DataFrame(ref_dict),
        pd.DataFrame(user_dict),
        pd.DataFrame(ref_dict),
    ]

    out_html = tmp_path / "overlay.html"
    with patch("mcp_server.server.Garage61Client", return_value=mock_client):
        session_res = analyze_last_session(
            car="porsche-992-gt3-r",
            track="unmapped-test-track",
            specific_corner=1,
        )
        overlay_res = server.get_telemetry_overlay(
            car="porsche-992-gt3-r",
            track="unmapped-test-track",
            specific_corner=1,
            user_lap_id="lap_u_overlay",
            reference_lap_id="lap_r_overlay",
            include_svg=True,
            include_html=True,
            output_html_path=str(out_html),
        )

    assert "comparison_tables" in session_res
    assert session_res["focus_corner_traces"] is not None
    assert "brake" in session_res["available_graph_channels"]
    assert "steering" in session_res["available_graph_channels"]
    assert "friction_circle" in session_res["available_graph_channels"]
    assert "| Metric | Your Lap | Benchmark | Difference |" in session_res["coaching_diagnostics"]

    assert overlay_res["user_lap_id"] == "lap_u_overlay"
    assert overlay_res["reference_lap_id"] == "lap_r_overlay"
    assert len(overlay_res["corners_traces"]) == 1
    assert overlay_res["svg_markup"].startswith("<svg")
    assert "<!DOCTYPE html>" in overlay_res["dashboard_html"]
    assert out_html.is_file()
    assert "tailwindcss.min.js" in out_html.read_text(encoding="utf-8")


def test_get_telemetry_overlay_targets_only_problem_section_never_whole_lap() -> None:
    """Verify multi-corner laps graph ONLY the highlighted problem corner/section, never the whole lap."""
    import numpy as np

    s = np.linspace(0.0, 2600.0, 2601)
    t = s / 45.0
    speed = np.full_like(s, 55.0)
    # Corner 1 around 295m (La Source), Corner 2 around 980m (Eau Rouge), Corner 3 around 2080m (Les Combes)
    speed -= 25.0 * np.exp(-0.5 * np.square((s - 295.0) / 40.0))
    speed -= 12.0 * np.exp(-0.5 * np.square((s - 980.0) / 50.0))
    speed -= 20.0 * np.exp(-0.5 * np.square((s - 2080.0) / 45.0))

    def make_spa_lap(slow_c3: bool = False) -> pd.DataFrame:
        v = speed.copy()
        b = np.zeros_like(s)
        b[(s >= 190.0) & (s <= 295.0)] = 0.85
        b[(s >= 1990.0) & (s <= 2080.0)] = 0.80
        th = np.ones_like(s)
        th[(s >= 190.0) & (s <= 310.0)] = 0.0
        th[(s >= 1990.0) & (s <= 2100.0)] = 0.0
        st = 25.0 * np.exp(-0.5 * np.square((s - 295.0) / 35.0)) + 20.0 * np.exp(-0.5 * np.square((s - 2080.0) / 35.0))
        ay = 1.4 * np.exp(-0.5 * np.square((s - 295.0) / 40.0)) + 1.3 * np.exp(-0.5 * np.square((s - 2080.0) / 40.0))
        ax = -1.2 * b + 0.35 * th
        if slow_c3:
            # Inject major coasting & speed loss specifically at Les Combes (2010..2080m)
            v -= 6.0 * np.exp(-0.5 * np.square((s - 2080.0) / 50.0))
            b[(s >= 2010.0) & (s <= 2080.0)] = 0.0
            th[(s >= 2010.0) & (s <= 2080.0)] = 0.0
        return pd.DataFrame(
            {
                "distance_m": s,
                "time_s": t,
                "speed": v,
                "brake": b,
                "throttle": th,
                "steering_deg": st,
                "lat_accel_g": ay,
                "lon_accel_g": ax,
            }
        )

    user_df = make_spa_lap(slow_c3=True)
    ref_df = make_spa_lap(slow_c3=False)

    mock_client = MagicMock(spec=Garage61Client)
    mock_client.download_lap_csv.side_effect = [user_df, ref_df, user_df, ref_df]

    with patch("mcp_server.server.Garage61Client", return_value=mock_client):
        # Default call without specific_corner -> targets ONLY the single highlighted problem corner
        res_auto = server.get_telemetry_overlay(
            car="gt3",
            track="spa",
            user_lap_id="u_spa",
            reference_lap_id="r_spa",
        )
        # Custom [start_m, end_m] section call -> targets ONLY that exact distance window
        res_section = server.get_telemetry_overlay(
            car="gt3",
            track="spa",
            start_m=1980.0,
            end_m=2170.0,
            user_lap_id="u_spa",
            reference_lap_id="r_spa",
        )

    assert len(res_auto["corners_traces"]) == 1
    assert res_auto["corners_traces"][0]["corner_name"] != "Full Lap Overview"
    assert res_auto["corners_traces"][0]["end_m"] < 2600.0
    assert "Les Combes" in res_auto["corners_traces"][0]["corner_name"]

    assert len(res_section["corners_traces"]) == 1
    assert res_section["corners_traces"][0]["start_m"] == 1980.0
    assert res_section["corners_traces"][0]["end_m"] == 2170.0








