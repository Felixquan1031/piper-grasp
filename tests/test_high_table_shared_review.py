"""Static sweeps are shared only for this SSH request. No hardware or GPU."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/piper_samples"))
import bottle_high_table_geometry as geo
import high_table_gpu as link


@pytest.fixture
def reviewed(monkeypatch):
    calls = []
    p = [np.full(6, i, dtype=float).tolist() for i in range(6)]
    wps = [
        {"name": "pregrasp", "trajectory_deg": p[:3], "joint_deg": p[2]},
        {"name": "grasp", "trajectory_deg": p[2:5], "joint_deg": p[4]},
    ]
    proposal = {"generator": "graspgenx", "model_index": 3}
    plan = {
        "motion_planner": {"backend": "curobo"},
        "grasp_proposal": proposal,
        "initial_deg": p[0],
        "prepare_required": False,
        "placement": {"automatic_release": False, "transition_deg": geo.VIEW.tolist()},
        "pregrasp_deg": p[2],
        "grasp_deg": p[4],
        "lift_deg": p[5],
        "approach_route": {"profile": "curobo", "waypoints": wps},
    }

    def segment(phase, a, b, *, via=None, empty_opening, cancel, omit_shared_end=False):
        calls.append((phase, float(a[0]), float(b[0]), empty_opening, via is not None))
        return {
            "phase": phase,
            "samples": 3 if via is None else 8,
            "min_mesh_over_table_mm": 7.0,
        }

    def loaded(q, cancel):
        calls.append("loaded")
        return {"start_deg": q.tolist(), "lift_deg": p[5]}, [
            {"phase": k, "samples": 5} for k in ("close", "lift", "return")
        ]

    def scene(g, c, rows):
        return SimpleNamespace(
            g=g,
            c=c,
            outward_pregrasp=False,
            camera_requirement=0.005,
            table=SimpleNamespace(front=-0.3, n=np.eye(3), d=np.zeros(3)),
            segment=segment,
            loaded=loaded,
        )

    monkeypatch.setattr(link, "Check", scene)
    monkeypatch.setattr(
        link,
        "fixed_transfer_route",
        lambda *a: {
            "waypoints": [{}],
            "target_deg": geo.VIEW,
            "automatic_home": False,
            "automatic_release": False,
            "automatic_retreat": False,
        },
    )
    monkeypatch.setattr(link, "fixed_placement", lambda c: plan["placement"])
    config = {"actual_max_opening_m": 0.070, "planning_object_margin_m": 0.004}
    geometry = {"table": {"height": 0.16}, "near_planes": [], "radius_m": 0.030}

    def capture(near):
        args = [
            plan,
            {"joint_deg": p[0]},
            geometry,
            [geometry],
            config,
            near,
            lambda: None,
        ]
        tails = {}
        _, checks = link.validate(*args, export_tails=tails)
        assert any(isinstance(x, tuple) and x[-1] for x in calls)
        assert ("loaded" in calls) == near
        digest = link.review_digest(
            "fresh", plan, geometry, [geometry], near, checks, tails
        )
        receipt = {
            "proposal": proposal,
            "checks": checks,
            "tails": tails,
            "review_sha256": digest,
        }
        calls.clear()
        return args, json.loads(json.dumps(receipt)), calls

    return capture


@pytest.mark.parametrize("near", [False, True])
def test_share_interior_and_recheck_measured_start(reviewed, near):
    args, receipt, calls = reviewed(near)
    scene, reports = link.validate(
        *args, workstation=receipt, nonce="fresh", for_execution=True
    )
    assert "loaded" not in calls and all(not c[-1] for c in calls)
    assert len(calls) == (8 if near else 4)
    assert [r["phase"] for r in reports] == [r["phase"] for r in receipt["checks"]]
    assert reports[0]["reused_samples"] == 8
    calls.clear()
    wp = args[0]["approach_route"]["waypoints"][0]
    updated = np.full(6, 0.1)
    path, _ = link.recheck(scene, wp, updated, lambda: None)
    np.testing.assert_array_equal(path[0], updated)
    assert len(calls) == 2 and all(c[1:3] == (0.1, 1.0) for c in calls)
    with pytest.raises(RuntimeError):
        link.recheck(scene, wp, updated, lambda: None)


@pytest.mark.parametrize(
    "change", ["id", "middle", "width", "scene", "lift", "report", "tail", "key"]
)
def test_mismatch_rejected_before_approval(reviewed, change):
    args, receipt, calls = reviewed(True)
    if change == "middle":
        args[0]["approach_route"]["waypoints"][0]["trajectory_deg"][1][1] += 0.001
    if change == "width":
        args[2]["approach_min_opening_m"] = 0.068
    if change == "scene":
        args[2]["table"]["height"] += 0.01
    if change == "lift":
        args[0]["lift_route"]["lift_deg"][0] += 0.02
    if change == "report":
        receipt["checks"].pop()
    if change == "tail":
        receipt["tails"]["pregrasp"].pop()
    if change == "key":
        receipt.pop("review_sha256")
    with pytest.raises(RuntimeError):
        link.validate(
            *args,
            workstation=receipt,
            nonce="old" if change == "id" else "fresh",
            for_execution=True,
        )
    assert not calls


def test_missing_return_is_rejected_even_with_matching_digest(reviewed):
    args, receipt, _ = reviewed(True)
    receipt["checks"].pop()
    receipt["review_sha256"] = link.review_digest(
        "fresh", args[0], args[2], args[3], True, receipt["checks"], receipt["tails"]
    )
    with pytest.raises(RuntimeError, match="验收范围"):
        link.validate(*args, workstation=receipt, nonce="fresh", for_execution=True)


@pytest.fixture
def measured(monkeypatch):
    scene = object.__new__(geo.Check)
    scene.g = {"radius_m": 0.026}
    scene.c = {"actual_max_opening_m": 0.07, "gpu_high_table_socket": "stub"}
    scene.measured_sweep = link.measured_sweep
    monkeypatch.setattr(link, "sweep_settings", lambda scene: {})
    monkeypatch.setattr(link, "signature", dict)
    return scene


@pytest.mark.parametrize(
    "failure", [ConnectionError, link.LinkClosed, FileNotFoundError]
)
def test_offline_sweeps_recompute_all_samples_locally(measured, monkeypatch, failure):
    def unavailable(*args):
        raise failure("disconnected")

    monkeypatch.setattr(link, "request", unavailable)
    measured.check_samples = lambda phase, samples, attachment, cancel: samples
    goal = np.ones(6) * 11.34
    goal[2] *= -1
    for phase in ("lift", "return"):
        rows = measured.segment(phase, np.zeros(6), goal, np.eye(4))
        np.testing.assert_array_equal(
            [x[0] for x in rows], geo.bp.segment(np.zeros(6), goal, spacing=0.25)
        )
        assert all(width == 0.052 for _, width in rows)
        assert measured.measured_sweep is None


@pytest.mark.parametrize(
    "error", ["reject", "cancel", "nonce", "samples", "phase", "digest"]
)
def test_rejected_or_mismatched_sweep_never_replaced(measured, monkeypatch, error):
    def fail(*args):
        pytest.fail("unexpected fallback")

    measured.check_samples = fail

    def reply(path, data, check):
        if error == "cancel":
            check()
        if error == "reject":
            raise link.PlanRejected("collision")
        if error == "digest":
            raise RuntimeError("wrong digest")
        return {
            "id": "old" if error == "nonce" else "new",
            "stage": "sweep",
            "audit": {
                "phase": "lift" if error == "phase" else "close",
                "samples": 1 if error == "samples" else 3,
            },
        }

    monkeypatch.setattr(link, "request", reply)
    monkeypatch.setattr(link.secrets, "token_hex", lambda n: "new")
    calls = []

    def cancel():
        if calls and error == "cancel":
            raise RuntimeError("stop")
        calls.append(1)

    with pytest.raises(RuntimeError):
        measured.segment(
            "close",
            np.zeros(6),
            np.zeros(6),
            openings=[0.07, 0.06, 0.055],
            cancel=cancel,
        )
    assert measured.measured_sweep is not None


def test_measured_request_preserves_actual_positions(measured, monkeypatch):
    import io

    q = np.array([0.0, 1.0, -2.0, 3.0, 4.0, 5.0])
    end = q + np.arange(6) * 0.127
    attachment = np.eye(4)
    attachment[0, 3] = 0.099

    def reply(path, data, check):
        with np.load(io.BytesIO(data), allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            np.testing.assert_array_equal(
                f["joint_deg"], geo.bp.segment(q, end, spacing=0.25)
            )
            np.testing.assert_array_equal(f["attachment"], attachment)
            np.testing.assert_array_equal(
                f["widths"], np.full(len(f["joint_deg"]), 0.052)
            )
            return {
                "id": meta["nonce"],
                "stage": "sweep",
                "audit": {"phase": "return", "samples": len(f["joint_deg"])},
            }

    monkeypatch.setattr(link, "request", reply)
    assert measured.segment("return", q, end, attachment)["evaluator"] == "workstation"
