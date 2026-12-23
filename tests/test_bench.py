import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from wetware import MEA, Culture, StimulationSafetyError
from wetware.bench import EVOKED_WINDOW_MS, Bench

SCRIPTS = sorted((Path(__file__).parents[1] / "web" / "scripts").glob("*.py"))


def run(bench, ms):
    return [bench.step() for _ in range(round(ms / bench.frame_ms))]


def runs(frames):
    return [r for f in frames for r in f["runs"]]


def test_frame_is_json_and_carries_the_listened_trace():
    b = Bench(Culture(n_neurons=200, seed=1))
    b.listen(27)
    f = json.loads(json.dumps(b.step()))
    assert f["t_ms"] == 100 and f["listen"] == 27
    assert len(f["trace_uv"]) == 1000 and len(f["counts"]) == 64
    with pytest.raises(IndexError):
        b.listen(64)


def test_a_train_is_scored_once_when_it_ends():
    b = Bench(Culture(n_neurons=400, seed=1))
    run(b, 2000)
    r = b.stimulate([27, 28], 12, n_pulses=5, frequency_hz=10)
    frames = run(b, 1000)
    (done,) = runs(frames)
    assert done["id"] == r["run"] and len(done["per_pulse"]) == 5
    assert done["settled"] == pytest.approx(np.mean(done["per_pulse"][2:]), abs=0.01)
    last_pulse_ends = 2000 + 400 + EVOKED_WINDOW_MS[1]
    first = next(f for f in frames if f["runs"])
    assert first["t_ms"] - b.frame_ms < last_pulse_ends <= first["t_ms"]


def test_culture_tires_when_driven_fast():
    b = Bench(Culture(n_neurons=1000, seed=42))
    run(b, 3000)
    settled = {}
    for hz in (1, 10, 80):
        b.stimulate([27, 28], 12, n_pulses=10, frequency_hz=hz)
        (r,) = runs(run(b, 9000 / hz + 200))
        settled[hz] = r["settled"]
        run(b, 4000)
    assert settled[10] < 0.5 * settled[1] and settled[80] < 0.5 * settled[1]


def test_refused_pulse_schedules_nothing_and_is_logged():
    b = Bench(Culture(n_neurons=200, seed=1))
    with pytest.raises(StimulationSafetyError):
        b.stimulate([27], 55)
    assert not b.culture.pending_stimuli and b.events[0]["kind"] == "refused"
    assert "# StimulationSafetyError: amplitude 55" in b.script()


def test_exported_script_replays_the_session():
    b = Bench(Culture(n_neurons=300, seed=5, div=25, mea=MEA(rows=4, cols=4)))
    run(b, 700)
    b.stimulate([5], 12, n_pulses=4, frequency_hz=20)
    run(b, 200)
    b.stimulate([6, 9], 10, n_pulses=1)  # starts while nothing else is pending
    run(b, 300)
    b.age(10)
    run(b, 500)
    b.stimulate([5], 8, n_pulses=3, frequency_hz=5)
    ns: dict = {}
    exec(b.script(), ns)
    replay = ns["culture"]
    run(b, replay.time_ms - b.culture.time_ms)
    assert replay.time_ms == b.culture.time_ms and replay.div == b.culture.div
    np.testing.assert_array_equal(replay.network.w, b.culture.network.w)
    np.testing.assert_array_equal(replay.network.stp_x, b.culture.network.stp_x)


def test_ageing_drops_pending_runs():
    b = Bench(Culture(n_neurons=200, seed=1))
    b.stimulate([27], 10, n_pulses=10, frequency_hz=1)
    b.age(5)
    f = b.step()
    assert f["running"] == 0 and f["stim"] == []


def test_recording_joins_frames(tmp_path):
    b = Bench(Culture(n_neurons=200, seed=1))
    with pytest.raises(ValueError):
        b.recording()
    run(b, 500)
    assert b.recording().duration_ms == 500


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.stem)
def test_site_scripts_run(path, capsys):
    runpy.run_path(str(path), run_name="__main__")
    assert capsys.readouterr().out
