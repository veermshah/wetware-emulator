"""A culture on a bench: step it, poke it, and measure what it did.

:class:`Bench` is the engine behind both live front ends. ``wetware dashboard``
drives it from a web server; the public site drives the same class inside the
browser with Pyodide. It has no web dependencies and speaks plain dicts.

It adds three things to a bare :class:`~wetware.Culture`:

* frames: short consecutive recordings, with the voltage trace of the one
  electrode you are listening to;
* runs: every pulse train is scored when it finishes (spikes evoked per pulse,
  above the spontaneous baseline);
* a log: everything you did, exported as a Python script or an HDF5 recording.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .analysis import detect_bursts, evoked_response
from .culture import Culture
from .recording import SpikeTrains
from .stimulation import PulseTrain, StimulationSafetyError, biphasic_pulse

#: Window after each pulse in which spikes count as evoked (ms). It starts
#: where blanking ends and fits between pulses at 80 Hz.
EVOKED_WINDOW_MS = (3.0, 12.0)
#: Frames kept for baseline, burst detection and export (ms).
HISTORY_MS = 120_000.0


@dataclass
class _Run:
    id: int
    t_ms: float
    electrodes: list[int]
    amplitude_ua: float
    phase_us: float
    n_pulses: int
    frequency_hz: float
    baseline: float

    @property
    def end_ms(self) -> float:
        gap = 1000.0 / self.frequency_hz
        return self.t_ms + (self.n_pulses - 1) * gap + EVOKED_WINDOW_MS[1]


class Bench:
    """Advance a culture frame by frame, stimulate it and score the response.

    Args:
        culture: The culture to run; a 1000-neuron one if omitted.
        frame_ms: Simulated length of one frame.
        max_spikes: Spikes sent per frame; more are thinned at random.
    """

    def __init__(
        self, culture: Culture | None = None, frame_ms: float = 100.0, max_spikes: int = 3000
    ) -> None:
        self.culture = culture if culture is not None else Culture(n_neurons=1000, seed=0)
        self.frame_ms = frame_ms
        self.max_spikes = max_spikes
        self.listen_electrode = 0
        self.events: list[dict[str, Any]] = []
        self._start_ms = self.culture.time_ms
        self.start_div = self.culture.div
        self._history: deque[SpikeTrains] = deque()
        self._runs: list[_Run] = []
        self._n_runs = 0

    # ------------------------------------------------------------------ frames
    def step(self) -> dict[str, Any]:
        """Run one frame and describe it as a JSON-friendly dict."""
        c = self.culture
        rec = c.record(self.frame_ms, raw=True)
        assert rec.voltage_uv is not None
        trace = rec.voltage_uv[self.listen_electrode]
        rec.voltage_uv = None
        self._history.append(rec)
        while c.time_ms - self._history[0].t_start_ms > HISTORY_MS and len(self._history) > 1:
            self._history.popleft()

        t, e = rec.all_spikes()
        if t.size > self.max_spikes:
            keep = np.sort(np.random.default_rng(0).choice(t.size, self.max_spikes, False))
            t, e = t[keep], e[keep]
        counts = rec.counts
        return {
            "type": "frame",
            "t_ms": c.time_ms,
            "frame_ms": self.frame_ms,
            "grid": list(rec.grid_shape),
            "counts": counts.tolist(),
            "rate_hz": float(counts.sum() / (self.frame_ms / 1000.0)),
            "spikes": np.column_stack([np.round(t, 2), e]).tolist() if t.size else [],
            "stim": [
                [float(s), list(el)]
                for s, el in zip(rec.stim.times_ms, rec.stim.electrodes, strict=True)
            ],
            "dead": rec.dead_electrodes,
            "bursting": self._bursting(),
            "health": c.health.to_dict(),
            "listen": self.listen_electrode,
            "trace_uv": np.round(trace).astype(int).tolist(),
            "runs": self._finished_runs(),
            "running": len(self._runs),
        }

    def _recent(self, duration_ms: float) -> SpikeTrains:
        n = max(1, int(np.ceil(duration_ms / self.frame_ms)))
        return SpikeTrains.concatenate(list(self._history)[-n:])

    def _bursting(self) -> bool:
        """Is a network burst under way at the end of the newest frame?"""
        now = self.culture.time_ms
        bursts = detect_bursts(self._recent(2000.0))
        return bool(bursts) and bursts[-1].stop_ms >= now - self.frame_ms

    # ------------------------------------------------------------- stimulation
    def baseline(self) -> float:
        """Spikes expected in the evoked window by chance (array-wide).

        Uses recorded frames more than 200 ms after any pulse, and skips the
        first second of a new culture, when every cell starts in step.
        """
        spikes = 0
        ms = 0.0
        last_pulse = self._start_ms + 800.0
        for rec in self._history:
            if len(rec.stim):
                last_pulse = float(rec.stim.times_ms[-1])
            elif rec.t_start_ms - last_pulse > 200.0:
                spikes += int(rec.counts.sum())
                ms += rec.duration_ms
        width = EVOKED_WINDOW_MS[1] - EVOKED_WINDOW_MS[0]
        return spikes / ms * width if ms else 0.0

    def stimulate(
        self,
        electrodes: list[int],
        amplitude_ua: float = 10.0,
        n_pulses: int = 1,
        frequency_hz: float = 10.0,
        phase_us: float = 200.0,
    ) -> dict[str, Any]:
        """Schedule a pulse or train and start scoring it.

        Raises:
            StimulationSafetyError: The request breaks a limit. Nothing is
                scheduled, and the refusal is kept in the log.
        """
        pulse = biphasic_pulse(amplitude_ua, phase_us)
        wave = PulseTrain(pulse, n_pulses, frequency_hz) if n_pulses > 1 else pulse
        detail: dict[str, Any] = {
            "electrodes": sorted({int(e) for e in electrodes}),
            "amplitude_ua": amplitude_ua,
            "phase_us": phase_us,
            "n_pulses": n_pulses,
            "frequency_hz": frequency_hz,
        }
        t = self.culture.time_ms
        try:
            scheduled = self.culture.stimulate(electrodes, wave)
        except StimulationSafetyError as err:
            self.events.append({"t_ms": t, "kind": "refused", "detail": detail, "error": str(err)})
            raise
        self._n_runs += 1
        self._runs.append(
            _Run(
                self._n_runs,
                t,
                detail["electrodes"],
                amplitude_ua,
                phase_us,
                n_pulses,
                frequency_hz,
                self.baseline(),
            )
        )
        event = {"t_ms": t, "kind": "stim", "detail": detail}
        self.events.append(event)
        return {"scheduled": len(scheduled), "run": self._n_runs, **event}

    def _finished_runs(self) -> list[dict[str, Any]]:
        now = self.culture.time_ms
        done = [r for r in self._runs if r.end_ms <= now]
        if not done:
            return []
        self._runs = [r for r in self._runs if r.end_ms > now]
        out = []
        for r in done:
            rec = self._recent(now - r.t_ms + self.frame_ms)
            onsets = r.t_ms + np.arange(r.n_pulses) * (1000.0 / r.frequency_hz)
            per_pulse = evoked_response(rec, onsets, EVOKED_WINDOW_MS) - r.baseline
            settled = per_pulse[r.n_pulses // 2 :]
            out.append(
                {
                    "id": r.id,
                    "t_ms": r.t_ms,
                    "electrodes": r.electrodes,
                    "amplitude_ua": r.amplitude_ua,
                    "n_pulses": r.n_pulses,
                    "frequency_hz": r.frequency_hz,
                    "baseline": round(r.baseline, 2),
                    "per_pulse": np.round(per_pulse, 2).tolist(),
                    "first": round(float(per_pulse[0]), 2),
                    "settled": round(float(settled.mean()), 2),
                }
            )
        return out

    # ------------------------------------------------------------------- state
    def listen(self, electrode: int) -> int:
        """Choose the electrode whose voltage trace is included in frames."""
        self.culture.mea.grid_position(electrode)  # raises IndexError if out of range
        self.listen_electrode = int(electrode)
        return self.listen_electrode

    def age(self, days: float) -> dict[str, Any]:
        """Age the culture; pending pulses and unfinished runs are dropped."""
        t = self.culture.time_ms
        health = self.culture.age(days).to_dict()
        self._runs.clear()
        self._history.clear()  # the old baseline no longer applies
        self.events.append({"t_ms": t, "kind": "age", "detail": {"days": days}})
        return health

    # ------------------------------------------------------------------ export
    def recording(self) -> SpikeTrains:
        """Everything recorded since the last ageing step, up to two minutes."""
        if not self._history:
            raise ValueError("nothing recorded yet")
        return SpikeTrains.concatenate(list(self._history))

    def script(self) -> str:
        """The session so far as a Python script.

        Neural noise does not depend on how a simulation is split into calls,
        so replaying the script gives the same cells firing the same spikes.
        Only the electrodes' recording noise differs.
        """
        c = self.culture
        if self._start_ms:
            raise ValueError("this bench was given a culture that had already run")
        div = "" if self.start_div == 21 else f", div={self.start_div:g}"
        model = "" if c.model.name == "izhikevich" else f', neuron_model="{c.model.name}"'
        lines = [
            "from wetware import Culture, pulse_train",
            "from wetware.analysis import evoked_response",
            "",
            f"culture = Culture(n_neurons={c.n_neurons}, seed={c.seed}{div}{model})",
        ]
        if (c.mea.rows, c.mea.cols, c.mea.pitch_um) != (8, 8, 200.0):
            lines[0] = "from wetware import MEA, Culture, pulse_train"
            lines[3] = lines[3][:-1] + (
                f", mea=MEA(rows={c.mea.rows}, cols={c.mea.cols}, pitch_um={c.mea.pitch_um:g}))"
            )
        t = 0.0
        for ev in self.events:
            d = ev["detail"]
            if ev["t_ms"] > t:
                lines.append(f"culture.advance({ev['t_ms'] - t:g})")
                t = ev["t_ms"]
            if ev["kind"] == "age":
                lines += ["", f"culture.age(days={d['days']:g})"]
                continue
            call = (
                f"culture.stimulate({d['electrodes']}, pulse_train({d['amplitude_ua']:g}, "
                f"n_pulses={d['n_pulses']}, frequency_hz={d['frequency_hz']:g}))"
            )
            if ev["kind"] == "refused":
                lines += ["", f"# {call}", f"# StimulationSafetyError: {ev['error']}"]
                continue
            train_ms = (d["n_pulses"] - 1) * 1000.0 / d["frequency_hz"]
            stop = np.ceil((t + train_ms + 100.0) / self.frame_ms) * self.frame_ms
            later = [e["t_ms"] for e in self.events if e["t_ms"] > t]
            if later:
                stop = min(stop, later[0])
            window = f"window_ms=({EVOKED_WINDOW_MS[0]:g}, {EVOKED_WINDOW_MS[1]:g})"
            lines += ["", call]
            if stop > t:
                lines += [
                    f"rec = culture.record({stop - t:g})",
                    f'print("{d["frequency_hz"]:g} Hz, {d["amplitude_ua"]:g} uA:", '
                    f'evoked_response(rec, {window}).round(), "spikes after each pulse")',
                ]
                t = float(stop)
        if len(lines) == 4:
            lines += ["rec = culture.record(5000)", "print(rec)"]
        return "\n".join(lines) + "\n"
