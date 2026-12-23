# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-23

### Added

- The public site is now a working bench. It runs this package in the browser
  with Pyodide, so nothing needs installing and there is no server. It has
  three guided experiments and an editor that runs Python against the real API.
- `wetware.bench.Bench`: the engine behind both live front ends. It scores
  every pulse train against the spontaneous baseline and exports a session as
  a Python script or an HDF5 recording.
- Dashboard: voltage trace and sound for one electrode, response charts,
  `/api/listen`, `/api/reset`, `/api/script` and `/api/recording.h5`.
- CI builds the site and uses it in a real browser.

### Changed

- The dashboard has a new interface and defaults to seed 42, like the README.
- h5py is imported only when a file is read or written.

### Fixed

- A protocol that aged the culture crashed, losing the recording, when an
  electrode it stimulates had died; `protocols/aging_study.yaml` did this. It
  now carries on with the working electrodes and reports the ones it skipped.

## [0.1.0] - 2026-11-09

### Added

- `Culture`: 2D dissociated-culture simulation with Izhikevich neurons,
  distance-dependent connectivity, short-term plasticity, STDP and
  spontaneous network bursts.
- `MEA`: virtual electrode grid with noise, stimulation artifacts, blanking
  and threshold spike detection.
- Stimulation waveforms (`biphasic_pulse`, `pulse_train`, custom phases)
  checked against `SafetyLimits`.
- `SpikeTrains` recordings with MUA, optional raw traces and ground truth.
- `Culture.closed_loop` for closed-loop sessions on the simulation clock.
- `Culture.age` health drift: maturation, decline, cell death, electrode
  dropout.
- NWB-like HDF5 export and import.
- FastAPI server (`wetware serve`) and `WetwareClient`.
- Live dashboard (`wetware dashboard`) streaming over WebSocket.
- YAML protocols (`wetware run`).
- `wetware.analysis` and `wetware.plotting`.
- Parallel multi-culture batches (`wetware batch`).
- Neuron-model plugin interface with Izhikevich and LIF built in.
- Benchmark (`wetware bench`).
- Examples: closed-loop Pong, frequency tuning, paired pulse and tetanus.

[0.2.0]: https://github.com/veermshah/wetware-emulator/compare/v0.1.0...main
[0.1.0]: https://github.com/veermshah/wetware-emulator/releases/tag/v0.1.0
