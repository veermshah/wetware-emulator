# Getting started

wetware simulates a dish of cortical neurons on a multi-electrode array. You
write an experiment against it, find out what breaks, and take the working
version to real cells. It is a model, not living tissue.

You can try it [in your browser](https://veermshah.github.io/wetware-emulator/)
without installing anything.

## Install

Python 3.10 or newer.

```bash
pip install "wetware[server,plot] @ git+https://github.com/veermshah/wetware-emulator"
```

The core needs only NumPy, h5py and PyYAML. The `server` extra adds the HTTP
API, its client and the dashboard; `plot` adds the figures.

## First recording

```python
from wetware import Culture, biphasic_pulse

culture = Culture(n_neurons=1000, seed=42)
culture.stimulate([27, 28], biphasic_pulse(amplitude_ua=10, phase_us=200))
rec = culture.record(duration_ms=1000)
print(rec.firing_rates_hz.reshape(8, 8))
```

`stimulate` queues a pulse; `record` runs the culture and returns the spikes
detected on each electrode. The same seed always gives the same run.

## Open the bench

```bash
wetware dashboard     # http://127.0.0.1:8050
```

Pick electrodes, set the current, rate and number of pulses, and press
**Stimulate**. Each train is scored when it ends: how many extra spikes
followed each pulse, above what the culture does on its own. **Save as
Python** writes your session as a script, and **Save recording** writes HDF5.

## Work the way a remote lab works

```bash
wetware serve         # http://127.0.0.1:8000, OpenAPI at /docs
```

```python
from wetware import biphasic_pulse
from wetware.client import WetwareClient

culture = WetwareClient("http://127.0.0.1:8000").create_culture(n_neurons=1000, seed=42)
culture.stimulate([27, 28], biphasic_pulse(10))
rec = culture.record(1000)
```

The client has the same method names as `Culture`, so the experiment code does
not change.

## Next

- [API overview](api.md): stimulation, recording, closed loops, protocols, analysis.
- [The model](model.md): the equations, and what they leave out.
- [HDF5 file format](file-format.md).
