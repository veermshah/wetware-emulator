from wetware import Culture, biphasic_pulse
from wetware.analysis import detect_bursts

culture = Culture(n_neurons=1000, seed=42)

# Listen for five seconds before touching anything.
quiet = culture.record(5000)
print(quiet)
print("busiest electrode:", quiet.counts.argmax())
print("network bursts:", len(detect_bursts(quiet)))

# One 10 uA pulse on two electrodes, then 100 ms of recording.
culture.stimulate([27, 28], biphasic_pulse(10))
after = culture.record(100)
print("spikes in the 100 ms after the pulse:", after.counts.sum())
print(after.counts.reshape(8, 8))
