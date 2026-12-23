# One dish can mislead you. Repeat the rate experiment on four.
# Takes about half a minute in a browser.
from wetware import Culture, pulse_train
from wetware.analysis import evoked_response

RATES = [1, 10, 80]
print("dish ", *[f"{hz:>5} Hz" for hz in RATES])

for seed in range(4):
    culture = Culture(n_neurons=1000, seed=seed)
    quiet = culture.record(5000)
    chance = quiet.counts.sum() / 5000 * 9  # spikes in 9 ms by chance
    row = []
    for hz in RATES:
        culture.stimulate([27, 28], pulse_train(12, n_pulses=10, frequency_hz=hz))
        rec = culture.record(10_000 / hz + 100)
        per_pulse = evoked_response(rec, window_ms=(3, 12)) - chance
        row.append(per_pulse[5:].mean())
        culture.advance(4000)  # let the synapses recover
    print(f"{seed:>4} ", *[f"{r:8.1f}" for r in row])
