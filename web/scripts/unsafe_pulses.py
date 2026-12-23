from wetware import Culture, Phase, StimulationSafetyError, Waveform, biphasic_pulse

culture = Culture(n_neurons=1000, seed=42)

mistakes = {
    "too much current": biphasic_pulse(80),
    "too much charge": biphasic_pulse(30, phase_us=600),
    "charge left behind": Waveform((Phase(-10, 200),)),
}

for name, pulse in mistakes.items():
    try:
        culture.stimulate([27], pulse)
    except StimulationSafetyError as err:
        print(f"{name}: {err}\n")

print("pulses scheduled:", len(culture.pending_stimuli))
