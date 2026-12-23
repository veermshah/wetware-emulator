from wetware import Culture, biphasic_pulse

culture = Culture(n_neurons=1000, seed=42)
culture.advance(1000)  # let the start-up burst pass
answered = []


def on_frame(frame):
    # Called every 20 ms of culture time with the spikes just recorded.
    # When the whole array fires together, answer on electrode 27.
    if frame.counts.sum() > 60 and (not answered or frame.t_ms - answered[-1] > 500):
        frame.stimulate([27], biphasic_pulse(8))
        answered.append(frame.t_ms)
        print(f"{frame.t_ms:6.0f} ms  burst of {frame.counts.sum()} spikes, pulse sent")


with culture.closed_loop(on_frame, hz=50, latency_ms=2) as loop:
    loop.run(duration_ms=10_000)

print(f"\n{loop.cycle} decisions, {len(answered)} pulses")
print(f"worst timing error: {loop.timing_error_ms:.3f} ms of culture time")
