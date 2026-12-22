r"""
Compiled part of :func:`~pynetdesign.modelling.utils.free_surface_pulse_factors`:
the records of a plane wave with the pulse of an event on receivers near the free
surface.

Numba compiles the functions at the first run and keeps the machine code on disk for
the next ones. They have a module of their own, so that Numba is imported only where
the plane-wave factor is used. Times are in units of :math:`t^*`, unless noted.
"""
from functools import lru_cache

import numpy as np
from numba import njit, prange

# Values of x = f_c t* of the tables of the pulse, 20 per decade
PULSE_X = np.geomspace(1e-3, 1e3, 121)
# Time step of the pulse, and the decays 0.25 (1.24^level - 1) of the levels of a table,
# up to 5 T_d, with the duration T_d of the pulse
PULSE_STEP = 1.0 / 64.0
LEVEL_OFFSET = 0.25
LEVEL_RATIO = 1.24
LEVEL_LAST = 5.0
# The two ends of a gauge share a level if their decays differ by at most this part of the
# decay plus LEVEL_OFFSET
CLOSE_DECAYS = 0.05
# The records of the pulse, by the number of time derivatives of the displacement
PULSE_RECORDS = ('displacement', 'velocity', 'acceleration')
# A reflected wave is left out of the record if it arrives more than LATE T_d after the
# incident wave or, beyond the critical angle, decays over more than EVANESCENT T_d
# before it reaches the receiver
LATE = 3.0
EVANESCENT = 4.0
# Step of the samples of a record, in steps of the pulse. A window with more than
# UNIFORM_SAMPLES of them gets at most COARSE_SAMPLES samples at 2^n of this step, and
# this step only from ONSET_BEFORE before the onset of each wave to ONSET_AFTER after it,
# without the evanescent waves with a decay above ONSET_AFTER, which are smooth
SAMPLE_STRIDE = 4
UNIFORM_SAMPLES = 1024
COARSE_SAMPLES = 256
ONSET_BEFORE = 1.0
ONSET_AFTER = 7.0
MAX_SAMPLES = 1100


@lru_cache(maxsize=None)
def _pulse_levels(node: int, record: str, evanescent: bool):
    r"""
    Levels of the table of the pulse at ``PULSE_X[node]``, for a record of the
    ``'displacement'``, the ``'velocity'`` or the ``'acceleration'``.

    The displacement of the incident wave is the pulse of
    :func:`~pynetdesign.modelling.utils.das_record_table`, here with the time
    dependence :math:`e^{-i\omega t}` and the reference frequency :math:`1/t^*` of the
    dispersion:

    .. math::
        U(f) = \frac{\exp(-2 i f \ln(-i f))}{(1 - i f/x)^2}.

    A wave with a complex amplitude, and an evanescent wave, also need its Hilbert
    transform: the table holds the analytic signal :math:`z(t)` of the record. Level 0
    holds :math:`z(t)` from :math:`-5 T_d` to :math:`4 T_d`. Level :math:`j` holds
    :math:`z(t - i a_j)`, the record of an evanescent wave with the decay :math:`a_j`,
    near the onset of the pulse only, with a step that grows with :math:`a_j`. Without
    ``evanescent``, the table has only level 0.

    Returns the values of all levels, and for each level the index of the first value, the
    number of values, the first time and the time step, as 2^n steps of the pulse.
    """
    x = float(PULSE_X[node])
    period = max(1.0 / x, np.pi)
    # The Hilbert transform of the displacement falls only as 1/t, so its periodic
    # images must be farther away
    n = int(2 ** np.ceil(np.log2(32.0 * period / PULSE_STEP))) * (4 if record == 'displacement' else 1)
    shift = 8.0 * period
    f = np.fft.rfftfreq(n, PULSE_STEP)
    omega = 2.0 * np.pi * f
    with np.errstate(divide='ignore', invalid='ignore'):
        spectrum = np.exp(-2j * f * np.log(-1j * f)) / (1.0 - 1j * f / x) ** 2
    spectrum[0] = 1.0
    spectrum = (spectrum * (-1j * omega) ** PULSE_RECORDS.index(record)
                * np.exp(1j * omega * shift))
    n_levels = 1
    if evanescent:
        n_levels += int(np.ceil(np.log(1.0 + LEVEL_LAST * period / LEVEL_OFFSET) / np.log(LEVEL_RATIO)))
    values, starts, counts, times, strides = [], [], [], [], []
    for level in range(n_levels):
        decay = LEVEL_OFFSET * (LEVEL_RATIO ** level - 1.0)
        stride, low, high = 1, -5.0 * period, 4.0 * period
        if level > 0:
            stride = 2 ** max(0, int(np.floor(np.log2((decay + LEVEL_OFFSET) / 32.0 / PULSE_STEP))))
            half = 4.0 * (decay + LEVEL_OFFSET) + 2.0
            low, high = max(low, -half), min(high, half)
        size = n // stride
        step = stride * PULSE_STEP
        part = spectrum[:size // 2 + 1] * np.exp(-omega[:size // 2 + 1] * decay)
        index = np.arange(int(np.floor((shift + low) / step)) - 2, int(np.ceil((shift + high) / step)) + 3)
        signal = (np.fft.irfft(np.conj(part), size)[index] + 1j * np.fft.irfft(np.conj(-1j * part), size)[index]) / stride
        starts.append(sum(counts))
        values.append(signal.astype(np.complex64))
        counts.append(index.size)
        times.append(index[0] * step - shift)
        strides.append(stride)
    return np.concatenate(values), starts, counts, times, strides


def pulse_tables(nodes, records, evanescent):
    r"""
    Tables of the pulse (:func:`_pulse_levels`) of pairs of a node and a record, one row
    for each pair, for :func:`record_peaks`: the values of all rows, the properties of the
    levels of each row, the power with which its record falls long before the onset
    (:func:`_add_tail`), and the number of levels of each row.
    """
    tables = [_pulse_levels(int(node), str(record), evanescent) for node, record in zip(nodes, records)]
    n_levels = np.array([len(table[1]) for table in tables])
    starts, counts, strides = np.zeros((3, len(tables), n_levels.max()), dtype=np.int64)
    times = np.zeros((len(tables), n_levels.max()))
    first = 0
    for row, (values, *levels) in enumerate(tables):
        for array, level in zip((starts, counts, times, strides), levels):
            array[row, :len(level)] = level
        starts[row] += first
        first += values.size
    powers = np.array([1 + PULSE_RECORDS.index(record) for record in records])
    return np.concatenate([table[0] for table in tables]), starts, counts, times, strides, powers, n_levels


@njit(cache=True)
def _vertical_slownesses(p, v_p, v_s):
    r"""Vertical slownesses of the P and S waves with the horizontal slowness ``p``, imaginary for an evanescent
    wave; as products, so that a wave at grazing incidence gets 0."""
    return np.sqrt(complex((1.0 / v_p - p) * (1.0 / v_p + p))), np.sqrt(complex((1.0 / v_s - p) * (1.0 / v_s + p)))


@njit(cache=True)
def _in_record(q_in, q, depth, shallow, duration):
    r"""Whether the reflected wave with the vertical slowness ``q`` is part of the record of a receiver at the
    depth ``depth`` whose shallowest point is at ``shallow``, see ``LATE`` and ``EVANESCENT``; times in seconds."""
    if q.imag > 0.0:
        return q.imag * shallow <= EVANESCENT * duration
    return q_in * depth + q.real * shallow <= LATE * duration


@njit(cache=True)
def _plane_waves(phase, p, v_p, v_s, xi, eta, waves):
    r"""
    Displacement at the surface of the incident wave of unit amplitude and of the
    reflected P and S waves, ``waves`` (3, 3), along the horizontal direction of
    propagation, across it and along the vertical (positive down).

    The shear and normal tractions of the three waves cancel at the free surface
    (Aki and Richards, 2002, Section 5.2). SH is reflected alone.
    """
    waves[:] = 0.0
    if phase == 2:
        waves[0, 1] = waves[2, 1] = 1.0
        return
    if phase == 0:
        waves[0, 0], waves[0, 2], q_in = v_p * p, -v_p * xi, -xi
    else:
        waves[0, 0], waves[0, 2], q_in = v_s * eta, v_s * p, -eta
    waves[1, 0], waves[1, 2] = v_p * p, v_p * xi
    waves[2, 0], waves[2, 2] = -v_s * eta, v_s * p
    shear = np.empty(3, np.complex128)
    normal = np.empty(3, np.complex128)
    for k, q in enumerate((q_in, xi, eta)):
        shear[k] = v_s ** 2 * (q * waves[k, 0] + p * waves[k, 2])
        normal[k] = (v_p ** 2 - 2.0 * v_s ** 2) * (p * waves[k, 0] + q * waves[k, 2]) + 2.0 * v_s ** 2 * q * waves[k, 2]
    determinant = normal[1] * shear[2] - normal[2] * shear[1]
    waves[1] *= (normal[2] * shear[0] - normal[0] * shear[2]) / determinant
    waves[2] *= (normal[0] * shear[1] - normal[1] * shear[0]) / determinant


@njit(cache=True)
def _sample_groups(start, stop, onsets, first, stride, count):
    r"""Groups of samples of the window from ``start`` to ``stop`` (see ``SAMPLE_STRIDE``): their first times, steps
    and numbers of samples. Returns the number of groups; the last one holds the end of the window."""
    steps = (stop - start) / PULSE_STEP / SAMPLE_STRIDE
    coarse = 2 ** int(np.ceil(np.log2(steps / COARSE_SAMPLES))) if steps > UNIFORM_SAMPLES else 1
    first[0], stride[0], count[0] = start, coarse * SAMPLE_STRIDE, int(steps / coarse) + 1
    n_groups = 1
    if coarse > 1:
        onsets = np.sort(onsets)
        k = 0
        while k < onsets.size:
            low, high = onsets[k] - ONSET_BEFORE, onsets[k] + ONSET_AFTER
            while k + 1 < onsets.size and onsets[k + 1] - ONSET_BEFORE <= high:
                k += 1
                high = onsets[k] + ONSET_AFTER
            k += 1
            low, high = max(low, start), min(high, stop)
            if high > low:
                first[n_groups], stride[n_groups] = low, SAMPLE_STRIDE
                count[n_groups] = int((high - low) / PULSE_STEP / SAMPLE_STRIDE) + 1
                n_groups += 1
    first[n_groups], stride[n_groups], count[n_groups] = stop, SAMPLE_STRIDE, 1
    return n_groups + 1


@njit(cache=True)
def _level_samples(t, decay, row, level, tables, stride, low, high):
    r"""The samples from ``low`` to ``high`` of a group that the level ``level`` of a table covers, for a wave with the
    decay ``decay``, if the group starts at the time ``t`` after the arrival."""
    _, _, counts, times, strides, _, _ = tables
    size = strides[row, level]
    spacing = 1 if level > 0 else max(1, int(0.5 * decay / PULSE_STEP))
    m = int(np.floor((t - times[row, level]) / PULSE_STEP))
    # The samples whose four values (see _add_level) are in the level
    low = min(max(low, -((m - size * spacing) // stride)), high)
    high = max(min(high, (size * (counts[row, level] - 2 * spacing) - 1 - m) // stride + 1), low)
    return low, high


@njit(cache=True)
def _add_level(record, amplitude, t, decay, row, level, tables, stride, low, high):
    r"""Add a wave to the samples from ``low`` to ``high`` of a group that starts at the time ``t`` after the arrival,
    from the level ``level`` of its table, which covers them (:func:`_level_samples`).

    The cubic polynomial through four values of the level, ``spacing`` values apart, gives the value at the time of
    a sample and the decay of the wave."""
    values, starts, _, times, strides, _, _ = tables
    size = strides[row, level]
    spacing = 1 if level > 0 else max(1, int(0.5 * decay / PULSE_STEP))
    # The time of the first sample in the level, in steps of the pulse
    position = (t - times[row, level]) / PULSE_STEP
    m = int(np.floor(position))
    # The weights of the values are the same for every sample, or for one in ``cycle``
    cycle = max(1, size // stride)
    hop = cycle * stride // size
    for start in range(low, min(low + cycle, high)):
        k = (m + start * stride) // size
        a = complex(position + start * stride - k * size,
                    (LEVEL_OFFSET * (LEVEL_RATIO ** level - 1.0) - decay) / PULSE_STEP) / (size * spacing)
        w0 = amplitude * -a * (a - 1.0) * (a - 2.0) / 6.0
        w1 = amplitude * (a + 1.0) * (a - 1.0) * (a - 2.0) / 2.0
        w2 = amplitude * -a * (a + 1.0) * (a - 2.0) / 2.0
        w3 = amplitude * a * (a + 1.0) * (a - 1.0) / 6.0
        k += starts[row, level]
        for s in range(start, high, cycle):
            z0, z1, z2, z3 = values[k - spacing], values[k], values[k + spacing], values[k + 2 * spacing]
            record[s] += (w0.real * z0.real - w0.imag * z0.imag + w1.real * z1.real - w1.imag * z1.imag
                          + w2.real * z2.real - w2.imag * z2.imag + w3.real * z3.real - w3.imag * z3.imag)
            k += hop


@njit(cache=True)
def _add_tail(record, amplitude, t, decay, row, tables, stride, high):
    r"""Add a wave to the samples before ``high`` of a group that starts at the time ``t`` after the arrival, before the
    start of its table. There, the analytic signal of the displacement falls as :math:`1/t`, and each time derivative
    adds one to the power. The first value of level 0 gives its size."""
    values, starts, _, times, _, powers, _ = tables
    amplitude = amplitude * values[starts[row, 0]]
    for s in range(high):
        ratio = times[row, 0] / complex(t + s * stride * PULSE_STEP, -decay)
        value = amplitude
        for _ in range(powers[row]):
            value *= ratio
        record[s] += value.real


@njit(cache=True)
def _add_wave(record, amplitude, end, delay, decay, row, tables, first, stride, count, n_groups):
    r"""Add a wave with the pulse of the table ``row`` and the complex ``amplitude`` to the samples of a record, at a
    station or at the end ``end`` of a gauge. ``delay`` and ``decay`` hold the arrival times and, if the wave is
    evanescent, the decays at the station, or at both ends of the gauge.

    A channel records the difference between the two ends. If they are close, it is much smaller than their values, so
    both ends take these from the same level of the table at each sample."""
    middle = 0.5 * (decay[0] + decay[-1])
    close = (abs(delay[-1] - delay[0]) <= LEVEL_OFFSET + middle
             and abs(decay[-1] - decay[0]) <= CLOSE_DECAYS * (LEVEL_OFFSET + middle))
    nearest = middle if close else decay[end]
    level = 0
    if nearest > 0.0:
        level = int(np.log(1.0 + nearest / LEVEL_OFFSET) / np.log(LEVEL_RATIO) + 0.5)
        level = min(level, tables[-1][row] - 1)
    start = 0
    for g in range(n_groups):
        samples = record[start:start + count[g]]
        start += count[g]
        # The samples in the level, and in level 0 far from the onset of the pulse
        low, high = 0, count[g]
        before, after = 0, count[g]
        for other in range(delay.size) if close else range(end, end + 1):
            t = first[g] - delay[other]
            low, high = _level_samples(t, decay[other], row, level, tables, stride[g], low, high)
            before, after = _level_samples(t, decay[other], row, 0, tables, stride[g], before, after)
        t = first[g] - delay[end]
        _add_level(samples, amplitude, t, decay[end], row, level, tables, stride[g], low, high)
        if level > 0:
            _add_level(samples, amplitude, t, decay[end], row, 0, tables, stride[g], before, low)
            _add_level(samples, amplitude, t, decay[end], row, 0, tables, stride[g], max(high, before), after)
        _add_tail(samples, amplitude, t, decay[end], row, tables, stride[g], min(before, low))


@njit(cache=True)
def _peak(records, stride, count, n_groups):
    r"""Largest length of a record with two components: of the parabola through each local maximum and the samples
    around it in a group of the step ``SAMPLE_STRIDE``, of the samples elsewhere."""
    best = 0.0
    start = 0
    for g in range(n_groups):
        stop = start + count[g]
        before, here = -1.0, records[0, start] ** 2 + records[1, start] ** 2
        for s in range(start + 1, stop + 1):
            after = records[0, s] ** 2 + records[1, s] ** 2 if s < stop else -1.0
            if here > before and here >= after:
                peak = np.sqrt(here)
                if stride[g] == SAMPLE_STRIDE and before >= 0.0 and after >= 0.0:
                    left, right = np.sqrt(before), np.sqrt(after)
                    peak += 0.125 * (right - left) ** 2 / (2.0 * peak - left - right)
                best = max(best, peak)
            before, here = here, after
        start = stop
    return best


@njit(parallel=True, cache=True)
def record_peaks(phase, kind, p, p_surface, weights, v_p, v_s, t_star, x, depth, ends, tangent, s_minus_p,
                 reference_frequency, rows, row_weight, tables, peaks):
    r"""
    Peaks of the record of every pair of a wave and a receiver, ``peaks`` (n, 2): with
    the waves that the free surface reflects, and of the incident wave alone.

    ``phase`` is 0 for P, 1 for SV and 2 for SH, and ``kind`` (n,) is 0 for a
    three-component station, 1 for a vertical-component station and 2 for a DAS channel.
    The peaks are the sums over m rays with the weights ``weights`` (n, m). ``p`` (n, m)
    is the horizontal slowness of the incident wave at the receiver, ``p_surface`` (n, m)
    that at the free surface, which the reflected waves have. Both peaks are 1 where the
    record has no reflected wave. The tables of the pulse are the rows ``rows`` (n, 2) of
    ``tables`` (:func:`pulse_tables`), the second with the weight ``row_weight`` (n,).
    Times and depths in seconds and metres; ``t_star`` (n,) and ``x`` (n,),
    :math:`f_c t^*`, must be positive.
    """
    n_angles = p.shape[1]
    for i in prange(p.shape[0]):
        ts = t_star[i]
        period = max(1.0 / x[i], np.pi)
        das = kind[i] == 2
        n_ends = 2 if das else 1
        z0 = depth[i]
        shallow = min(ends[i, 0, 1], ends[i, 1, 1]) if das else z0
        # Whether the record has the reflected P and S waves, at any angle
        any_reflected = False
        for a in range(n_angles):
            xi, eta = _vertical_slownesses(p_surface[i, a], v_p, v_s)
            q_in = xi.real if phase == 0 else eta.real
            any_reflected |= ((phase != 2 and _in_record(q_in, xi, z0, shallow, period * ts))
                              or _in_record(q_in, eta, z0, shallow, period * ts))
        if not any_reflected:
            peaks[i, 0] = peaks[i, 1] = 1.0
            continue
        # The window of the phase, for P at most until T_d/2 before the S wave, but at
        # least until T_d/2 after the arrival, where the pulse of P has its largest values
        start = -0.5 * period
        stop = max(min(2.5 * period, s_minus_p[i] / ts - 0.5 * period), 0.5 * period)
        # With the reference frequency of the velocities, the pulse arrives later than
        # that of the tables
        shift = np.log(reference_frequency * ts) / np.pi
        n_components = 2 if kind[i] == 0 and phase != 2 else 1
        waves = np.empty((3, 3), np.complex128)
        amplitude = np.empty((6, 2), np.complex128)
        delay = np.empty(6)
        decay = np.empty(6)
        first = np.empty(8)
        stride, count = np.empty((2, 8), np.int64)
        records = np.empty((2, MAX_SAMPLES))
        peaks[i, 0] = peaks[i, 1] = 0.0
        for a in range(n_angles):
            # The incident wave has the angle of the ray at the receiver, the reflected
            # waves that of the ray at the surface
            xi, eta = _vertical_slownesses(p[i, a], v_p, v_s)
            q_ray = xi.real if phase == 0 else eta.real
            _plane_waves(phase, p[i, a], v_p, v_s, xi, eta, waves)
            incident = waves[0].copy()
            xi, eta = _vertical_slownesses(p_surface[i, a], v_p, v_s)
            q_in = xi.real if phase == 0 else eta.real
            _plane_waves(phase, p_surface[i, a], v_p, v_s, xi, eta, waves)
            waves[0] = incident
            # The waves at the station, or at the two ends of the gauge of the channel
            n_waves = 0
            for w, q in enumerate((complex(-q_ray), xi, eta)):
                if w > 0 and ((w == 1 and phase == 2) or not _in_record(q_in, q, z0, shallow, period * ts)):
                    continue
                slowness, q_up = (p[i, a], q_ray) if w == 0 else (p_surface[i, a], q_in)
                for end in range(n_ends):
                    h, z = (ends[i, end, 0], ends[i, end, 1]) if das else (0.0, z0)
                    if das:
                        sign = 1.0 if end == 1 else -1.0
                        amplitude[n_waves, 0] = sign * (tangent[i, 0] * waves[w, 0] + tangent[i, 1] * waves[w, 1]
                                                        + tangent[i, 2] * waves[w, 2])
                    elif kind[i] == 1:
                        amplitude[n_waves, 0] = waves[w, 2]
                    else:
                        amplitude[n_waves, 0] = waves[w, 0] + waves[w, 1]
                        amplitude[n_waves, 1] = waves[w, 2]
                    delay[n_waves] = (slowness * h + q_up * z0 + q.real * z) / ts + shift
                    decay[n_waves] = q.imag * z / ts
                    n_waves += 1
            n_groups = _sample_groups(start, stop, delay[:n_waves][decay[:n_waves] <= ONSET_AFTER], first, stride, count)
            records[:, :np.sum(count[:n_groups])] = 0.0
            for k in range(n_waves):
                # The two ends of the gauge follow each other
                pair = slice(k - k % n_ends, k - k % n_ends + n_ends)
                for part in range(2):
                    scale = row_weight[i] if part == 1 else 1.0 - row_weight[i]
                    for c in range(n_components if scale > 0.0 else 0):
                        _add_wave(records[c], scale * amplitude[k, c], k % n_ends, delay[pair], decay[pair],
                                  rows[i, part], tables, first, stride, count, n_groups)
                if k == n_ends - 1:
                    # So far the record has only the incident wave
                    peaks[i, 1] += weights[i, a] * _peak(records, stride, count, n_groups)
            peaks[i, 0] += weights[i, a] * _peak(records, stride, count, n_groups)
