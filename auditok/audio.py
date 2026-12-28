"""
Module for high-level audio operations and data structures.

.. autosummary::
    :toctree: generated/

    load
    split
    trim
    make_silence
    split_and_join_with_silence
    fix_pauses
    AudioRegion
"""

from __future__ import annotations

import logging
import math
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generator, Iterable

import numpy as np

from .core import StreamTokenizer
from .exceptions import AudioParameterError, TooSmallBlockDuration
from .io import (
    AudioDeviceSource,
    AudioSource,
    BufferAudioSource,
    RawAudioSource,
    StdinAudioSource,
    WaveAudioSource,
    check_audio_data,
    get_audio_source,
    player_for,
    to_file,
)
from .plotting import plot
from .signal import (
    _THRESHOLD_ESTIMATORS,
    DEFAULT_THRESHOLD_METHOD,
    compute_frame_energies,
    estimate_energy_threshold,
    to_array,
)
from .util import AudioEnergyValidator, AudioReader

__all__ = [
    "load",
    "split",
    "trim",
    "make_silence",
    "split_and_join_with_silence",
    "fix_pauses",
    "AudioRegion",
]


DEFAULT_ANALYSIS_WINDOW = 0.05
DEFAULT_ENERGY_THRESHOLD = 50
DEFAULT_CALIBRATION_DUR = 3.0
DEFAULT_LIVE_ENERGY_FLOOR = 40.0
_EPSILON = 1e-10

_DROP_TRAILING_SILENCE_DEPRECATION = (
    "'drop_trailing_silence' is deprecated and will be removed in a "
    "future version. Use max_trailing_silence=0 to drop trailing "
    "silence, or max_trailing_silence=None (default) to keep all "
    "trailing silence (determined by max_silence)."
)


def load(
    input: str | Path | bytes | AudioSource | None,
    skip: float = 0,
    max_read: float | None = None,
    **kwargs: Any,
) -> AudioRegion:
    """
    Load audio data from a specified source and return it as an
    :class:`AudioRegion`.

    Parameters
    ----------
    input : None, str, Path, bytes, AudioSource
        The source from which to read audio data. If a `str` or `Path`, it
        should specify the path to a valid audio file. If `bytes`, it is
        treated as raw audio data. If set to "-", raw data will be read from
        standard input (stdin). If `None`, audio data is read from the
        microphone using sounddevice. For `bytes` data or a raw audio file path,
        `sampling_rate`, `sample_width`, and `channels` parameters (or their
        aliases) must be specified. If an :class:`AudioSource` object is
        provided, it is used directly to read data.
    skip : float, default: 0
        Duration in seconds of audio data to skip from the beginning of the
        source. When reading from a microphone, `skip` must be 0; otherwise,
        a `ValueError` is raised.
    max_read : float, default: None
        Duration in seconds of audio data to read from the source. When reading
        from the microphone, `max_read` must not be `None`; otherwise, a
        `ValueError` is raised.
    audio_format, fmt : str
        Format of the audio data (e.g., wav, ogg, flac, raw, etc.). This is
        only used if `input` is a string path to an audio file. If not
        provided, the audio format is inferred from the file's extension or
        header.
    sampling_rate, sr : int
        Sampling rate of the audio data. Required if `input` is a raw audio
        file, a `bytes` object, or `None` (i.e., when reading from the
        microphone).
    sample_width, sw : int
        Number of bytes used to encode a single audio sample, typically 1, 2,
        or 4. Required for raw audio data; see `sampling_rate`.
    channels, ch : int
        Number of channels in the audio data. Required for raw audio data;
        see `sampling_rate`.
    large_file : bool, default: False
        If `True`, and `input` is a path to a *wav* or *raw* audio file, the
        file is not fully loaded into memory to create the region (only the
        necessary portion of data is loaded). This should be set to `True`
        when `max_read` is much smaller than the total size of a large audio
        file, to avoid loading the entire file into memory.

    Returns
    -------
    region : AudioRegion

    Raises
    ------
    ValueError
        Raised if `input` is `None` (i.e., reading from the microphone) and
        `skip` is not 0, or if `max_read` is `None` when `input` is `None`.
        This ensures that when reading from the microphone, no data is
        skipped, and the maximum amount of data to read is explicitly
        specified.
    """

    return AudioRegion.load(input, skip, max_read, **kwargs)


_AUTO_THRESHOLD_LIVE_INPUT_ERROR = (
    "Automatic threshold estimation needs to read the input data before "
    "tokenization and therefore requires offline input (a file path, "
    "bytes, an AudioRegion or an offline AudioSource). For live sources "
    "(microphone, stdin), provide a numeric energy threshold."
)


def _chunked_frame_energies(
    source,
    n_samples_analysis_window,
    use_channel,
    max_bytes,
    seconds_per_chunk=10.0,
):
    """Compute per-window energies of `source` by reading large,
    window-aligned chunks (low memory, few I/O calls). Any final partial
    window is ignored."""
    sample_size = source.sample_width * source.channels
    frame_bytes = n_samples_analysis_window * sample_size
    frames_per_chunk = max(
        1,
        round(
            seconds_per_chunk * source.sampling_rate / n_samples_analysis_window
        ),
    )
    chunk_samples = frames_per_chunk * n_samples_analysis_window
    energies = []
    leftover = b""
    bytes_read = 0
    source.open()
    try:
        while True:
            data = source.read(chunk_samples)
            if not data:
                break
            if max_bytes is not None and bytes_read + len(data) > max_bytes:
                data = data[: max_bytes - bytes_read]
            bytes_read += len(data)
            data = leftover + data
            n_frames = len(data) // frame_bytes
            usable = n_frames * frame_bytes
            if n_frames > 0:
                energies.append(
                    compute_frame_energies(
                        data[:usable],
                        source.sample_width,
                        source.channels,
                        n_samples_analysis_window,
                        use_channel,
                    )
                )
            leftover = data[usable:]
            if max_bytes is not None and bytes_read >= max_bytes:
                break
    finally:
        source.close()
    if not energies:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(energies)


def _read_input_for_auto_threshold(input, analysis_window, params):
    """Compute per-window energies of `input` for automatic threshold
    estimation.

    Returns an (input, frame_energies) tuple where `input` may be replaced
    by an in-memory `AudioSource` so that data decoded during estimation
    (e.g., by ffmpeg) is not decoded a second time for tokenization. The
    memory profile implied by the input type is preserved: in-memory inputs
    are estimated from their existing buffer, and seekable PCM files opened
    with ``large_file=True`` are estimated with a chunked pass, then re-read
    from disk during tokenization.
    """
    if input is None or (isinstance(input, str) and input == "-"):
        raise ValueError(_AUTO_THRESHOLD_LIVE_INPUT_ERROR)
    if isinstance(input, AudioSource):
        source = input
    else:
        source_params = dict(params)
        source_params.pop("input", None)
        source = get_audio_source(input, **source_params)
    if isinstance(source, (AudioDeviceSource, StdinAudioSource)):
        raise ValueError(_AUTO_THRESHOLD_LIVE_INPUT_ERROR)

    n_samples_analysis_window = int(analysis_window * source.sampling_rate)
    if n_samples_analysis_window == 0:
        err_msg = "Too small block_dur ({0:f}) for sampling rate ({1}). "
        err_msg += "block_dur should cover at least one sample "
        err_msg += "(i.e. 1/{1})"
        raise TooSmallBlockDuration(
            err_msg.format(analysis_window, source.sampling_rate),
            analysis_window,
            source.sampling_rate,
        )
    use_channel = params.get("use_channel", params.get("uc"))
    max_read = params.get("max_read", params.get("mr"))
    max_bytes = None
    if max_read is not None:
        max_bytes = (
            round(max_read * source.sampling_rate)
            * source.sample_width
            * source.channels
        )

    if isinstance(source, BufferAudioSource):
        data = source.data if max_bytes is None else source.data[:max_bytes]
        energies = compute_frame_energies(
            data,
            source.sample_width,
            source.channels,
            n_samples_analysis_window,
            use_channel,
        )
        return source, energies

    if isinstance(source, (RawAudioSource, WaveAudioSource)):
        # seekable PCM file (large_file=True): chunked estimation pass,
        # the file is then re-read from disk during tokenization
        energies = _chunked_frame_energies(
            source, n_samples_analysis_window, use_channel, max_bytes
        )
        return source, energies

    # streaming source (e.g., FFmpegAudioSource): read the decoded data
    # once, estimate from it and tokenize it from memory — never decode
    # the same input twice
    source.open()
    try:
        if max_bytes is None:
            data = source.read(None) or b""
        else:
            max_samples = max_bytes // (source.sample_width * source.channels)
            data = source.read(max_samples) or b""
    finally:
        source.close()
    energies = compute_frame_energies(
        data,
        source.sample_width,
        source.channels,
        n_samples_analysis_window,
        use_channel,
    )
    buffer_source = BufferAudioSource(
        data, source.sampling_rate, source.sample_width, source.channels
    )
    return buffer_source, energies


_PERCENTILE_VALIDATOR_RE = re.compile(r"^p([1-9][0-9]?)$")
_WEBRTC_VALIDATOR_RE = re.compile(r"^webrtc(?::([0-3]))?$")


def _parse_webrtc_validator(name):
    """Return the WebRTC VAD mode if `name` is "webrtc" (mode 1) or
    "webrtc:N" with N in [0, 3], else None."""
    match = _WEBRTC_VALIDATOR_RE.match(name)
    if match is None:
        return None
    return int(match.group(1) or 1)


def _validate_validator_string(name):
    """Raise ValueError if `name` is not a valid validator name (a
    threshold estimation method or a webrtc backend)."""
    if _parse_webrtc_validator(name) is None:
        _parse_validator_name(name)


def _parse_validator_name(name):
    """Parse a validator name into an (method, method_args) pair for
    :func:`auditok.signal.estimate_energy_threshold`. Accepted names:
    "otsu", "percentile" (an alias for "p10") and "pXX" with XX in
    [1, 99] (percentile method reading the noise floor at the XXth
    percentile). Raises ValueError for anything else."""
    match = _PERCENTILE_VALIDATOR_RE.match(name)
    if match:
        return "percentile", {"percentile": float(match.group(1))}
    if name in _THRESHOLD_ESTIMATORS:
        return name, {}
    raise ValueError(
        f"Unknown validator name {name!r}. Available: "
        f"{sorted(_THRESHOLD_ESTIMATORS)}, 'pXX' (custom percentile, "
        "e.g. 'p15') or 'webrtc[:MODE]' (WebRTC VAD backend, MODE in "
        "[0, 3])"
    )


def _is_live_input(input):
    """True for input read live (microphone, standard input), where data
    cannot be read ahead of tokenization."""
    return (
        input is None
        or (isinstance(input, str) and input == "-")
        or isinstance(input, (AudioDeviceSource, StdinAudioSource))
    )


class _ReplayAudioReader:
    """Delegate to an opened `AudioReader`, replaying pre-read calibration
    blocks before continuing with the underlying stream."""

    def __init__(self, reader, blocks):
        self._reader = reader
        self._blocks = list(blocks)

    def read(self):
        if self._blocks:
            return self._blocks.pop(0)
        return self._reader.read()

    def __getattr__(self, name):
        return getattr(self._reader, name)


def _calibrate_on_reader(source, method, calibration_dur, floor, use_channel):
    """Estimate an energy threshold from the first `calibration_dur`
    seconds read from `source` (an opened `AudioReader`), clamped to
    `floor` when given.

    Returns a (source, energy_threshold) tuple where `source` replays the
    calibration audio before continuing with the stream, so no data is
    lost to calibration.
    """
    if calibration_dur <= 0:
        raise ValueError(f"'calibration_dur' ({calibration_dur}) must be > 0")
    source.open()
    n_blocks = max(1, math.ceil(calibration_dur / source.block_dur))
    blocks = []
    for _ in range(n_blocks):
        block = source.read()
        if block is None:
            break
        blocks.append(block)
    if not blocks:
        raise ValueError(
            "No audio data could be read for energy threshold calibration"
        )
    n_samples_analysis_window = int(source.block_dur * source.sr)
    energies = compute_frame_energies(
        b"".join(blocks),
        source.sw,
        source.ch,
        n_samples_analysis_window,
        use_channel,
    )
    if method is None:
        method = DEFAULT_THRESHOLD_METHOD
    estimator, method_args = _parse_validator_name(method)
    estimate = estimate_energy_threshold(energies, estimator, **method_args)
    if math.isinf(estimate):
        # calibration window entirely (digitally) silent, e.g. a muted
        # microphone: fall back to the floor and keep listening
        energy_threshold = floor
        message = (
            f"auto energy threshold ({method}): calibration audio is "
            f"digitally silent, using the minimum: {floor:.3f} dB"
        )
    else:
        energy_threshold = max(estimate, floor)
        message = f"auto energy threshold ({method}): {estimate:.3f} dB"
        if energy_threshold > estimate:
            message += f", using the minimum: {energy_threshold:.3f} dB"
    logging.getLogger("auditok").info(message)
    return _ReplayAudioReader(source, blocks), energy_threshold


def _resolve_auto_threshold(input, analysis_window, params, method=None):
    """Resolve an automatic energy threshold for `input` using `method` —
    a validator name accepted by :func:`_parse_validator_name` (default:
    the default method of
    :func:`auditok.signal.estimate_energy_threshold`).

    Returns an (input, energy_threshold) tuple; see
    :func:`_read_input_for_auto_threshold` for how `input` may be replaced.
    """
    input, frame_energies = _read_input_for_auto_threshold(
        input, analysis_window, params
    )
    if method is None:
        method = DEFAULT_THRESHOLD_METHOD
    estimator, method_args = _parse_validator_name(method)
    energy_threshold = estimate_energy_threshold(
        frame_energies, estimator, **method_args
    )
    logging.getLogger("auditok").info(
        "auto energy threshold (%s) resolved to %.3f dB",
        method,
        energy_threshold,
    )
    return input, energy_threshold


def _validate_split_durations(min_dur, max_dur, max_silence):
    """Validate `split` duration parameters and return the normalized
    `max_dur` (None becomes infinity)."""
    if min_dur <= 0:
        raise ValueError(f"'min_dur' ({min_dur}) must be > 0")
    if max_dur is None or max_dur == float("inf"):
        max_dur = float("inf")
    elif max_dur <= 0:
        raise ValueError(f"'max_dur' ({max_dur}) must be > 0")
    if max_silence < 0:
        raise ValueError(f"'max_silence' ({max_silence}) must be >= 0")
    return max_dur


def _parse_energy_threshold(kwargs):
    """Extract the threshold configuration from `kwargs` and return an
    (energy_threshold, estimate, method) tuple.

    If `validator` is given it is the whole story and `energy_threshold`
    is overlooked: a string names either a threshold estimation method
    ("otsu", "percentile" or "pXX") — `estimate` is then True and
    `energy_threshold` is None until estimation resolves it — or the
    webrtc backend, which uses no energy threshold at all. Without a
    validator, `energy_threshold` (a number, default 50) is used as is.
    """
    validator = kwargs.get("validator", kwargs.get("val"))
    if isinstance(validator, str):
        if _parse_webrtc_validator(validator) is not None:
            # backend validator: no threshold estimation involved
            return DEFAULT_ENERGY_THRESHOLD, False, DEFAULT_THRESHOLD_METHOD
        _parse_validator_name(validator)  # validate the name early
        return None, True, validator
    energy_threshold = kwargs.get(
        "energy_threshold", kwargs.get("eth", DEFAULT_ENERGY_THRESHOLD)
    )
    return energy_threshold, False, DEFAULT_THRESHOLD_METHOD


def _make_region_gen(token_gen, source):
    try:
        for token in token_gen:
            yield _make_audio_region(
                token[0],
                token[1],
                source.block_dur,
                source.sr,
                source.sw,
                source.ch,
            )
    finally:
        source.close()


def split(
    input: str | Path | bytes | AudioSource | AudioReader | AudioRegion | None,
    *,
    min_dur: float = 0.2,
    max_dur: float | None = 5,
    max_silence: float = 0.3,
    max_leading_silence: float = 0,
    max_trailing_silence: float | None = None,
    drop_trailing_silence: bool | None = None,
    strict_min_dur: bool = False,
    **kwargs: Any,
) -> Generator[AudioRegion, None, None]:
    """
    Split audio data and return a generator of :class:`AudioRegion` objects.

    Parameters
    ----------
    input : str, Path, bytes, AudioSource, AudioReader, AudioRegion, or None
        Audio data input. If `str` or `Path`, it should be the path to an audio
        file. Use "-" to indicate standard input. If bytes, the input is treated
        as raw audio data. If None, audio is read from the microphone.

        Any input not of type `AudioReader` is converted into an `AudioReader`
        before processing. If `input` is raw audio data (str, bytes, or None),
        specify audio parameters using kwargs (e.g., `sampling_rate`,
        `sample_width`, `channels`).

        For string inputs, audio format is inferred from the file extension, or
        specify explicitly via `audio_format` or `fmt`. For compressed formats,
        ffmpeg is used to decode the audio.

    min_dur : float, default=0.2
        Minimum duration in seconds of a detected audio event. Higher values
        can exclude very short utterances (e.g., single words like "yes" or
        "no"). Lower values may increase the number of short audio events.

    max_dur : float or None, default=5
        Maximum duration in seconds for an audio event. Events longer than this
        are truncated. If the remainder of a truncated event is shorter than
        `min_dur`, it is included as a valid event if `strict_min_dur` is False;
        otherwise, it is rejected. Use None to disable the maximum duration
        limit (i.e., events can be of arbitrary length).

    max_silence : float, default=0.3
        Maximum duration of continuous silence allowed within an audio event.
        Multiple silent gaps of this duration may appear in a single event.
        This controls *when* a detection ends; use ``max_trailing_silence``
        to control how much of that trailing silence to keep.

    max_leading_silence : float, default=0
        Maximum duration in seconds of non-valid audio (silence) to retain
        immediately before each detected event. When an audio event is
        detected, up to `max_leading_silence` seconds of the preceding
        silence are prepended to the event, and its start time is adjusted
        backward accordingly.

        This is useful for audio events where the onset energy rises
        gradually — for example, speech utterances whose initial frames
        fall below the energy threshold. Without leading silence, those
        frames are cut, producing an abrupt start that can sound
        uncomfortable. Including a small amount of leading context (e.g.,
        0.1-0.3 seconds) preserves the natural attack of the sound.

        When set to 0 (default), events start at the first valid frame.

    max_trailing_silence : float or None, default=None
        Maximum duration in seconds of trailing silence to retain at the
        end of each detected event.

        - ``None`` (default): keep all trailing silence up to
          ``max_silence`` (no trimming, no extension).
        - ``0``: drop all trailing silence.
        - A value ``<= max_silence``: trim trailing silence to that
          duration.
        - A value ``> max_silence``: after the event boundary is decided
          (at ``max_silence``), continue collecting silent frames up to
          ``max_trailing_silence`` total. Collection stops early if a
          valid frame appears or if data ends. This is useful for
          preserving natural fadeouts without merging separate events.

    drop_trailing_silence : bool or None, default=None
        .. deprecated::
            Use ``max_trailing_silence=0`` instead of
            ``drop_trailing_silence=True``, or ``max_trailing_silence=None``
            (default) to keep all trailing silence (determined by
            ``max_silence``).

    strict_min_dur : bool, default=False
        Whether to strictly enforce `min_dur` for all events, rejecting any
        event shorter than `min_dur`, even if contiguous with a valid event.

    Other Parameters
    ----------------
    analysis_window, aw : float, default=0.05 (50 ms)
        Duration of analysis window in seconds. Values between 0.01 and 0.1 are
        generally effective.

    audio_format, fmt : str
        Type of audio data (e.g., wav, ogg, flac, raw). Used if `input` is a
        file path. If not specified, audio format is inferred from the file
        extension or header.

    sampling_rate, sr : int
        Sampling rate of audio data, required if `input` is raw data (bytes or
        None).

    sample_width, sw : int
        Number of bytes per audio sample (1, 2 or 4). Required for raw audio;
        see `sampling_rate`.

    channels, ch : int
        Number of audio channels. Required for raw data; see `sampling_rate`.

    use_channel, uc : {None, "mix"} or int
        Channel selection for splitting if `input` has multiple channels. All
        channels are retained in detected events. Options:

        - None or "any" (default): accept activity from any channel.
        - "mix" or "average": mix all channels into a single averaged channel.
        - int (0 <= value < channels): use the specified channel ID for splitting.

    large_file : bool, default=False
        If True and `input` is a path to a wav or raw file, audio is processed
        lazily. Otherwise, the entire file is loaded before splitting. Set to
        True if file size exceeds available memory.

    max_read, mr : float, default=None
        Maximum data read from source in seconds. Default is to read to end.

    validator, val : callable, DataValidator or str, default=None
        Frame validation strategy. If None, uses `AudioEnergyValidator`
        with the given `energy_threshold`. A string names a built-in
        strategy; `energy_threshold` is ignored in that case:

        - "otsu", "percentile" (an alias for "p10") or "pXX" (XX in
          [1, 99]) select the corresponding automatic threshold
          estimation method (see
          :func:`auditok.signal.estimate_energy_threshold`; "pXX" reads
          the noise floor at the XXth percentile of window energies and
          adds a 6 dB margin).
        - "webrtc" or "webrtc:N" (N = aggressiveness in [0, 3],
          default 1) uses the WebRTC voice activity detector as the
          frame decider (see
          :class:`auditok.validators.WebRTCVADValidator`; requires the
          ``auditok[webrtcvad]`` extra). Works with live input too,
          with no calibration phase: the VAD adapts its noise model
          continuously as audio streams in. As a frame validator it
          may work better with a smaller `max_silence` value than the
          default 0.3 s — typically ``max_silence=0.1``.

        With an estimation method, offline input (a file, bytes or an
        `AudioRegion`) is read as a whole for estimation; compressed
        input is decoded only once (the decoded data is kept in memory
        for tokenization). For live input (microphone, stdin) or
        `AudioReader` input, the threshold is *calibrated* on the first
        `calibration_dur` seconds of the stream and then kept unchanged;
        the calibration audio is replayed to the tokenizer, so no data
        is lost. Live calibration is guarded by `min_energy_threshold`:
        with a calibration window containing only background noise, an
        unguarded estimate would land inside the noise itself.

        Automatic estimation is a convenience, not an obligation: if you
        know a threshold that works for your audio and setup, pass it as
        `energy_threshold` (or ``-e`` on the command line) and no
        estimation takes place. For full control over estimation (e.g.,
        a custom percentile or margin), use
        :func:`auditok.signal.compute_frame_energies` and
        :func:`auditok.signal.estimate_energy_threshold` directly and
        pass the resulting value as `energy_threshold`.

        Otherwise, should be a callable or an instance of
        `DataValidator` implementing `is_valid`.

    energy_threshold, eth : float, default=50
        Energy threshold for audio activity detection, used when no
        `validator` is given. Audio regions with sufficient signal energy
        above this threshold are considered valid. Calculated as the log
        energy: `20 * log10(sqrt(dot(x, x) / len(x)))`, with samples on
        the int16 amplitude scale regardless of the storage format
        (32-bit float samples are scaled by 32768), so the same threshold
        works for all sample widths. Overlooked if `validator` is
        specified.

    calibration_dur : float, default=3.0
        Duration in seconds of audio used to calibrate the automatic
        energy threshold on live input (microphone, stdin) or
        `AudioReader` input. Only used with automatic thresholding.

    min_energy_threshold : float, default=40.0
        Lower bound for the energy threshold calibrated on live input:
        the resolved threshold is ``max(min_energy_threshold,
        estimate)``. This protects against calibration windows that
        contain only background noise or silence (e.g., a muted
        microphone), where the estimate would be meaningless. The
        default sits above common background noise (PC fans, air
        conditioning, fridge) at typical microphone gains; raise or
        lower it to match your setup. Only used when calibrating (live
        or `AudioReader` input with automatic thresholding); offline
        estimation is instead protected by excluding digitally silent
        windows from the estimate (an entirely silent input yields no
        events).

    Yields
    ------
    AudioRegion
        Generator yielding detected :class:`AudioRegion` instances.
    """

    max_dur = _validate_split_durations(min_dur, max_dur, max_silence)

    energy_threshold, auto_threshold, threshold_method = (
        _parse_energy_threshold(kwargs)
    )

    if isinstance(input, AudioReader):
        source = input
    else:
        analysis_window = kwargs.get(
            "analysis_window", kwargs.get("aw", DEFAULT_ANALYSIS_WINDOW)
        )
        if analysis_window <= 0:
            raise ValueError(
                f"'analysis_window' ({analysis_window}) must be > 0"
            )

        params = kwargs.copy()
        params["max_read"] = params.get("max_read", params.get("mr"))
        params["audio_format"] = params.get("audio_format", params.get("fmt"))
        if isinstance(input, AudioRegion):
            params["sampling_rate"] = input.sr
            params["sample_width"] = input.sw
            params["channels"] = input.ch
            input = bytes(input)
        try:
            if auto_threshold and not _is_live_input(input):
                input, energy_threshold = _resolve_auto_threshold(
                    input, analysis_window, params, threshold_method
                )
            source = AudioReader(input, block_dur=analysis_window, **params)
        except TooSmallBlockDuration as exc:
            err_msg = f"Too small 'analysis_window' ({exc.block_dur}) for "
            err_msg += f"sampling rate ({exc.sampling_rate}). Analysis window "
            err_msg += f"should at least be 1/{exc.sampling_rate} to cover "
            err_msg += "one data sample"
            raise ValueError(err_msg) from exc
    analysis_window = source.block_dur

    if auto_threshold and energy_threshold is None:
        # live input (microphone, stdin) or AudioReader input: calibrate
        # on the first `calibration_dur` seconds of the stream, clamped
        # to `min_energy_threshold`, and replay the calibration audio
        floor = kwargs.get("min_energy_threshold")
        if floor is None:
            floor = DEFAULT_LIVE_ENERGY_FLOOR
        source, energy_threshold = _calibrate_on_reader(
            source,
            threshold_method,
            kwargs.get("calibration_dur", DEFAULT_CALIBRATION_DUR),
            floor,
            kwargs.get("use_channel", kwargs.get("uc")),
        )

    validator = kwargs.get("validator", kwargs.get("val"))
    if validator is None or isinstance(validator, str):
        use_channel = kwargs.get("use_channel", kwargs.get("uc"))
        webrtc_mode = (
            _parse_webrtc_validator(validator)
            if isinstance(validator, str)
            else None
        )
        if webrtc_mode is not None:
            from .validators import WebRTCVADValidator

            validator = WebRTCVADValidator(
                source.sr,
                source.sw,
                source.ch,
                mode=webrtc_mode,
                # webrtc runs one stateful VAD instance, so the energy
                # validator's default "any channel" semantics don't apply
                use_channel=(
                    "mix" if use_channel in (None, "any") else use_channel
                ),
            )
        else:
            # a threshold-method name was already resolved above into a
            # numeric `energy_threshold`
            validator = AudioEnergyValidator(
                energy_threshold,
                source.sw,
                source.ch,
                use_channel=use_channel,
            )
    # Handle deprecated drop_trailing_silence
    if drop_trailing_silence is not None:
        warnings.warn(
            _DROP_TRAILING_SILENCE_DEPRECATION,
            DeprecationWarning,
            stacklevel=2,
        )
        if max_trailing_silence is None:
            max_trailing_silence = 0.0 if drop_trailing_silence else None

    mode = StreamTokenizer.STRICT_MIN_LENGTH if strict_min_dur else 0
    min_length = _duration_to_nb_windows(min_dur, analysis_window, math.ceil)
    if max_dur == float("inf"):
        max_length = float("inf")
    else:
        max_length = _duration_to_nb_windows(
            max_dur, analysis_window, math.floor, _EPSILON
        )
    max_continuous_silence = _duration_to_nb_windows(
        max_silence, analysis_window, math.floor, _EPSILON
    )
    max_leading_silence_frames = _duration_to_nb_windows(
        max_leading_silence, analysis_window, math.floor, _EPSILON
    )
    if max_trailing_silence is not None:
        max_trailing_silence_frames: int | None = _duration_to_nb_windows(
            max_trailing_silence, analysis_window, math.floor, _EPSILON
        )
    else:
        max_trailing_silence_frames = None

    err_msg = "({0} sec.) results in {1} analysis window(s) "
    err_msg += "({1} == {6}({0} / {2})) which is {5} the number "
    err_msg += "of analysis window(s) for 'max_dur' "
    err_msg += "({3} == floor({4} / {2}))"
    if min_length > max_length:
        err_msg = "'min_dur' " + err_msg
        raise ValueError(
            err_msg.format(
                min_dur,
                min_length,
                analysis_window,
                max_length,
                max_dur,
                "higher than",
                "ceil",
            )
        )

    if max_continuous_silence >= max_length:
        err_msg = "'max_silence' " + err_msg
        raise ValueError(
            err_msg.format(
                max_silence,
                max_continuous_silence,
                analysis_window,
                max_length,
                max_dur,
                "higher or equal to",
                "floor",
            )
        )

    tokenizer = StreamTokenizer(
        validator,
        min_length,
        max_length,
        max_continuous_silence,
        mode=mode,
        max_leading_silence=max_leading_silence_frames,
        max_trailing_silence=max_trailing_silence_frames,
    )
    source.open()
    token_gen = tokenizer.tokenize(source, generator=True)

    return _make_region_gen(token_gen, source)


def make_silence(
    duration: float,
    sampling_rate: int = 16000,
    sample_width: int = 2,
    channels: int = 1,
) -> AudioRegion:
    """
    Generate a silence of specified duration.

    Parameters
    ----------
    duration : float
        Duration of silence in seconds.
    sampling_rate : int, optional
        Sampling rate of the audio data, default is 16000.
    sample_width : int, optional
        Number of bytes per audio sample, default is 2.
    channels : int, optional
        Number of audio channels, default is 1.

    Returns
    -------
    AudioRegion
        A "silent" AudioRegion of the specified duration.
    """
    size = round(duration * sampling_rate) * sample_width * channels
    data = b"\0" * size
    region = AudioRegion(data, sampling_rate, sample_width, channels)
    return region


def split_and_join_with_silence(
    input: str | Path | bytes | AudioSource | AudioReader | AudioRegion | None,
    silence_duration: float,
    **kwargs: Any,
) -> AudioRegion:
    """
    Split input audio and join the resulting regions with a specified
    silence duration between them. This can be used to adjust the length of
    silence between audio events, either shortening or lengthening pauses.

    Parameters
    ----------
    input : str, Path, bytes, AudioSource, AudioReader, AudioRegion, or None
        Audio input (see :func:`split` for details).
    silence_duration : float
        Duration of silence in seconds between audio events.

    **kwargs
        Additional parameters forwarded to :func:`split` and
        :class:`AudioReader` (e.g., ``energy_threshold``,
        ``analysis_window``, ``sampling_rate``, ``sample_width``,
        ``channels``, ``audio_format``).

    Returns
    -------
    AudioRegion
        An AudioRegion with the specified between-events silence
        duration. Returns an empty AudioRegion (zero duration, evaluates
        to False) if no audio events are detected.
    """
    regions = list(split(input, **kwargs))
    if regions:
        first = regions[0]
        # create a silence with the same parameters as input audio
        silence = make_silence(silence_duration, first.sr, first.sw, first.ch)
        return silence.join(regions)
    return _empty_audio_region(input, kwargs)


_FIX_PAUSES_FIXED = {"max_dur", "strict_min_dur"}


def fix_pauses(
    input: str | Path | bytes | AudioSource | AudioReader | AudioRegion | None,
    silence_duration: float,
    *,
    min_dur: float = 0.2,
    max_silence: float = 0.3,
    max_leading_silence: float = 0,
    max_trailing_silence: float | None = None,
    **kwargs: Any,
) -> AudioRegion:
    """
    Normalize pauses in audio by replacing them with a fixed duration of
    silence while preserving all detected events regardless of their
    duration.

    This is a convenience wrapper around :func:`split_and_join_with_silence`
    that forces ``max_dur=None`` and ``strict_min_dur=False`` so that events
    are never truncated. The resulting audio contains all detected events
    separated by exactly ``silence_duration`` seconds of silence. Events
    shorter than ``min_dur`` are discarded and will not appear in the output.

    Parameters
    ----------
    input : str, Path, bytes, AudioSource, AudioReader, AudioRegion, or None
        Audio input (see :func:`split` for details).
    silence_duration : float
        Duration of silence in seconds to insert between events.
    min_dur : float, default=0.2
        Minimum duration of a valid audio event in seconds. Events shorter
        than this are discarded and will not appear in the output.
    max_silence : float, default=0.3
        Maximum duration of continuous silence allowed within an audio event
        in seconds.
    max_leading_silence : float, default=0
        Maximum duration in seconds of silence to retain before each event.
    max_trailing_silence : float or None, default=None
        Maximum duration in seconds of trailing silence to retain at the end
        of each event. ``None`` keeps all trailing silence (up to
        `max_silence`); ``0`` drops it entirely. Values larger than
        ``max_silence`` extend collection beyond the event boundary.
        See :func:`split` for full semantics.

    Notes
    -----
    See :func:`split` for descriptions of ``**kwargs`` (audio parameters,
    energy threshold, analysis window, etc.).

    Returns
    -------
    AudioRegion
        An AudioRegion with pauses replaced by ``silence_duration`` seconds
        of silence. Returns an empty AudioRegion (zero duration, evaluates
        to False) if no audio events are detected.

    Raises
    ------
    TypeError
        If ``max_dur`` or ``strict_min_dur`` is passed in ``**kwargs``.

    See Also
    --------
    split_and_join_with_silence : Lower-level function with full control.
    trim : Remove leading and trailing silence only.
    """
    fixed = _FIX_PAUSES_FIXED.intersection(kwargs)
    if fixed:
        names = ", ".join(sorted(fixed))
        raise TypeError(
            f"fix_pauses() does not accept {names}; "
            f"use split_and_join_with_silence() for full control"
        )
    return split_and_join_with_silence(
        input,
        silence_duration,
        min_dur=min_dur,
        max_dur=None,
        max_silence=max_silence,
        max_leading_silence=max_leading_silence,
        max_trailing_silence=max_trailing_silence,
        strict_min_dur=False,
        **kwargs,
    )


def trim(
    input: str | Path | bytes | AudioSource | AudioReader | AudioRegion | None,
    *,
    min_dur: float = 0.2,
    max_silence: float = 0.3,
    max_leading_silence: float = 0,
    max_trailing_silence: float | None = None,
    **kwargs: Any,
) -> AudioRegion:
    """
    Detect audio activity in `input` and return the audio between the start
    of the first detection and the end of the last, removing leading and
    trailing silence.

    For non-AudioRegion inputs (files, microphone, stdin), data is recorded
    as :func:`split` consumes it, so the stream is only read once. This
    makes ``trim`` efficient for live sources where a second pass is
    impossible or expensive.

    Internally, ``max_dur`` is set to ``None`` (events are never truncated)
    and ``strict_min_dur`` is ``False``. Events shorter than `min_dur` are
    ignored when determining the trim boundaries.

    Parameters
    ----------
    input : str, Path, bytes, AudioSource, AudioReader, AudioRegion, or None
        Audio input (see :func:`split` for details).
    min_dur : float, optional, default=0.2
        Minimum duration (in seconds) of a valid audio event. Events
        shorter than this are ignored when determining trim boundaries.
    max_silence : float, optional, default=0.3
        Maximum duration (in seconds) of consecutive silence allowed
        within a single audio event.
    max_leading_silence : float, optional, default=0
        Maximum duration (in seconds) of silence to retain before each
        detected event.
    max_trailing_silence : float or None, optional, default=None
        Maximum duration (in seconds) of trailing silence to keep at the
        end of each detected event. ``None`` keeps all trailing silence
        (up to `max_silence`); ``0`` drops it entirely. Values larger than
        ``max_silence`` extend collection beyond the event boundary.
        See :func:`split` for full semantics.

    Notes
    -----
    See :func:`split` for descriptions of ``**kwargs`` (audio parameters,
    energy threshold, analysis window, etc.).

    Returns
    -------
    AudioRegion
        The trimmed audio region. Returns an empty AudioRegion (zero
        duration) if no audio activity is detected.

    See Also
    --------
    AudioRegion.trim : Trim an in-memory AudioRegion.
    split : Split audio into individual activity regions.
    """
    if isinstance(input, AudioRegion):
        return input.trim(
            min_dur=min_dur,
            max_silence=max_silence,
            max_leading_silence=max_leading_silence,
            max_trailing_silence=max_trailing_silence,
            **kwargs,
        )

    # Wrap input in a recording AudioReader so data is cached as split()
    # consumes it block by block. This avoids a second pass over the source
    # (critical for microphone / stdin where data can't be re-read).
    if not isinstance(input, AudioReader):
        analysis_window = kwargs.get(
            "analysis_window", kwargs.get("aw", DEFAULT_ANALYSIS_WINDOW)
        )
        # automatic thresholding must be resolved before the input is
        # wrapped in an AudioReader (it needs to read the data first);
        # for live input, split() calibrates on the stream instead
        _, auto_threshold, threshold_method = _parse_energy_threshold(kwargs)
        if auto_threshold and not _is_live_input(input):
            params = kwargs.copy()
            params["max_read"] = params.get("max_read", params.get("mr"))
            params["audio_format"] = params.get(
                "audio_format", params.get("fmt")
            )
            input, resolved = _resolve_auto_threshold(
                input, analysis_window, params, threshold_method
            )
            kwargs["energy_threshold"] = resolved
            kwargs["validator"] = None
            kwargs.pop("eth", None)
            kwargs.pop("val", None)
        reader = AudioReader(
            input, block_dur=analysis_window, record=True, **kwargs
        )
    elif input.rewindable:
        reader = input
    else:
        # Non-rewindable AudioReader: re-wrap with record=True so data
        # is cached during the single streaming pass through split().
        reader = AudioReader(input, block_dur=input.block_dur, record=True)

    first = None
    last = None
    for region in split(
        reader,
        min_dur=min_dur,
        max_dur=None,
        max_silence=max_silence,
        max_leading_silence=max_leading_silence,
        max_trailing_silence=max_trailing_silence,
        strict_min_dur=False,
        **kwargs,
    ):
        if first is None:
            first = region
        last = region

    if first is None:
        reader.close()
        return AudioRegion(b"", reader.sr, reader.sw, reader.ch)

    reader.rewind()
    full_region = AudioRegion(reader.data, reader.sr, reader.sw, reader.ch)
    reader.close()
    return full_region.sec[first.start : last.end]  # type: ignore[misc]


def _empty_audio_region(input, kwargs):
    """Return an empty AudioRegion with audio params resolved from *input*."""
    if isinstance(input, (AudioRegion, AudioSource)):
        sr, sw, ch = input.sr, input.sw, input.ch
    elif isinstance(input, (str, Path)):
        source = get_audio_source(input, **kwargs)
        sr, sw, ch = source.sr, source.sw, source.ch
        source.close()
    else:
        sr = kwargs.get("sampling_rate", kwargs.get("sr", 16000))
        sw = kwargs.get("sample_width", kwargs.get("sw", 2))
        ch = kwargs.get("channels", kwargs.get("ch", 1))
    return AudioRegion(b"", sr, sw, ch)


def _duration_to_nb_windows(
    duration, analysis_window, round_fn=round, epsilon=0
):
    """
    Helper function to convert a given duration into a positive integer
    of analysis windows. If `duration / analysis_window` is not an integer,
    the result will be rounded up to the nearest integer. If `duration == 0`,
    returns 0. If `duration < analysis_window`, returns 1.

    Both `duration` and `analysis_window` should be in the same units,
    either seconds or milliseconds.

    Parameters
    ----------
    duration : float
        The given duration in seconds or milliseconds.
    analysis_window : float
        The size of each analysis window, in the same units as `duration`.
    round_fn : callable, optional
        A function for rounding the result, default is `round`.
    epsilon : float, optional
        A small value added before rounding to address floating-point
        precision issues, ensuring accurate rounding for cases like
        `0.3 / 0.1`, where `round_fn=math.floor` would otherwise yield
        an incorrect result.

    Returns
    -------
    nb_windows : int
        The minimum number of `analysis_window` units needed to cover
        `duration`, ensuring `analysis_window * nb_windows >= duration`.
    """

    if duration < 0 or analysis_window <= 0:
        err_msg = "'duration' ({}) must be >= 0 and 'analysis_window' ({}) > 0"
        raise ValueError(err_msg.format(duration, analysis_window))
    if duration == 0:
        return 0
    return int(round_fn(duration / analysis_window + epsilon))


def _make_audio_region(
    data_frames,
    start_frame,
    frame_duration,
    sampling_rate,
    sample_width,
    channels,
):
    """
    Helper to create an :class:`AudioRegion` from tokenization output.

    Parameters
    ----------
    data_frames : list
        List of audio data frames.
    start_frame : int
        Index of the first analysis window.
    frame_duration : float
        Duration of each analysis window in seconds.
    sampling_rate : int
        Sampling rate of the audio data.
    sample_width : int
        Number of bytes per audio sample.
    channels : int
        Number of audio channels.

    Returns
    -------
    AudioRegion
        An AudioRegion with `start` time set to
        ``start_frame * frame_duration``.
    """
    start = start_frame * frame_duration
    data = b"".join(data_frames)
    return AudioRegion(data, sampling_rate, sample_width, channels, start)


def _read_chunks_online(max_read, **kwargs):
    """
    Read audio data from an online blocking source (e.g., a microphone).

    Builds an :class:`AudioRegion` and intercepts `KeyboardInterrupt` to
    stop reading immediately when the exception is raised, making it more
    user-friendly for [i]Python sessions and Jupyter notebooks.

    Parameters
    ----------
    max_read : float
        Maximum duration of audio data to read, in seconds.
    kwargs :
        Additional audio parameters (e.g., `sampling_rate`, `sample_width`,
        and `channels`).
    """
    reader = AudioReader(None, block_dur=0.5, max_read=max_read, **kwargs)
    reader.open()
    data = []
    try:
        while True:
            frame = reader.read()
            if frame is None:
                break
            data.append(frame)
    except KeyboardInterrupt:
        # Stop data acquisition from microphone when pressing
        # Ctrl+C in an [i]python session or a notebook
        pass
    reader.close()
    return (
        b"".join(data),
        reader.sampling_rate,
        reader.sample_width,
        reader.channels,
    )


def _read_offline(input, skip=0, max_read=None, **kwargs):
    """
    Read audio data from an offline source (e.g., file).

    Parameters
    ----------
    input : str, bytes, or AudioSource
        Path to an audio file (if str), a bytes object representing raw
        audio data, or an `AudioSource` to read from directly.
    skip : float, optional, default=0
        Amount of data to skip from the beginning of the audio source, in
        seconds.
    max_read : float, optional, default=None
        Maximum duration of audio data to read, in seconds. Default is None,
        which reads until the end of the stream.
    kwargs :
        Additional audio parameters (e.g., `sampling_rate`, `sample_width`,
        and `channels`).
    """

    audio_source = get_audio_source(input, **kwargs)
    audio_source.open()
    if skip is not None and skip > 0:
        skip_samples = round(skip * audio_source.sampling_rate)
        audio_source.read(skip_samples)
    if max_read is not None:
        if max_read < 0:
            max_read = None
        else:
            max_read = round(max_read * audio_source.sampling_rate)
    data = audio_source.read(max_read)
    audio_source.close()
    return (
        # `read` returns None at end of stream (e.g., `skip` >= input duration)
        data if data is not None else b"",
        audio_source.sampling_rate,
        audio_source.sample_width,
        audio_source.channels,
    )


def _check_convert_index(index, types, err_msg):
    if not isinstance(index, slice) or index.step is not None:
        raise TypeError(err_msg)
    start = index.start if index.start is not None else 0
    stop = index.stop
    for index in (start, stop):
        if index is not None and not isinstance(index, types):
            raise TypeError(err_msg)
    return start, stop


class _SecondsView:
    """
    A view of an :class:`AudioRegion` that supports slicing with time-based
    indices in seconds.
    """

    def __init__(self, region: AudioRegion) -> None:
        self._region = region

    def __getitem__(self, index: slice) -> AudioRegion:
        err_msg = "Slicing AudioRegion by seconds requires indices of type "
        err_msg += "'int' or 'float' without a step (e.g. region.sec[7.5:10])"
        start_s, stop_s = _check_convert_index(index, (int, float), err_msg)
        sr = self._region.sampling_rate
        start_sample = round(start_s * sr)
        stop_sample = None if stop_s is None else round(stop_s * sr)
        return self._region[start_sample:stop_sample]

    @property
    def len(self):
        """
        Return region duration in seconds.
        """
        return self._region.duration


class _MillisView(_SecondsView):
    """A view of an :class:`AudioRegion` that supports slicing with indices
    in milliseconds.
    """

    def __getitem__(self, index):
        err_msg = (
            "Slicing AudioRegion by milliseconds requires indices of type "
        )
        err_msg += "'int' without a step (e.g. region.sec[500:1500])"
        start_ms, stop_ms = _check_convert_index(index, (int), err_msg)
        start_sec = start_ms / 1000
        stop_sec = None if stop_ms is None else stop_ms / 1000
        index = slice(start_sec, stop_sec)
        return super().__getitem__(index)

    def __len__(self):
        """
        Return region duration in milliseconds.
        """
        return round(self._region.duration * 1000)

    @property
    def len(self):
        """
        Return region duration in milliseconds.
        """
        return len(self)


@dataclass(frozen=True)
class AudioRegion(object):
    """
    `AudioRegion` encapsulates raw audio data and provides an interface for
    performing basic audio operations. Use :meth:`AudioRegion.load` or
    :func:`load` to create an `AudioRegion` from various input types.

    Parameters
    ----------
    data : bytes
        Raw audio data as a bytes object.
    sampling_rate : int
        Sampling rate of the audio data.
    sample_width : int
        Number of bytes per audio sample.
    channels : int
        Number of audio channels.
    start : float, optional, default=None
        Optional start time of the region, typically provided by the `split`
        function.
    """

    data: bytes
    sampling_rate: int
    sample_width: int
    channels: int
    start: float | None = field(default=None, repr=None)

    def __post_init__(self) -> None:

        check_audio_data(self.data, self.sample_width, self.channels)
        object.__setattr__(self, "splitp", self.split_and_plot)
        duration = len(self.data) / (
            self.sampling_rate * self.sample_width * self.channels
        )
        object.__setattr__(self, "duration", duration)

        if self.start is not None:
            object.__setattr__(self, "end", self.start + self.duration)
        else:
            object.__setattr__(self, "end", None)

        # `seconds` and `millis` are defined below as @property with docstring
        object.__setattr__(self, "_seconds_view", _SecondsView(self))
        object.__setattr__(self, "_millis_view", _MillisView(self))

        object.__setattr__(self, "sec", self.seconds)
        object.__setattr__(self, "s", self.seconds)
        object.__setattr__(self, "ms", self.millis)

    @classmethod
    def load(
        cls,
        input: str | Path | bytes | AudioSource | None,
        skip: float = 0,
        max_read: float | None = None,
        **kwargs: Any,
    ) -> AudioRegion:
        """
        Create an :class:`AudioRegion` by loading data from `input`.

        See :func:`load` for a full description of parameters.

        Returns
        -------
        region : AudioRegion
            An AudioRegion instance created from the specified input data.

        Raises
        ------
        ValueError
            Raised if `input` is None and either `skip` is not 0 or `max_read`
            is None.
        """

        if input is None:
            if skip > 0:
                raise ValueError(
                    "'skip' should be 0 when reading from microphone"
                )
            if max_read is None or max_read < 0:
                raise ValueError(
                    "'max_read' should not be None when reading from "
                    "microphone"
                )
            data, sampling_rate, sample_width, channels = _read_chunks_online(
                max_read, **kwargs
            )
        else:
            data, sampling_rate, sample_width, channels = _read_offline(
                input, skip=skip, max_read=max_read, **kwargs
            )

        return cls(data, sampling_rate, sample_width, channels)

    @property
    def seconds(self) -> _SecondsView:
        """
        A view to slice audio region by seconds using
        ``region.seconds[start:end]``.
        """
        return self._seconds_view

    @property
    def millis(self) -> _MillisView:
        """A view to slice audio region by milliseconds using
        ``region.millis[start:end]``."""
        return self._millis_view

    @property
    def sr(self) -> int:
        """Sampling rate of audio data, alias for `sampling_rate`."""
        return self.sampling_rate

    @property
    def sw(self) -> int:
        """Number of bytes per sample, alias for `sample_width`."""
        return self.sample_width

    @property
    def ch(self) -> int:
        """Number of channels of audio data, alias for `channels`."""
        return self.channels

    def play(
        self,
        progress_bar: bool = False,
        player: Any = None,
        **progress_bar_kwargs: Any,
    ) -> None:
        """
        Play the audio region.

        Parameters
        ----------
        progress_bar : bool, optional, default=False
            Whether to display a progress bar during playback. Requires `tqdm`,
            if not installed, no progress bar will be shown.
        player : AudioPlayer, optional, default=None
            Audio player to use for playback. If None (default), a new player is
            obtained via `player_for()`.
        progress_bar_kwargs : dict, optional
            Additional keyword arguments to pass to the `tqdm` progress bar
            (e.g., `leave=False` to clear the bar from the screen upon completion).
        """

        if player is None:
            player = player_for(self)
        player.play(self.data, progress_bar=progress_bar, **progress_bar_kwargs)

    def save(
        self,
        filename: str | Path,
        audio_format: str | None = None,
        exists_ok: bool = True,
        **audio_parameters: Any,
    ) -> str | Path:
        """
        Save the audio region to a file.

        For raw and wav formats, the region's audio parameters are used as-is.
        For compressed formats (mp3, ogg, flac, etc.), ffmpeg is used as the
        encoding backend.

        When ``audio_codec``, ``audio_bitrate``, ``audio_quality``, or
        ``ffmpeg_extra_args`` are provided, they are forwarded to ffmpeg to
        control the encoding.

        Parameters
        ----------
        filename : str or Path
            Path to the output audio file. If a string, it may include
            ``{start}``, ``{end}``, and ``{duration}`` placeholders. Regions
            created by :meth:`split` contain ``start`` and ``end`` attributes
            that can be used to format the filename, as shown in the example.
        audio_format : str, optional, default=None
            Format used to save the audio data (e.g., "wav", "mp3", "ogg",
            "flac"). If None (default), the format is inferred from the file
            extension. If the filename has no extension, the audio is saved as
            a raw (headerless) audio file.
        exists_ok : bool, optional, default=True
            If True, overwrite the file if it already exists. If False, raise
            an `IOError` if the file exists.
        audio_codec : str, optional
            ffmpeg encoder to use (e.g., ``"libmp3lame"``, ``"libopus"``,
            ``"aac"``). If not provided, ffmpeg picks the default codec for the
            output format.
        audio_bitrate : str, optional
            Target audio bitrate (e.g., ``"128k"``, ``"192k"``, ``"320k"``).
        audio_quality : str, optional
            Quality level for VBR encoding. Interpretation depends on the codec
            (e.g., ``"2"`` for libmp3lame VBR, ``"0"`` for best quality).
        ffmpeg_extra_args : list of str, optional
            Additional ffmpeg output arguments passed directly to the ffmpeg
            command line (e.g., ``["-cutoff", "20000"]``).

        Returns
        -------
        file : str
            The output filename with placeholders filled in.

        Raises
        ------
        IOError
            If `filename` exists and `exists_ok` is False.

        Examples
        --------
        Create an AudioRegion, specifying `start`. The `end` will be computed
        based on `start` and the region's duration.

        >>> region = AudioRegion(b'\0' * 2 * 24000,
        >>>                      sampling_rate=16000,
        >>>                      sample_width=2,
        >>>                      channels=1,
        >>>                      start=2.25)
        >>> region
        <AudioRegion(duration=1.500, sampling_rate=16000, sample_width=2, channels=1)>

        >>> assert region.end == 3.75
        >>> assert region.save('audio_{start}-{end}.wav') == "audio_2.25-3.75.wav"
        >>> filename = region.save('audio_{start:.3f}-{end:.3f}_{duration:.3f}.wav')
        >>> assert filename == "audio_2.250-3.750_1.500.wav"

        Save as MP3 with a specific bitrate:

        >>> region.save("output.mp3", audio_bitrate="192k")

        Save as OGG with a specific codec:

        >>> region.save("output.ogg", audio_codec="libopus", audio_bitrate="64k")
        """

        if isinstance(filename, Path):
            if not exists_ok and filename.exists():
                raise FileExistsError(
                    "file '{filename}' exists".format(filename=str(filename))
                )
        if isinstance(filename, str):
            filename = filename.format(
                duration=self.duration,
                start=self.start,
                end=self.end,
            )
            if not exists_ok and os.path.exists(filename):
                raise FileExistsError(
                    "file '{filename}' exists".format(filename=filename)
                )
        to_file(
            self.data,
            filename,
            audio_format,
            sr=self.sr,
            sw=self.sw,
            ch=self.ch,
            **audio_parameters,
        )
        return filename

    def split(
        self,
        *,
        min_dur: float = 0.2,
        max_dur: float | None = 5,
        max_silence: float = 0.3,
        max_leading_silence: float = 0,
        max_trailing_silence: float | None = None,
        drop_trailing_silence: bool | None = None,
        strict_min_dur: bool = False,
        **kwargs: Any,
    ) -> Generator[AudioRegion, None, None]:
        """
        Split this audio region into smaller regions based on audio activity.

        See :func:`split` for parameter descriptions.

        Yields
        ------
        AudioRegion
            Generator yielding detected :class:`AudioRegion` instances.
        """
        if kwargs.get("max_read", kwargs.get("mr")) is not None:
            warn_msg = "'max_read' (or 'mr') should not be used with "
            warn_msg += "AudioRegion.split_and_plot(). You should rather "
            warn_msg += "slice audio region before calling this method"
            raise RuntimeWarning(warn_msg)
        if self.duration > 3600:
            warn_msg = "This audio region is longer than one hour. "
            warn_msg += "Consider using auditok.split() on the original "
            warn_msg += "file for a potentially faster and less memory "
            warn_msg += "intensive processing"
            warnings.warn(warn_msg, stacklevel=2)
        if drop_trailing_silence is not None:
            warnings.warn(
                _DROP_TRAILING_SILENCE_DEPRECATION,
                DeprecationWarning,
                stacklevel=2,
            )
            if max_trailing_silence is None:
                max_trailing_silence = 0.0 if drop_trailing_silence else None
        return split(
            self,
            min_dur=min_dur,
            max_dur=max_dur,
            max_silence=max_silence,
            max_leading_silence=max_leading_silence,
            max_trailing_silence=max_trailing_silence,
            strict_min_dur=strict_min_dur,
            **kwargs,
        )

    def trim(
        self,
        *,
        min_dur: float = 0.2,
        max_silence: float = 0.3,
        max_leading_silence: float = 0,
        max_trailing_silence: float | None = None,
        **kwargs: Any,
    ) -> AudioRegion:
        """
        Remove leading and trailing silence from this audio region.

        Detects audio activity using :meth:`split`, then returns the slice
        from the start of the first detection to the end of the last
        detection. All audio between detections (including internal silence)
        is preserved.

        Internally, ``max_dur`` is set to ``None`` (events are never
        truncated) and ``strict_min_dur`` is ``False``. Events shorter
        than `min_dur` are ignored when determining the trim boundaries.

        Parameters
        ----------
        min_dur : float, optional, default=0.2
            Minimum duration (in seconds) of a valid audio event. Events
            shorter than this are ignored when determining trim boundaries.
        max_silence : float, optional, default=0.3
            Maximum duration (in seconds) of consecutive silence allowed
            within a single audio event.
        max_leading_silence : float, optional, default=0
            Maximum duration (in seconds) of silence to retain before each
            detected event.
        max_trailing_silence : float or None, optional, default=None
            Maximum duration (in seconds) of trailing silence to keep at
            the end of each detected event. ``None`` keeps all trailing
            silence (up to `max_silence`); ``0`` drops it entirely. Values
            larger than ``max_silence`` extend collection beyond the event
            boundary. See :func:`split` for full semantics.

        Notes
        -----
        See :func:`split` for descriptions of ``**kwargs`` (energy
        threshold, analysis window, etc.).

        Returns
        -------
        AudioRegion
            A new AudioRegion with leading and trailing silence removed.
            Returns an empty AudioRegion (zero duration) if no audio activity
            is detected, so the result can always be used for joining,
            concatenation, etc.

        See Also
        --------
        split : Split audio into individual activity regions.
        """
        first = None
        last = None
        for region in self.split(
            min_dur=min_dur,
            max_dur=None,
            max_silence=max_silence,
            max_leading_silence=max_leading_silence,
            max_trailing_silence=max_trailing_silence,
            strict_min_dur=False,
            **kwargs,
        ):
            if first is None:
                first = region
            last = region
        if first is None:
            return AudioRegion(b"", self.sr, self.sw, self.ch)
        return self.sec[first.start : last.end]  # type: ignore[misc]

    def plot(
        self,
        scale_signal: bool = True,
        show: bool = True,
        figsize: tuple[float, float] | None = None,
        save_as: str | None = None,
        dpi: int = 120,
        theme: str | dict[str, Any] = "auditok",
    ) -> None:
        """
        Plot the audio region with one subplot per channel.

        Parameters
        ----------
        scale_signal : bool, optional, default=True
            If True, scale the signal by subtracting its mean and dividing by its
            standard deviation before plotting.
        show : bool, optional, default=False
            Whether to display the plot immediately after the function call.
        figsize : tuple, optional, default=None
            Width and height of the figure, passed to `matplotlib`.
        save_as : str, optional, default=None
            If specified, save the plot to the given filename.
        dpi : int, optional, default=120
            Dots per inch (DPI) for the plot, passed to `matplotlib`.
        theme : str or dict, optional, default="auditok"
            Plot theme to use. Only the "auditok" theme is currently implemented.
            To define a custom theme, refer to
            :attr:`auditok.plotting.AUDITOK_PLOT_THEME`.
        """

        plot(
            self,
            scale_signal=scale_signal,
            show=show,
            figsize=figsize,
            save_as=save_as,
            dpi=dpi,
            theme=theme,
        )

    def split_and_plot(
        self,
        *,
        min_dur: float = 0.2,
        max_dur: float | None = 5,
        max_silence: float = 0.3,
        max_leading_silence: float = 0,
        max_trailing_silence: float | None = None,
        drop_trailing_silence: bool | None = None,
        strict_min_dur: bool = False,
        scale_signal: bool = True,
        show: bool = True,
        figsize: tuple[float, float] | None = None,
        save_as: str | None = None,
        dpi: int = 120,
        theme: str | dict[str, Any] = "auditok",
        interactive: bool = False,
        **kwargs: Any,
    ) -> list[AudioRegion]:
        """
        Split the audio region, then plot the signal and detected regions.

        When ``interactive=True`` and running inside a Jupyter notebook, an
        HTML5 widget with a Canvas waveform is displayed instead of a
        matplotlib figure.  Clicking on a highlighted detection plays that
        event in the browser via the Web Audio API.  If not running in a
        notebook, the matplotlib plot is used as a fallback.

        Alias
        -----
        :meth:`splitp`

        Parameters
        ----------
        interactive : bool, optional, default=False
            If True and running inside a Jupyter notebook, display an
            interactive HTML/Canvas/WebAudio widget instead of a matplotlib
            plot.  Falls back to matplotlib when not in a notebook.

        Notes
        -----
        Refer to :func:`split` for a detailed description of split
        parameters, and to :meth:`plot` for plot-specific parameters.
        """
        if drop_trailing_silence is not None:
            warnings.warn(
                _DROP_TRAILING_SILENCE_DEPRECATION,
                DeprecationWarning,
                stacklevel=2,
            )
            if max_trailing_silence is None:
                max_trailing_silence = 0.0 if drop_trailing_silence else None
        regions: list[AudioRegion] = list(
            self.split(
                min_dur=min_dur,
                max_dur=max_dur,
                max_silence=max_silence,
                max_leading_silence=max_leading_silence,
                max_trailing_silence=max_trailing_silence,
                strict_min_dur=strict_min_dur,
                **kwargs,
            )
        )
        eth = kwargs.get(
            "energy_threshold", kwargs.get("eth", DEFAULT_ENERGY_THRESHOLD)
        )

        if interactive:
            from .widget import _in_notebook, display_interactive

            if _in_notebook():
                display_interactive(
                    self,
                    regions,
                    energy_threshold=eth,
                )
                return regions

        detections = ((reg.start, reg.end) for reg in regions)
        plot(
            self,
            scale_signal=scale_signal,
            detections=detections,
            energy_threshold=eth,
            show=show,
            figsize=figsize,
            save_as=save_as,
            dpi=dpi,
            theme=theme,
        )
        return regions

    def _check_other_parameters(self, other):
        if other.sr != self.sr:
            raise AudioParameterError(
                "Can only concatenate AudioRegions of the same "
                "sampling rate ({} != {})".format(self.sr, other.sr)
            )
        if other.sw != self.sw:
            raise AudioParameterError(
                "Can only concatenate AudioRegions of the same "
                "sample width ({} != {})".format(self.sw, other.sw)
            )
        if other.ch != self.ch:
            raise AudioParameterError(
                "Can only concatenate AudioRegions of the same "
                "number of channels ({} != {})".format(self.ch, other.ch)
            )

    def _check_iter_others(self, others):
        for other in others:
            self._check_other_parameters(other)
            yield other

    def join(self, others: Iterable[AudioRegion]) -> AudioRegion:
        """Join this audio region with an iterable of other AudioRegions."""
        data = self.data.join(
            bytes(other) for other in self._check_iter_others(others)
        )
        return AudioRegion(data, self.sr, self.sw, self.ch)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self.numpy()
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        if copy:
            arr = arr.copy()
        return arr

    def numpy(self) -> np.ndarray:
        """Audio region a 2D numpy array of shape (n_channels, n_samples)."""
        return to_array(self.data, self.sample_width, self.channels)

    def __len__(self) -> int:
        """
        Return region length in number of samples.
        """
        return len(self.data) // (self.sample_width * self.channels)

    @property
    def len(self) -> int:
        """
        Return the length of the audio region in number of samples.
        """

        return len(self)

    def __bytes__(self) -> bytes:
        return self.data

    def __str__(self) -> str:
        return (
            "AudioRegion(duration={:.3f}, "
            "sampling_rate={}, sample_width={}, channels={})".format(
                self.duration, self.sr, self.sw, self.ch
            )
        )

    def __repr__(self) -> str:
        return "<{}>".format(str(self))

    def _repr_html_(self) -> str:
        """Rich HTML representation for Jupyter notebooks.

        Returns an HTML5 audio player with the audio data embedded as a
        base64-encoded WAV, letting users play detected audio events directly
        in the browser.
        """
        import base64
        import io
        import wave

        data, sample_width = self.data, self.sw
        if sample_width == 4:
            # browsers don't reliably decode float32 WAV; serve int16
            samples = np.frombuffer(data, dtype=np.float32)
            samples = np.clip(samples, -1.0, 1.0) * 32767
            data = samples.astype("<i2").tobytes()
            sample_width = 2

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setframerate(self.sr)
            wf.setsampwidth(sample_width)
            wf.setnchannels(self.ch)
            wf.writeframes(data)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        src = f"data:audio/wav;base64,{b64}"

        if self.start is not None:
            time_info = " | {:.3f}s — {:.3f}s".format(self.start, self.end)
        else:
            time_info = ""
        label = (
            "<small>"
            "<b>AudioRegion</b> "
            "{:.3f}s{} "
            "({} Hz, {}‑bit, {} ch)"
            "</small>".format(
                self.duration,
                time_info,
                self.sr,
                self.sw * 8,
                self.ch,
            )
        )
        return (
            '<div style="margin:4px 0">'
            "{label}<br>"
            '<audio controls preload="auto" style="margin-top:2px">'
            '<source src="{src}" type="audio/wav">'
            "</audio>"
            "</div>"
        ).format(label=label, src=src)

    def __add__(self, other: AudioRegion) -> AudioRegion:
        """
        Concatenate this audio region with `other`, returning a new region.

        Both regions must have the same sampling rate, sample width, and number
        of channels. If they differ, a `ValueError` is raised.
        """

        if not isinstance(other, AudioRegion):
            raise TypeError(
                "Can only concatenate AudioRegion, "
                'not "{}"'.format(type(other))
            )
        self._check_other_parameters(other)
        data = self.data + other.data
        return AudioRegion(data, self.sr, self.sw, self.ch)

    def __radd__(self, other: AudioRegion | int) -> AudioRegion:
        """
        Concatenate `other` with this audio region.

        Parameters
        ----------
        other : AudioRegion or int
            An `AudioRegion` with the same audio parameters as this region, or
            `0` to enable concatenating multiple regions using `sum`.

        Returns
        -------
        AudioRegion
            A new `AudioRegion` representing the concatenation result.
        """
        if other == 0:
            return self
        return other.add(self)

    def __mul__(self, n: int) -> AudioRegion:
        if not isinstance(n, int):
            err_msg = "Can't multiply AudioRegion by a non-int of type '{}'"
            raise TypeError(err_msg.format(type(n)))
        data = self.data * n
        return AudioRegion(data, self.sr, self.sw, self.ch)

    def __rmul__(self, n: int) -> AudioRegion:
        return self * n

    def __truediv__(self, n: int) -> list[AudioRegion]:
        if not isinstance(n, int) or n <= 0:
            raise TypeError("AudioRegion can only be divided by a positive int")
        samples_per_sub_region, rest = divmod(len(self), n)
        onset = 0
        sub_regions = []
        while onset < len(self):
            offset = 0
            if rest > 0:
                offset = 1
                rest -= 1
            offset += onset + samples_per_sub_region
            sub_regions.append(self[onset:offset])
            onset = offset
        return sub_regions

    def __eq__(self, other: object) -> bool:
        if other is self:
            return True
        if not isinstance(other, AudioRegion):
            return False
        return (
            (self.data == other.data)
            and (self.sr == other.sr)
            and (self.sw == other.sw)
            and (self.ch == other.ch)
        )

    def __getitem__(self, index: slice) -> AudioRegion:
        err_msg = "Slicing AudioRegion by samples requires indices of type "
        err_msg += "'int' without a step (e.g. region.sec[1600:3200])"
        start_sample, stop_sample = _check_convert_index(index, (int), err_msg)

        bytes_per_sample = self.sample_width * self.channels
        len_samples = len(self.data) // bytes_per_sample

        if start_sample < 0:
            start_sample = max(start_sample + len_samples, 0)
        onset = start_sample * bytes_per_sample

        if stop_sample is not None:
            if stop_sample < 0:
                stop_sample = max(stop_sample + len_samples, 0)
            offset = index.stop * bytes_per_sample
        else:
            offset = None

        data = self.data[onset:offset]
        return AudioRegion(data, self.sr, self.sw, self.ch)
