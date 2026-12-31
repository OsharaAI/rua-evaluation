#!/usr/bin/env python3
"""v3/livekit_inference.py for PersonaPlex: the same headless "user" (stream input.wav into the
room, record the agent's audio into a buffer as long as the input), with two changes:

  ready gate  upstream streams 2 s after publishing, whether or not the agent is there. The
              PersonaPlex session only goes live after the server has read the voice prompt and
              the system prompt (12 tool schemas, ~1000 frames), and the plugin drops audio until
              then, so the start of the question would be lost. Here the clip starts only once
              the agent sets fdb_ready=1 (pp_agent.py), up to --ready-timeout.
  drift       agent audio is written sequentially, as upstream does (so every provider is
              measured the same way); CAPTURE_DRIFT_S reports how far the written audio ended
              up from wall-clock time, so a receive stream that skips or stalls shows up.

Prints for run_v3.py: STREAM_START_TIME, READY_WAIT_S, CAPTURE_WRITTEN_S, CAPTURE_DRIFT_S.

    python lk_client.py -i input.wav -o output.wav --room fdbv3-all12-travel_identity-ab12cd34
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v3"))
from livekit_inference import (CAPTURE_SAMPLE_RATE, CHUNK_DURATION_MS, PUBLISH_SAMPLE_RATE,  # noqa: E402
                               SAMPLE_WIDTH, log, read_wav_pcm16, write_wav)
from livekit import api, rtc  # noqa: E402

READY_ATTR = "fdb_ready"


async def wait_ready(room: rtc.Room, timeout: float) -> float:
    """Seconds until a remote participant (the agent) has fdb_ready=1."""
    t0 = time.time()
    done = asyncio.Event()
    failed: list[str] = []

    def check(p: rtc.RemoteParticipant) -> None:
        v = p.attributes.get(READY_ATTR)
        if v == "1":
            done.set()
        elif v:
            failed.append(f"{p.identity}: {READY_ATTR}={v}")
            done.set()

    room.on("participant_attributes_changed", lambda _changed, p: check(p))
    room.on("participant_connected", check)
    for p in room.remote_participants.values():
        check(p)
    await asyncio.wait_for(done.wait(), timeout=timeout)
    if failed:
        raise RuntimeError(f"agent not ready ({failed[0]}); see logs/agent_rooms.jsonl")
    return time.time() - t0


async def run(input_wav: str, output_wav: str, room_name: str, ready_timeout: float):
    import os
    url = os.getenv("LIVEKIT_URL")
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")
    if not all([url, api_key, api_secret]):
        raise RuntimeError("Set LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET")

    pcm_data, src_rate, src_channels = read_wav_pcm16(input_wav, PUBLISH_SAMPLE_RATE)
    duration_sec = len(pcm_data) // SAMPLE_WIDTH / src_rate
    log.info("Input: %s (%.2fs)", input_wav, duration_sec)

    token = (api.AccessToken(api_key, api_secret)
             .with_identity("wav-file-user").with_name("WAV File User")
             .with_grants(api.VideoGrants(room_join=True, room=room_name)).to_jwt())

    target_samples = int(duration_sec * CAPTURE_SAMPLE_RATE)
    output_buf = np.zeros(target_samples, dtype=np.int16)
    write_pos = 0
    recording_started = asyncio.Event()
    recording_stop = asyncio.Event()
    room = rtc.Room()
    receiving_task: asyncio.Task | None = None

    async def _receive_agent_audio(track: rtc.Track):
        nonlocal write_pos
        # Open the stream only when the recording starts. An AudioStream queues every frame from
        # its creation (unbounded queue), so one opened at subscription hands the recorder the
        # whole ready wait (12-90 s of silence) first: the agent's audio lands that much late and
        # its end is cut off (the 2026-11-02 run; upstream waits only a fixed 2 s).
        await recording_started.wait()
        stream = rtc.AudioStream(track, sample_rate=CAPTURE_SAMPLE_RATE, num_channels=1)
        try:
            while not recording_stop.is_set():
                try:
                    ev = await asyncio.wait_for(stream.__anext__(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                except StopAsyncIteration:
                    break
                samples = np.frombuffer(bytes(ev.frame.data), dtype=np.int16)
                n = min(len(samples), target_samples - write_pos)
                if n <= 0:
                    break
                output_buf[write_pos:write_pos + n] = samples[:n]
                write_pos += n
        finally:
            await stream.aclose()

    @room.on("track_subscribed")
    def on_track_subscribed(track, publication, participant):
        nonlocal receiving_task
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            log.info("Subscribed to audio from %s", participant.identity)
            receiving_task = asyncio.create_task(_receive_agent_audio(track))

    await room.connect(url, token, options=rtc.RoomOptions(auto_subscribe=True))
    log.info("Connected to %s, waiting for the agent to be ready ...", room_name)

    source = rtc.AudioSource(src_rate, src_channels)
    track = rtc.LocalAudioTrack.create_audio_track("wav-input", source)
    opts = rtc.TrackPublishOptions()
    opts.source = rtc.TrackSource.SOURCE_MICROPHONE
    await room.local_participant.publish_track(track, opts)

    ready_wait = await wait_ready(room, ready_timeout)
    print(f"READY_WAIT_S: {ready_wait:.3f}", flush=True)
    await asyncio.sleep(0.5)        # let the subscription settle, as upstream's fixed wait does

    samples_per_chunk = src_rate * CHUNK_DURATION_MS // 1000
    chunk_bytes = samples_per_chunk * src_channels * SAMPLE_WIDTH
    stream_start_time = time.time()
    print(f"STREAM_START_TIME: {stream_start_time}", flush=True)
    recording_started.set()

    # Paced against the clock (upstream sleeps 20 ms after each chunk, so it runs slow by the
    # capture_frame time); the clip reaches the model in real time.
    offset, k = 0, 0
    while offset < len(pcm_data):
        chunk = pcm_data[offset:offset + chunk_bytes]
        await source.capture_frame(rtc.AudioFrame(
            data=chunk, sample_rate=src_rate, num_channels=src_channels,
            samples_per_channel=len(chunk) // (SAMPLE_WIDTH * src_channels)))
        offset += chunk_bytes
        k += 1
        await asyncio.sleep(max(0.0, stream_start_time + k * CHUNK_DURATION_MS / 1000 - time.time()))

    silence = b"\x00" * chunk_bytes          # trailing silence, as upstream
    for _ in range(1500 // CHUNK_DURATION_MS):
        await source.capture_frame(rtc.AudioFrame(
            data=silence, sample_rate=src_rate, num_channels=src_channels,
            samples_per_channel=samples_per_chunk))
        await asyncio.sleep(CHUNK_DURATION_MS / 1000)

    remaining = duration_sec - (time.time() - stream_start_time)
    if remaining > 0:
        await asyncio.sleep(remaining)
    elapsed = time.time() - stream_start_time
    recording_stop.set()
    if receiving_task and not receiving_task.done():
        await asyncio.sleep(0.1)
        if not receiving_task.done():
            receiving_task.cancel()
            try:
                await receiving_task
            except asyncio.CancelledError:
                pass

    written = write_pos / CAPTURE_SAMPLE_RATE
    print(f"CAPTURE_WRITTEN_S: {written:.3f}", flush=True)
    print(f"CAPTURE_DRIFT_S: {min(elapsed, duration_sec) - written:.3f}", flush=True)
    write_wav(output_wav, output_buf.tobytes(), CAPTURE_SAMPLE_RATE, 1)
    log.info("Saved %s (%.2fs written of %.2fs)", output_wav, written, duration_sec)
    await room.disconnect()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("-i", "--input", required=True)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--room", required=True)
    p.add_argument("--ready-timeout", type=float, default=240.0)
    a = p.parse_args()
    asyncio.run(run(a.input, a.output, a.room, a.ready_timeout))


if __name__ == "__main__":
    main()
