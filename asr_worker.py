#!/usr/bin/env python3
"""Experimental standalone worker for SenseVoice inside an OmniRice bundle."""
import argparse
import base64
import ctypes
import io
import json
import os
import sys
import wave


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--bridge', required=True)
    parser.add_argument('--runtime', required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    bridge = ctypes.CDLL(args.bridge, mode=ctypes.RTLD_GLOBAL)
    bridge.aiko_extract_sensevoice.argtypes = [ctypes.c_char_p]
    bridge.aiko_extract_sensevoice.restype = ctypes.c_int
    fd = bridge.aiko_extract_sensevoice(os.fsencode(args.bundle))
    if fd < 0:
        raise RuntimeError('Could not extract SenseVoice from bundle')
    runtime = ctypes.CDLL(args.runtime)
    runtime.omnirice_sensevoice_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    runtime.omnirice_sensevoice_load.restype = ctypes.c_void_p
    runtime.omnirice_sensevoice_run.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int]
    runtime.omnirice_sensevoice_run.restype = ctypes.c_void_p
    runtime.omnirice_sensevoice_result_free.argtypes = [ctypes.c_void_p]
    runtime.omnirice_sensevoice_free.argtypes = [ctypes.c_void_p]
    context = runtime.omnirice_sensevoice_load(os.fsencode(f'/proc/self/fd/{fd}'), args.threads)
    if not context:
        raise RuntimeError('Could not load SenseVoice')
    print(json.dumps({'status': 'ok', 'sensevoice': 'ok'}), flush=True)
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request.get('op') != 'asr':
                    raise ValueError('Unsupported operation')
                with wave.open(io.BytesIO(base64.b64decode(request['audio'], validate=True)), 'rb') as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                        raise ValueError('Expected 16 kHz mono 16-bit WAV')
                    pcm = wav.readframes(wav.getnframes())
                samples = (ctypes.c_int16 * (len(pcm) // 2)).from_buffer_copy(pcm)
                result = runtime.omnirice_sensevoice_run(context, samples, len(samples), request.get('language', 'auto').encode(), args.threads)
                if not result:
                    raise RuntimeError('SenseVoice recognition failed')
                try:
                    raw = ctypes.string_at(result).decode('utf-8')
                finally:
                    runtime.omnirice_sensevoice_result_free(result)
                # Match the main OmniRice worker's segment-prefixed protocol.
                response = {'raw': '[0] ' + raw}
            except Exception as exc:
                response = {'error': str(exc)}
            print(json.dumps(response, ensure_ascii=False), flush=True)
    finally:
        runtime.omnirice_sensevoice_free(context)
        os.close(fd)


if __name__ == '__main__':
    main()
