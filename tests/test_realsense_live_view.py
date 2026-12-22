"""Preview freshness and loopback HTTP tests; no USB or robot connections."""
import json
from pathlib import Path
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from realsense_live_view import LiveFrames, create_server, depth_preview


def test_no_stale_frame_is_reported_as_live():
    state = LiveFrames(threading.Event())
    assert not state.status()['ok']
    assert state.latest()[1] is None
    state.publish(b'jpeg', {'serial': 'test'})
    assert state.status()['ok']
    assert state.latest() == (1, b'jpeg')
    state.received_at = time.monotonic() - 3
    assert not state.status()['ok']
    assert state.latest()[1] is None


def test_error_and_stop_hide_old_frame():
    state = LiveFrames(threading.Event())
    state.publish(b'jpeg', {})
    state.fail('USB disconnected')
    assert not state.status()['ok']
    assert state.latest()[1] is None
    state.publish(b'new jpeg', {})
    assert state.status()['ok']
    state.stop.set()
    assert not state.status()['ok']
    assert state.latest()[1] is None


def test_invalid_depth_is_black():
    depth = np.array([[0, 200, 1000, 65535]], dtype=np.uint16)
    image = depth_preview(depth, .001)
    assert image.shape == (1, 4, 3)
    assert not image[0, 0].any()
    assert image[0, 2].any()


def test_loopback_http_reports_frames_and_rejects_cross_origin_stop():
    state = LiveFrames(threading.Event())
    server = create_server(state, 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        assert server.server_address[0] == '127.0.0.1'
        with urlopen(base + '/status') as response:
            assert not json.load(response)['ok']
        with pytest.raises(HTTPError) as stale:
            urlopen(base + '/frame.jpg')
        assert stale.value.code == 503
        with pytest.raises(HTTPError) as stale_stream:
            urlopen(base + '/stream.mjpg')
        assert stale_stream.value.code == 503
        state.publish(b'jpeg-test', {'serial': 'test'})
        with urlopen(base + '/frame.jpg') as response:
            assert response.read() == b'jpeg-test'
            assert response.headers['Cache-Control'] == 'no-store'
        with urlopen(base + '/stream.mjpg', timeout=5) as response:
            assert b'jpeg-test' in response.read()
        request = Request(base + '/stop', method='POST', headers={'Origin': 'http://untrusted.example'})
        with pytest.raises(HTTPError) as denied:
            urlopen(request)
        assert denied.value.code == 403
        assert not state.stop.is_set()
        with urlopen(Request(base + '/stop', method='POST')) as response:
            assert json.load(response)['stopped']
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert state.stop.is_set()
    finally:
        state.stop.set()
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)


def test_color_endpoint_uses_nearest_original_rgb_and_timestamp_headers():
    state = LiveFrames(threading.Event())
    server = create_server(state, 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        state.publish(b'combined', {}, color_jpeg=b'color-one', timestamp_s=100.,
                      device_timestamp_ms=123.)
        state.publish(b'combined-new', {}, color_jpeg=b'color-two', timestamp_s=100.1,
                      device_timestamp_ms=223.)
        with urlopen(base + '/color.jpg?timestamp_s=100.02') as response:
            assert response.read() == b'color-one'
            assert float(response.headers['X-Capture-Timestamp']) == 100.
            assert int(response.headers['X-Frame-Number']) == 1
            assert float(response.headers['X-Device-Timestamp-Ms']) == 123.
            assert response.headers['Cache-Control'] == 'no-store'
        with urlopen(base + '/color.jpg') as response:
            assert response.read() == b'color-two'
        with urlopen(base + '/status') as response:
            assert json.load(response)['color_recording_api_version'] == 1
        for target in ('nan', 'inf', 'bad'):
            with pytest.raises(HTTPError) as invalid:
                urlopen(base + '/color.jpg?timestamp_s=' + target)
            assert invalid.value.code == 400
        state.fail('disconnected')
        assert state.color_frame() is None
        with pytest.raises(HTTPError) as unavailable:
            urlopen(base + '/color.jpg')
        assert unavailable.value.code == 503
        state.publish(b'combined', {}, color_jpeg=b'rgb')
        state.received_at = time.monotonic() - 3
        assert state.color_frame() is None
    finally:
        state.stop.set()
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
