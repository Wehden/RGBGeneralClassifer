"""HTTP acceptance boundaries for existing API-06/API-08; no physical devices."""
from uuid import uuid4

import pytest
from test_local import local  # noqa: F401 - shared synthetic API fixture


@pytest.mark.parametrize('path', ['frame', 'calibration', 'color/snapshot.jpg', 'depth/raw.png', 'detections'])
def test_pinned_camera_http_error_boundaries(local, path):
    *_, app = local
    client = app.test_client()
    assert client.get('/api/camera/' + path + '?frame_id=invalid').status_code == 400
    assert client.get('/api/camera/' + path + '?frame_id=' + str(uuid4())).status_code == 410


def test_camera_http_reads_and_rejected_capture_do_not_queue_model_calls(local):
    store, _, frame, _, _, app = local
    client = app.test_client()
    def counts():
        with store.connection() as db:
            return tuple(db.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0]
                         for table in ('observations', 'jobs', 'attempts'))
    before = counts()
    for path in ('status', 'frame', 'color/snapshot.jpg', 'depth/raw.png'):
        response = client.get('/api/camera/' + path + '?frame_id=' + frame.id)
        assert response.status_code == 200
        response.close()
    assert client.post('/api/camera/observations', json={'frame_id': 'invalid'}).status_code == 400
    assert client.post('/api/camera/observations', json={'frame_id': str(uuid4())}).status_code == 410
    assert counts() == before
