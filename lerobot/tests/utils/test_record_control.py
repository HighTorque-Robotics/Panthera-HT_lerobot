import json
import socket
import time

from lerobot.utils.record_control import RecordControlServer


def test_record_control_server_routes_episode_commands(tmp_path):
    path = tmp_path / "record-control.sock"
    server = RecordControlServer(str(path))
    server.start()
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.connect(str(path))
    try:
        server.announce_ready()
        assert json.loads(client.recv(4096).decode().strip())["status"] == "ready"
        client.sendall(b'{"command":"start_episode"}\n')
        time.sleep(0.05)
        events = {"start_episode": False, "exit_early": False, "rerecord_episode": False, "stop_recording": False}
        assert server.wait_for_start(events) is True
        client.sendall(b'{"command":"rerecord_episode"}\n')
        time.sleep(0.05)
        server.apply_to_events(events)
        assert events["exit_early"] is True
        assert events["rerecord_episode"] is True
    finally:
        client.close()
        server.close()
