import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import server


class ServerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._old_budget = server.MOVE_BUDGET_S
        server.MOVE_BUDGET_S = 0.15
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)
        server.NATIVE_ENGINE.close()
        server.MOVE_BUDGET_S = cls._old_budget

    def post(self, path, body):
        raw = json.dumps(body).encode("utf-8")
        req = Request(self.base + path, data=raw, headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_v16_interface_is_served(self):
        with urlopen(self.base + "/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        self.assertEqual(resp.status, 200)
        self.assertIn("id=\"board\"", html)
        self.assertIn("aspect-ratio:9/7", html.lower())

    def test_health_describes_new_engine_and_no_solver(self):
        with urlopen(self.base + "/api/health", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(resp.status, 200)
        self.assertEqual(data["ui"], "V16")
        self.assertFalse(data["model"]["solver"])
        self.assertFalse(data["model"]["dfpn"])
        self.assertIn(data["engineBackend"]["backend"], ("native-cpp", "python-fallback"))

    def test_cpu_starts_as_x(self):
        status, data = self.post("/api/move", {"moves": [], "cpuSide": "X"})
        self.assertEqual(status, 200, data)
        self.assertIn(data["move"], range(9))
        self.assertEqual(data["computerSide"], "X")

    def test_cpu_responds_as_o_after_human_first_move(self):
        status, data = self.post("/api/move", {"moves": [4], "cpuSide": "O"})
        self.assertEqual(status, 200, data)
        self.assertIn(data["move"], range(9))
        self.assertEqual(data["computerSide"], "O")

    def test_rejects_wrong_cpu_side(self):
        status, data = self.post("/api/move", {"moves": [], "cpuSide": "O"})
        self.assertEqual(status, 409)
        self.assertIn("دور الكمبيوتر", data["error"])

    def test_completed_game_endpoint(self):
        moves = [0, 8, 1, 8, 2, 7, 3, 7, 4]
        status, data = self.post("/api/game/end", {"moves": moves, "result": "WIN"})
        self.assertEqual(status, 200, data)
        self.assertEqual(data["winner"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
