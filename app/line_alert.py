"""Send fall alerts without blocking the frame loop."""

from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
from uuid import uuid4

from dotenv import load_dotenv
from linebot.v3.messaging import ApiClient, Configuration, MessagingApi, PushMessageRequest, TextMessage
from linebot.v3.messaging.exceptions import ApiException


class LineAlerts:
    def __init__(self, env_file):
        load_dotenv(env_file)
        token = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
        self.recipient = os.environ.get("LINE_USER_ID", "").strip()
        if not token or not self.recipient:
            raise ValueError("開啟 --line 需要在 .env 設定 LINE_CHANNEL_ACCESS_TOKEN 和 LINE_USER_ID。")
        self.config = Configuration(access_token=token)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.next_allowed = 0.0

    def notify(self, message):
        """Called once at the start of each alarm. Cooldown uses real elapsed time."""
        now = time.monotonic()
        if now < self.next_allowed or (self.pending is not None and not self.pending.done()):
            return
        self.next_allowed = now + 30.0
        self.pending = self.worker.submit(self._send, message)

    def _send(self, message):
        try:
            with ApiClient(self.config) as client:
                request = PushMessageRequest(to=self.recipient, messages=[TextMessage(text=message)])
                MessagingApi(client).push_message(
                    request, x_line_retry_key=str(uuid4()), _request_timeout=(3.0, 5.0)
                )
            print("LINE 已接受警報推播。", flush=True)
        except ApiException as exc:
            print(f"LINE 推播失敗（HTTP {exc.status}）。", file=sys.stderr, flush=True)
        except Exception as exc:
            # SDK error details can include request data. Only log the error type.
            print(f"LINE 推播未確認（{type(exc).__name__}）。", file=sys.stderr, flush=True)

    def close(self):
        self.worker.shutdown(wait=True)
