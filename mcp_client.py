"""Minimal Model Context Protocol client for remote servers (Streamable HTTP): list their tools and call them."""
import json
import urllib.request

PROTOCOL_VERSION = "2025-03-26"
TIMEOUT_SECONDS = 30


class McpError(Exception):
    pass


class McpClient:
    def __init__(self, url: str, token: str = "", timeout: float = TIMEOUT_SECONDS):
        if not url.lower().startswith(("http://", "https://")):
            raise McpError("The MCP server address must start with http:// or https://")
        self.url, self.token, self.session, self.next_id = url, token, "", 0
        self.timeout = timeout

    def _post(self, payload: dict, expect_reply: bool = True):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "User-Agent": "jarvis-assistant"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            self.session = resp.headers.get("Mcp-Session-Id", self.session)
            body = resp.read().decode("utf-8", errors="replace")
            kind = resp.headers.get("Content-Type", "")
        if not expect_reply or not body.strip():
            return None
        if "text/event-stream" in kind:  # the reply arrives as server-sent events
            for line in body.splitlines():
                if line.startswith("data:"):
                    try:
                        message = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if message.get("id") == payload.get("id"):
                        return message
            raise McpError("The MCP server sent no reply.")
        return json.loads(body)

    def request(self, method: str, params: dict | None = None):
        self.next_id += 1
        reply = self._post({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}})
        if reply is None:
            raise McpError("Empty reply from the MCP server.")
        if "error" in reply:
            raise McpError(str(reply["error"].get("message", reply["error"]))[:200])
        return reply.get("result", {})

    def connect(self) -> None:
        self.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                    "clientInfo": {"name": "jarvis", "version": "1.0"}})
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_reply=False)

    def list_tools(self) -> list[dict]:
        self.connect()
        return self.request("tools/list").get("tools", [])

    def call_tool(self, name: str, arguments: dict | None = None) -> str:
        self.connect()
        result = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        text = "\n".join(part.get("text", "") for part in result.get("content", []) if part.get("type") == "text")
        if result.get("isError"):
            raise McpError(text[:300] or "The tool reported an error.")
        return text or "(the tool returned no text)"
