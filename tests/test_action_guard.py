import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from action_guard import needs_approval, check_approval, scrub_secrets

def test_sensitive():
    assert needs_approval("send message to Ali")
    assert needs_approval("delete file")
    assert not needs_approval("open video folder")

def test_code():
    assert check_approval("allow 47", 47)
    assert not check_approval("allow 48", 47)

def test_scrub():
    assert "sk-" not in scrub_secrets("key sk-abcdefghijklmnop1234 ok")
