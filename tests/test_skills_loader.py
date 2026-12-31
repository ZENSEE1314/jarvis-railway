import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skills_loader import list_skills, match_skills, skill_context


def test_bundle_present():
    skills = list_skills()
    assert len(skills) >= 30
    for name in ("open_generative_ai", "virality_predictor",
                 "harness2_self_improve", "coding_stack_5",
                 "python_agent_coding", "remotion_video", "cinecode",
                 "watch_video"):
        assert name in skills


def test_match_video_and_coding():
    assert "virality_predictor" in match_skills("video hook virality score")
    assert "python_agent_coding" in match_skills("python coding")
    assert "watch_video" in match_skills("watch video frames transcript")


def test_context_capped():
    assert len(skill_context("remotion video motion")) <= 6000
