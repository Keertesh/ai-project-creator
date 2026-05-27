"""
Topic Picker — manages the ordered queue of AI project ideas.
Persists used-topic IDs to ~/.ai_project_creator/state.json so each
topic is only posted once (across 60+ days without a repeat).
"""
import json
from pathlib import Path
from typing import Optional

TOPICS_FILE = Path(__file__).parent.parent / "topics.json"


class TopicPicker:
    def __init__(self, state_path: Path):
        self.state_path = state_path
        self._topics = self._load_topics()
        self._state  = self._load_state()

    # ── Loaders ───────────────────────────────────────────────────────────────

    def _load_topics(self) -> list:
        with open(TOPICS_FILE, encoding="utf-8") as f:
            return json.load(f)

    def _load_state(self) -> dict:
        if self.state_path.exists():
            try:
                with open(self.state_path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"used": [], "day_counter": 0}

    def _save_state(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(self._state, f, indent=2)

    # ── Public API ────────────────────────────────────────────────────────────

    def all_topics(self) -> list:
        return self._topics

    def used_ids(self) -> set:
        return set(self._state.get("used", []))

    def remaining_count(self) -> int:
        used = self.used_ids()
        return sum(1 for t in self._topics if t["id"] not in used)

    def pick(self, force_id: Optional[str] = None) -> Optional[dict]:
        """Return the next unused topic, or None if all exhausted."""
        if force_id:
            for t in self._topics:
                if t["id"] == force_id:
                    return t
            raise ValueError(
                f"Topic '{force_id}' not found in topics.json. "
                f"Available: {[t['id'] for t in self._topics]}"
            )

        used = self.used_ids()
        for t in self._topics:
            if t["id"] not in used:
                return t
        return None  # all topics exhausted

    def mark_used(self, topic_id: str):
        """Record a topic as posted and increment the day counter."""
        if topic_id not in self._state["used"]:
            self._state["used"].append(topic_id)
        self._state["day_counter"] = self._state.get("day_counter", 0) + 1
        self._save_state()
