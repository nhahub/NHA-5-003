import json
import time
from collections import Counter, defaultdict

# الوزن المقاس على WLASL val (6794 عيّنة): +3.1 نقطة top-1 لو السيناريو مناسب، وما بيضرّش لو غلط.
W_SCENARIO = 0.15
# الاتنين دول ما اتقاسوش لسه، فمقفولين (0.0) لحد ما يتقاسوا على جمل حقيقية.
W_BIGRAM = 0.0
W_REPEAT = 0.0
MAX_BOOST = 0.20      # سقف، عشان السياق ما يغلبش الموديل
ACCEPT_MIN_P = 0.25   # decide() ما اتقاسش، والـ agent مش بيستخدمه
ACCEPT_GAP = 0.05


class Context:
    def __init__(self, scenario_name="", scenario_words=None, log_path=""):
        self.scenario_name = scenario_name
        self.scenario_words = {w.strip().lower() for w in (scenario_words or []) if w.strip()}
        self.history = []
        self.bigrams = defaultdict(Counter)
        self.counts = Counter()
        self.log_path = log_path

    def set_scenario(self, name, words=None):
        self.scenario_name = str(name)[:60]
        self.scenario_words = {w.strip().lower() for w in (words or []) if w.strip()}

    def confirm(self, word):
        """نادي عليها بعد تأكيد المستخدم بس."""
        w = str(word).strip().lower()
        if not w:
            return
        if self.history:
            self.bigrams[self.history[-1]][w] += 1
        self.history.append(w)
        self.history = self.history[-20:]
        self.counts[w] += 1

    def reset_history(self):
        self.history = []

    def rerank(self, top):
        """top: [(word, score)] -> [(word, adj_score, why, orig_score)] مرتّبة."""
        prev = self.history[-1] if self.history else None
        out = []
        for w, s in top:
            lw = str(w).lower()
            boost, why = 0.0, []
            if lw in self.scenario_words:
                boost += W_SCENARIO
                why.append("سيناريو")
            if W_BIGRAM and prev and self.bigrams[prev][lw] > 0:
                boost += W_BIGRAM
                why.append(f"بعد {prev}")
            if W_REPEAT and self.counts[lw] > 0:
                boost += W_REPEAT
                why.append("اتكرر")
            out.append((w, s + min(boost, MAX_BOOST), why, s))
        out.sort(key=lambda x: -x[1])
        return out

    def decide(self, top):
        """accepted لو للمرشح دعم من السياق وسبق التاني بفرق كافي، غير كده confirm. (مش مقاس)"""
        ranked = self.rerank(top)
        if not ranked:
            return "retry", ranked
        best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if best[2] and best[3] >= ACCEPT_MIN_P and (best[1] - second) >= ACCEPT_GAP:
            return "accepted", ranked
        return "confirm", ranked

    def summary(self):
        return {"scenario": self.scenario_name or "unknown",
                "scenario_words": len(self.scenario_words), "recent": self.history[-5:]}