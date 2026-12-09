try:
    from .sentence_fixer import fix_sentence
except ImportError:
    from sentence_fixer import fix_sentence

try:
    from .context_layer import Context
except ImportError:
    try:
        from context_layer import Context
    except Exception:      # لو context_layer مش موجود، يشتغل من غير سياق
        Context = None

WH_WORDS = {"what", "where", "who", "when", "why", "how", "which", "whose"}


class SignSentence:
    """بيجمّع كلمات الإشارة المؤكَّدة ويبني منها جملة مرتّبة."""

    def __init__(self, lang="en", scenario_words=None, scenario_name=""):
        self.lang = lang
        self.words = []
        self.ctx = Context(scenario_name=scenario_name, scenario_words=scenario_words) if Context else None

    def set_scenario(self, name="", words=None):
        """تحديث كلمات السيناريو النشط بدون مسح الكلمات الحالية."""
        if self.ctx:
            self.ctx.set_scenario(name, words)

    def rerank(self, top):
        """قبل تأكيد المستخدم: يعيد ترتيب الـ Top-5 بالسياق. القرار لسه للمستخدم."""
        if not self.ctx:
            return list(top)
        return [(w, adj) for w, adj, _why, _orig in self.ctx.rerank(top)]

    def add(self, word):
        """نادي عليها بعد ما المستخدم يأكد الكلمة."""
        w = str(word).strip()
        if not w:
            return
        self.words.append(w)
        if self.ctx:
            self.ctx.confirm(w)

    def sync_words(self, words):
        """مزامنة الكلمات عند التعديل اليدوي من الواجهة."""
        self.words = [str(w).strip() for w in (words or []) if str(w).strip()]
        if self.ctx:
            self.ctx.reset_history()
            for w in self.words:
                self.ctx.confirm(w)

    def undo(self):
        if self.words:
            self.words.pop()

    def clear(self):
        self.words = []
        if self.ctx:
            self.ctx.reset_history()

    def build(self):
        if not self.words:
            return {"status": "empty", "advice": "مفيش كلمات مؤكَّدة لسه."}
        out, info = fix_sentence(" ".join(self.words), self.lang, True)
        has_wh = bool({w.lower() for w in self.words} & WH_WORDS)
        return {"status": "ok", "glosses": list(self.words), "sentence": out,
                "method": info["method"], "model": info.get("model", ""),
                "sec": info.get("sec", 0), "changes": info["changes"],
                "ambiguous": bool(info.get("ambiguous", False)) and not has_wh,
                "rejected": info["rejected_llm"]}
