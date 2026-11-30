from llm_router.cache import ExactCache, SemanticCache, cache_key


def test_list_and_null_content_do_not_crash_the_caches():
    parts = [{"role": "user", "content": [{"type": "text", "text": "Summarise this"}]}]
    plain = [{"role": "user", "content": "summarise   this"}]
    assert cache_key(parts, {}) == cache_key(plain, {})
    sem = SemanticCache()
    sem.put(parts, {"answer": 1})
    assert sem.get(plain)[0] == {"answer": 1}
    assert sem.get([{"role": "user", "content": None}]) is None
