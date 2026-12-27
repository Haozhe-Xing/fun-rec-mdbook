"""Run the trusted chapter 11 labs from source. Requires NumPy.

Pass --api to also run the in-memory FastAPI contract with Pydantic 2 and httpx.
"""
import argparse
import contextlib
import io
import itertools
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np


def blocks(text, kind):
    return re.findall(r"\x60{3}" + kind + r"\n(.*?)\n\x60{3}", text, re.S)


def check_lab(lab):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        lab.demo()
    assert out.getvalue().splitlines() == ["v1 1 [10]", "v2 0 [10]", "v1 1 [10]"]
    rows = [(0, 8, 60, 3), (1, 7, 10, 3), (2, 7, 20, 3), (3, 7, 30, 3),
            (4, 7, 40, 2), (4, 7, 50, 5)]
    samples = list(lab.examples(rows[::-1], 5))
    for row in samples[-2:]:
        assert row["history"] == [10, 20, 30] and row["baseline"] == 3
        assert row["liked"] == 1 and row["sampled"] == [60]
    later = list(lab.examples(rows + [(5, 7, 99, 5)], 5))
    assert samples == later[:-1] and later[-1]["split"] == "test"
    assert lab.make_vocab(samples) == lab.make_vocab(later)
    assert list(lab.ranking_rows(samples)) == list(lab.ranking_rows(later))
    changed = list(lab.examples(rows + [(50, 7, 71, 1)], 5))
    assert changed[:-1] == samples and lab.make_vocab(changed) == lab.make_vocab(samples)
    five = list(lab.examples([(1, 8, 60, 4), (2, 8, 70, 4), (3, 7, 10, 5)], 4))[-1]
    assert set(five["sampled"]) == {60, 70} and five["liked"] == 1
    first_rating = next(lab.examples([(1, 7, 10, 1)], 2))
    assert first_rating["liked"] == 0 and not first_rating["sampled"]
    vocab = lab.make_vocab(lab.examples(rows[1:3], 3))
    assert lab.encode(vocab, "user_id", 7) == 1
    assert lab.padded_history(vocab, [10, 20, 99], 4) == [0, 1, 2, 0]
    with np.testing.assert_raises(ValueError):
        lab.unit_rows([[0, 0]])

    with TemporaryDirectory() as tmp, patch.object(lab.logging, "exception"):
        src = Path(tmp)
        root = src / "deployed_models"
        mgr = lab.RecallResourceManager(root, lab.fake_load)
        assert not mgr.refresh() and mgr.snapshot() is None
        for v in ("v1", "v2"):
            for f in ("user.keras", "ranker.keras"):
                (src / f).write_text(v)
            lab.publish(root, v, src, vocab, np.array([10, 20]), np.eye(2))
        lab.activate(root, "v1")
        assert mgr.refresh()
        first = mgr.snapshot()
        assert lab.by_item(first, [20], 1) == [10]
        assert lab.by_item(first, [10], 1) == [20]
        for i, movie in enumerate([10, 20]):
            np.testing.assert_array_equal(first.vectors[first.row_for[movie]], np.eye(2)[i])
        for history in ([], [10, 20], [10, 99]):
            assert lab.by_item(first, history, 1) == []
        lab.activate(root, "v2")
        folder = root / "v2"
        saved = {p: p.read_bytes() for p in folder.iterdir()}
        matrix = folder / "item_embeddings.npy"
        matrix.unlink()
        assert not mgr.refresh() and mgr.snapshot() is first
        matrix.write_bytes(b"corrupt")
        assert not mgr.refresh() and mgr.snapshot() is first
        for name, invalid in (("item_embeddings.npy", [[1, 0]]),
                              ("item_embeddings.npy", [[1, 0], [0, np.nan]]),
                              ("movie_ids.npy", [10, 10]), ("vocab.json", {})):
            for p, data in saved.items():
                p.write_bytes(data)
            if name.endswith(".json"):
                (folder / name).write_text(json.dumps(invalid))
            else:
                np.save(folder / name, invalid)
            manifest = folder / "manifest.json"
            meta = json.loads(manifest.read_text())
            meta["files"] = lab.checksums(folder)
            manifest.write_text(json.dumps(meta))
            assert not mgr.refresh() and mgr.snapshot() is first
        for p, data in saved.items():
            p.write_bytes(data)
        assert mgr.refresh() and mgr.snapshot().version == "v2"
        assert first.version == "v1"
        lab.activate(root, "v1")
        assert mgr.refresh() and mgr.snapshot().version == "v1"

    stats = {}
    assert lab.choose_genre(stats, ["A", "B"]) == "A"
    missed = {}
    for _ in range(1000):
        lab.settle(missed, "A", None)
    assert missed["A"] == (1000, 0.0) and lab.choose_genre(missed, ["A", "B"]) == "B"
    for rating in [10] + [None] * 9:
        lab.settle(stats, "A", rating)
    assert stats["A"] == (10, 1.0)
    assert lab.choose_genre({"A": (1000, 1000)}, ["A", "B"]) == "B"
    routes = [[{"movie_id": i} for i in r] for r in [[1, 2], [1, 3], [4, 5]]]
    assert [x["movie_id"] for x in lab.snake_merge(routes, 3)] == [1, 4, 5]
    assert lab.snake_merge([[], []], 10) == []
    strong = [{"movie_id": i, "score": 100} for i in range(3)]
    others = [[{"movie_id": i, "score": 1}] for i in (3, 4)]
    assert [x["movie_id"] for x in lab.snake_merge([strong, *others], 2)] == [0, 3]
    for n in range(7):
        for chars in itertools.product("AB", repeat=n):
            items = [{"genre": x, "decade": x} for x in chars]
            m = min(chars.count("A"), chars.count("B"))
            for limit in (1, 2):
                result = lab.disperse(items, limit)
                assert len(result) == min(n, m + limit * (m + 1))
                assert all(len(list(g)) <= limit for _, g in itertools.groupby(result))
    assert len(lab.disperse([{"genre": x, "decade": 1990} for x in "ABC"])) == 2


def check_api(online):
    from fastapi import APIRouter, FastAPI, HTTPException
    from fastapi.testclient import TestClient

    router = APIRouter(prefix="/api/recommendations")
    manager = Mock()
    result = SimpleNamespace(items=[dict(movie_id=10, score=0.8, recall_type="i2i")],
                             is_cold_start=False, ranking_strategy="DeepFM")
    pipeline = SimpleNamespace(recommend=AsyncMock(return_value=result))

    def identify():
        return 7

    def unauthorized():
        raise HTTPException(401)

    scope = dict(router=router, manager=manager, get_current_user=identify,
                 build_user_features=AsyncMock(return_value={"id": 7}),
                 get_pipeline=lambda: pipeline,
                 item_features_provider=AsyncMock(return_value={10: {"title": "Orbit"}}))
    for block in blocks(online, "python"):
        if "class PipelineConfig" in block or "@router.post" in block:
            exec(block, scope)
    request, expected = map(json.loads, blocks(online, "json")[-2:])
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        url = "/api/recommendations/recommend"
        assert client.post(url, json=request).json() == expected
        config = pipeline.recommend.await_args.args[-1]
        assert (config.ranking_top_k, config.recall_top_k) == (1, 100)
        result.items = []
        assert client.post(url, json={}).json()["recommendations"] == []
        for invalid in ({"user_id": 2}, {"top_k": "2"}, {"top_k": 0},
                        {"top_k": 51}, {"recall_top_k": 501}, {"recall_top_k": 1}):
            assert client.post(url, json=invalid).status_code == 422
        manager.snapshot.return_value = None
        assert client.post(url, json={}).status_code == 503
        app.dependency_overrides[identify] = unauthorized
        assert client.post(url, json={}).status_code == 401


def check(lang, api):
    chapter = Path(__file__).resolve().parents[1] / "src" / lang / "part11-project"
    text = {p.stem: p.read_text(encoding="utf-8") for p in chapter.glob("*.md")}
    snippets = []
    for name, source in text.items():
        for target in re.findall(r'\]\(([^)]+)\)|<iframe[^>]*src="([^"]+)"', source):
            path = "".join(target).split("#")[0].split("?")[0]
            if path and "://" not in path:
                assert (chapter / path).is_file(), (name, path)
        for code in blocks(source, "python"):
            compile(code, name, "exec")
    for page in ("offline-pipeline", "online-pipeline"):
        snippets.extend(code for code in blocks(text[page], "python") if code.startswith("# lab"))
    scope = {"__name__": "chapter11"}
    exec("\n\n".join(snippets), scope)
    check_lab(SimpleNamespace(**scope))
    deployment = text["deployment"]
    for service in ["postgres", "redis", "elasticsearch", "backend", "frontend"]:
        assert f"\n  {service}:" in deployment
    assert "COPY --from=build /app/dist/ /usr/share/nginx/html/" in deployment
    if api:
        check_api(text["online-pipeline"])
    print(lang, len(text), "pages,", len(snippets), "lab snippets passed, API checked:", api)
    return snippets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", action="store_true")
    options = parser.parse_args()
    zh = check("zh", options.api)
    en = check("en", options.api)
    assert zh == en
