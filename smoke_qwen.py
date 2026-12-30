"""Offline regression checks for bounded Qwen requests, caching and mesh selection."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, ImageDraw

import qwen_guide as q
from visual_match import visual_match, decision as visual_decision, adjust


def check():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        art = Image.new("RGB", (96, 144), "white")
        draw = ImageDraw.Draw(art)
        draw.ellipse((15, 57, 80, 136), "blue", "black", width=4)
        draw.ellipse((12, 8, 83, 76), "orange", "black", width=4)
        source = folder / "source.png"
        art.save(source)
        calls = []

        def respond(request, timeout):
            body = json.loads(request.data)
            assert request.full_url == "http://127.0.0.1:11434/api/chat"
            assert not body["think"] and body["model"] == q.MODEL
            fields = body["format"]["properties"]
            calls.append(len(body["messages"][0]["images"]))
            choices = {k:v["enum"][0] for k,v in fields.items()}
            if "face" in choices:
                choices = {k:v if k in ("face","torso") else "none" for k,v in choices.items()}
            response = {"message":{"content": json.dumps(choices)}}
            return io.BytesIO(json.dumps(response).encode())

        with patch.object(q, "CACHE", folder / "cache"), patch("urllib.request.OpenerDirector.open", side_effect=respond):
            layout = q.plan(source)
            assert len(set(layout["matched"].values())) == 2
            assert q.plan(source)["usage"]["cached"]
            guide = q.make_guide(source, layout)
            edits, _ = q.review(source, source, layout, guide)
            changed = q.make_guide(source, layout, edits)
            assert changed["parts"] != guide["parts"]
            assert calls == [1, 2]
            assert json.dumps(changed, allow_nan=False)
        # Contrast masks should trace a novel emblem, not assume a particular letter.
        sample = folder / "features.png"
        art = Image.new("RGB", (128, 160), "white")
        draw = ImageDraw.Draw(art)
        draw.ellipse((8, 5, 120, 154), "orange", "black", width=3)
        draw.ellipse((44, 14, 84, 54), "white")
        draw.line([(56,24), (72,24), (56,44), (72,44)], fill="red", width=5)
        draw.ellipse((44,93,84,107), fill=(74,40,20))
        art.save(sample)
        layout = {"matched":{"badge":"a","nose":"b"}, "regions":{
            "a":{"ellipse":[64,34,20,20,0],"rgb":[255]*3},
            "b":{"ellipse":[64,82,16,16,0],"rgb":[255,165,0]}}}
        masks = q.feature_masks(sample, layout)
        assert set(masks)=={"moustache","lettering"}
        g = q.restore({"canvas":[128,160]}, masks, {"lettering":.2,"moustache":.95})
        assert [f["name"] for f in g["restored"]] == ["lettering"]
        both = q.restore(g, masks, {"lettering":.90,"moustache":.65})
        retry = q.restore(both, masks, {"lettering":.90,"moustache":.72})
        assert retry["restored"][0] == both["restored"][0]
        assert retry["restored"][1]["height"] > both["restored"][1]["height"]
        assert q.restore(retry, masks, {"lettering":.90,"moustache":.85}) == retry
        assert not q.feature_masks(sample, {"matched":{}})
        # A misplaced internal mark must score worse even with identical silhouettes.
        import numpy as np
        _, mask = q.read_art(sample)
        ImageDraw.Draw(art).line([(56,24),(72,24),(56,44),(72,44)],fill="black",width=5)
        ImageDraw.Draw(art).rectangle((51,31,53,34), fill="black")
        art.save(sample)
        strokes = q.feature_masks(sample, layout)["lettering"]
        assert strokes[32,52] and strokes[24,64]
        alpha = Image.fromarray(mask.astype("uint8")*255)
        art.putalpha(alpha)
        preview = folder / "render.png"
        art.save(preview)
        same,_ = visual_match(sample, preview, layout)
        ImageDraw.Draw(art).rectangle((48,19,80,48), fill="white")
        art.save(preview)
        missing,gain = visual_match(sample, preview, layout)
        assert same["score"] > missing["score"] and same["score"] > .99
        assert missing["regions"]["badge"] < same["regions"]["badge"]
        assert np.max(adjust({},gain)["visual_gain"]) > 0
        metrics = dict(front_iou=.99, edge_match=.8)
        def verdict(candidate, coverage):
            return visual_decision(missing,missing,candidate,metrics,metrics,{"lettering":.91},
                                   {"lettering":coverage})
        assert verdict(same,.92) == "accepted"
        assert verdict(same,.80) == "quality_guard"
        assert verdict(missing,.90) == "plateau"
        import regional_refine as regions
        stats, residual = visual_match(sample,preview,layout,local=True)
        assert stats == missing
        assert regions.weakest(stats) == ["badge"]
        proposal, targets, method = regions.propose(g, stats, residual, True)
        assert method == "incise" and targets == ["badge"]
        assert proposal["restored"][0]["profile"] == "incised"
        assert "profile" not in g["restored"][0]
        from emblem_alignment import align_emblem
        shifted = folder/"displaced.png"
        displaced = Image.open(sample).convert("RGBA")
        ImageDraw.Draw(displaced).rectangle((48,19,80,48), fill="white")
        ImageDraw.Draw(displaced).line([(58,24),(74,24),(58,44),(74,44)],fill="black",width=5)
        displaced.putalpha(alpha)
        displaced.save(shifted)
        aligned = align_emblem(sample,shifted,proposal)
        assert aligned["restored"][0]["offset"][0] < 0
        assert "offset" not in proposal["restored"][0]
        offset_guide, _, _ = regions.propose(g, stats, residual, False)
        assert offset_guide["regional_offsets"] and "regional_offsets" not in g
        def test_region(result, value):
            return regions.verdict(stats,stats,result,targets,metrics,metrics,
                                   {"lettering":.9},{"lettering":value})
        assert test_region(same,.91) == "accepted"
        assert test_region(same,.6) == "quality_guard"
        assert test_region(stats,.92) == "plateau"
        # An uncapped loop re-ranks after a gain and retains the winner on a tie.
        import asyncio
        from types import SimpleNamespace
        args = SimpleNamespace(source=sample,region_passes=None)
        def state(ear,badge):
            return dict(score=(ear+badge)/2,regions=dict(ear=ear,badge=badge))
        windows = {k:np.ones((352,352)) for k in ("ear","badge")}
        correction = (np.full((352,352),.1),windows)
        sequence = [(s,correction) for s in (state(.1,.2),state(.25,.2),state(.25,.2))]
        info = dict(candidates={"base":metrics})
        async def evaluate(name,guide):
            info["candidates"][name] = metrics
            return name
        with patch.object(regions, "visual_match", side_effect=sequence):
            winner = asyncio.run(regions.refine_regions(args,layout,folder,"base","base",
                                 {},{},info,evaluate,lambda _:{}))
        assert winner[0] == "regional-1" and info["regional"]["stop"] == "plateau"
        assert [i["targets"] for i in info["regional"]["iterations"]] == [["ear"],["badge"]]
    metrics = dict(front_iou=.98, edge_match=.81)
    def decision(a,b,**changes):
        return q.detail_progress({"a":.84,"b":.90},{"a":a,"b":b},metrics,dict(metrics,**changes))
    assert decision(.85,.90) == "accepted"
    assert decision(.845,.90) == "plateau"
    assert decision(.95,.82) == "regression"
    assert decision(.98,.91,front_iou=.97) == "quality_guard"
    assert decision(.98,.91,edge_match=.78) == "quality_guard"
    best = dict(front_iou=.98, score=.85)
    assert q.improved(best, dict(front_iou=.979, score=.87))
    assert not q.improved(best, dict(front_iou=.97, score=.89))
    assert not q.improved(best, best)
    print('{"qwen_smoke":"PASS"}')


if __name__ == "__main__":
    check()
