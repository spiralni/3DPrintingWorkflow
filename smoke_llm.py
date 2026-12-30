"""Offline provider contract test. Never contacts Ollama or MiniMax."""
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pipeline
import qwen_guide as q
import rear_geometry
import refine_360


def smoke():
    source = Path(__file__).parent/"models"/"mariotest.png"
    calls = []
    def respond(request,timeout):
        body = json.loads(request.data)
        calls.append(body["model"])
        messages = body["messages"]
        if body["model"] in q.MINIMAX_MODELS:
            assert request.full_url == "https://api.minimax.io/v1/chat/completions"
            assert request.get_header("Authorization") == "Bearer test-secret"
            assert body["reasoning_effort"]=="low" and body["max_tokens"]<=1280
            assert "response_format" not in body
            content = messages[1]["content"]
            assert all(v["image_url"]["url"].startswith("data:image/png;base64,") for v in content[:-1])
            options = json.loads(messages[0]["content"].split("Allowed choices: ")[1])
        else:
            assert request.full_url == "http://127.0.0.1:11434/api/chat"
            assert request.get_header("Authorization") is None
            options = {k:v["enum"] for k,v in body["format"]["properties"].items()}
        answer = {k:v[0] for k,v in options.items()}
        if "face" in answer:
            answer = {k:v if k in ("face","torso") else "none" for k,v in answer.items()}
        msg = {"content":json.dumps(answer)}
        result = (dict(choices=[dict(message=msg)],usage=dict(prompt_tokens=8,completion_tokens=5))
                  if body["model"] in q.MINIMAX_MODELS else dict(message=msg))
        return io.BytesIO(json.dumps(result).encode())

    with TemporaryDirectory() as folder, patch.dict(os.environ, MINIMAX_API_KEY="test-secret"), \
            patch.object(q,"CACHE",Path(folder)/"cache"), \
            patch("urllib.request.OpenerDirector.open", side_effect=respond) as mock:
        root = Path(folder)
        refs = {}
        for az in (90,180,270):
            refs[az] = refine_360.rgba(source)
            (root/refine_360.filename(az)).write_bytes(source.read_bytes())
        for mode,planner,reviewer,version in (("qwen",q.MODEL,q.MODEL,q.MINIMAX),
                                              ("minimax",q.MINIMAX,q.MINIMAX,q.MINIMAX),
                                              ("hybrid",q.MINIMAX,q.MODEL,q.MINIMAX),
                                              ("minimax",q.MINIMAX_M4,q.MINIMAX_M4,q.MINIMAX_M4),
                                              ("hybrid",q.MINIMAX_M4,q.MODEL,q.MINIMAX_M4)):
            argv = ["pipeline.py",str(source),"--mode","figurine","--printer","saturn","--llm",mode]
            if mode!="qwen":
                argv += ["--llm-model",version]
            with patch.object(sys,"argv",argv):
                args = pipeline.options()
            assert args.qwen and args.llm==mode and args.llm_model==version
            calls.clear()
            layout = q.plan(source,True,mode=mode,minimax=version)
            guide = q.make_guide(source,layout)
            _,front = q.review(source,source,layout,guide,True,mode=mode,minimax=version)
            _,rear = rear_geometry.plan(source,True,mode=mode,minimax=version)
            _,review = refine_360.review(root,refs,True,model=q.model_for(mode,"360",version))
            assert calls==[planner,reviewer,planner,reviewer]
            assert front["model"]==review["model"]==reviewer
            assert layout["usage"]["model"]==rear["model"]==planner
            if planner in q.MINIMAX_MODELS:
                assert rear["generated"]==5
            assert q.plan(source,mode=mode,minimax=version)["usage"]["cached"] and len(calls)==4
        assert len(list(q.CACHE.glob("*.json")))==12
        assert all("test-secret" not in p.read_text() for p in q.CACHE.glob("*.json"))
        with patch.dict(os.environ,MINIMAX_API_KEY=""):
            mock.reset_mock()
            try:
                q.plan(source,True,mode="minimax")
            except RuntimeError as exc:
                assert "MINIMAX_API_KEY" in str(exc)
            else:
                raise AssertionError("Missing credential accepted")
            mock.assert_not_called()
        mock.side_effect = None
        mock.return_value = io.BytesIO(b'{"choices":[{"message":{"content":"{}"}}]}')
        try:
            q.plan(source,True,mode="minimax")
        except ValueError as exc:
            assert "Invalid choices" in str(exc)
        else:
            raise AssertionError("Unbounded model answer accepted")
    print('{"llm_smoke":"PASS","network":"mocked","modes":5}')


if __name__=="__main__":
    smoke()
