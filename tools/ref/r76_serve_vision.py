import base64, json, time, urllib.request, urllib.error
URL = "http://127.0.0.1:8097/v1/chat/completions"
img = base64.b64encode(open(r"tools\ref\r72_vision_test64.png","rb").read()).decode()
data_url = "data:image/png;base64," + img

def ask(label, messages, max_tokens=8, model="m"):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": False}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read(); st = r.status
    except urllib.error.HTTPError as e:
        raw = e.read(); st = e.code
    dt = time.time() - t
    try:
        j = json.loads(raw)
    except Exception:
        j = {"raw": raw[:300].decode(errors="replace")}
    ch = (j.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    print(f"[{label}] status={st} wall={dt:.1f}s usage={j.get('usage')} finish={ch.get('finish_reason')!r}")
    print(f"  content={msg.get('content','')!r} reasoning={msg.get('reasoning_content','')!r}")
    print(f"  keys={sorted(j.keys())} err={j.get('error')}")
    return j

m1 = [{"role":"user","content":[{"type":"text","text":"Describe this image in one word."},{"type":"image_url","image_url":{"url":data_url}}]}]
r1 = ask("first", m1, 8)
r2 = ask("repeat", m1, 8)
assistant = (r1.get("choices") or [{}])[0].get("message",{}).get("content","") or ""
m3 = m1 + [{"role":"assistant","content":assistant},{"role":"user","content":"What color is the background?"}]
ask("followup", m3, 8)
# error cases: HTTP url and text-only request (should work without image encode)
ask("http_url", [{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://example.com/x.png"}}]}], 2)
ask("plain_text", [{"role":"user","content":"Say hi."}], 2)
