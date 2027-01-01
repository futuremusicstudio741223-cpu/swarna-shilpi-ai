import base64
import json
import os
import re
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("PORT", "8080"))
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def extract_inline_image(data_url: str):
    match = re.match(r"^data:(image/[a-zA-Z0-9+.-]+);base64,(.+)$", data_url)
    if match:
        return {"mime_type": match.group(1), "data": match.group(2)}
    return None


def call_gemini(api_key: str, payload: dict):
    photos = payload.get("photos") or []
    target_weight = payload.get("targetWeight", 10.0)
    tolerance = payload.get("tolerance", 3)
    lang = "English" if payload.get("lang") == "en" else "Bengali"
    img_type = payload.get("imgType", "photo")
    user_label = payload.get("userLabel", "")

    prompt = (
        f"You are a master goldsmith (স্বর্ণকার) and micro-precision 3D jewelry CAD engineer. "
        f"IGNORE the user's text label \"{user_label}\" when identifying the ornament — inspect EVERY "
        f"uploaded {img_type} photo deeply pixel by pixel (all {len(photos)} image(s)). "
        f"Determine the exact ornament type (ring, jhumka, earring, stud, necklace, haar, pendant, "
        f"bangle, bracelet, chain, nose pin, anklet, etc.), motif structure, symmetry, curves, "
        f"thickness, and hidden back/side construction. NEVER output jhumka steps for a ring or vice versa — "
        f"match ONLY what is visibly inside the photos! "
        f"Target weight: {target_weight}g (±{tolerance}%). Write EVERY text field in {lang}. "
        f"First create \"masterBlueprint\" with exact estimated mm dimensions, side depth profile, "
        f"sheet/wire thickness, and hidden back structure. Then create 4–6 Level-1 ONLY steps "
        f"(exclude gold melting at start and Level-2 polishing/chasing/hallmarking). "
        f"Put weight checkpoints ONLY every 2–3 steps (not every step). "
        f"For EVERY step include: cutShape, filePoint, joinPoint, layerOrder, errorProofCheck. "
        f"Return STRICT JSON matching: "
        f'{{"detectedCategory":"ring|jhumka|necklace|bangle|other","parts":["string"],'
        f'"masterBlueprint":{{"dimensions":"string","profileDepth":"string","wallThickness":"string","backStructure":"string"}},'
        f'"steps":[{{"id":1,"title":"string","mode":"3D Blueprint","minutes":60,"desc":"string",'
        f'"cutShape":"string","filePoint":"string","joinPoint":"string","layerOrder":"string",'
        f'"errorProofCheck":"string","tip":"string",'
        f'"checkpoint":{{"id":"cp1","label":"string","ratio":0.65,"note":"string"}}}}]}}'
    )

    parts = [{"text": prompt}]
    for url in photos[:10]:
        img = extract_inline_image(url)
        if img:
            parts.append({"inline_data": img})

    if len(parts) < 2:
        raise ValueError("No valid image data provided.")

    body = json.dumps({
        "contents": [{"parts": parts}],
        "generationConfig": {"responseMimeType": "application/json"},
    }).encode("utf-8")

    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={api_key}"
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


class SwarnaHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def _send_json(self, code: int, obj: dict):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/api/health":
            return self._send_json(200, {
                "ok": True,
                "aiConfigured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                "model": GEMINI_MODEL,
            })
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/analyze":
            return self._send_json(404, {"error": "Not found"})

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            return self._send_json(503, {"error": "GEMINI_API_KEY_MISSING"})

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            result = call_gemini(api_key, payload)
            return self._send_json(200, result)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")[:300]
            return self._send_json(502, {"error": "UPSTREAM_ERROR", "detail": detail})
        except Exception as e:
            return self._send_json(500, {"error": "SERVER_ERROR", "detail": str(e)})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), SwarnaHandler)
    print(f"SwarnaShilpi AI server running on http://0.0.0.0:{PORT}")
    server.serve_forever()
