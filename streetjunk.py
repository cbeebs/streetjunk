#!/usr/bin/env python3
"""StreetJunk daily edition: research -> image -> QA -> caption -> Instagram.

MODE=dry_run   make an image, post nothing (saved under editions/test/)
MODE=ig_check  check the Instagram token and account only, post nothing
MODE=publish_now  full run, posts to Instagram as soon as the image is ready (use for the first real test)
MODE=publish   full run: waits until 07:00 London, then posts to @streetjunk via the Instagram API
               (if run after 07:00 it posts immediately)
"""
import base64, datetime as dt, io, json, os, random, subprocess, sys, time
from pathlib import Path
from zoneinfo import ZoneInfo

import anthropic
import requests
from PIL import Image

LONDON = ZoneInfo("Europe/London")
ROOT = Path(__file__).parent
MODE = os.environ.get("MODE", "dry_run")
TEXT_MODEL = os.environ.get("TEXT_MODEL") or "claude-sonnet-5-5"
IMAGE_MODEL = os.environ.get("IMAGE_MODEL") or "gpt-image-2"
IG_VER = os.environ.get("IG_API_VERSION") or "v27.0"
IG = f"https://graph.facebook.com/{IG_VER}"  # Instagram API with Unified Login
IG_TOKEN = os.environ.get("IG_ACCESS_TOKEN", "")
IG_USER = os.environ.get("IG_USER_ID", "")
REPO = os.environ.get("GITHUB_REPOSITORY", "cbeebs/streetjunk")
BRANCH = os.environ.get("GITHUB_REF_NAME", "main")
client = anthropic.Anthropic()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False))


def git_push(msg):
    subprocess.run(["git", "add", "editions"], check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode == 0:
        return
    subprocess.run(["git", "commit", "-m", msg], check=True)
    for _ in range(4):
        if subprocess.run(["git", "push"]).returncode == 0:
            return
        subprocess.run(["git", "pull", "--rebase"])
        time.sleep(3)
    raise RuntimeError("git push failed")


# ---------- Claude helpers ----------
def extract_json(text):
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < 0:
        raise ValueError("no JSON in model output")
    return json.loads(text[a:b + 1])


def claude_text(system, content, tools=None, max_tokens=8000):
    msgs = [{"role": "user", "content": content}]
    kw = {"tools": tools} if tools else {}
    for _ in range(8):
        r = client.messages.create(model=TEXT_MODEL, max_tokens=max_tokens, system=system, messages=msgs, **kw)
        if r.stop_reason == "pause_turn":
            msgs.append({"role": "assistant", "content": r.content})
            continue
        break
    return "".join(b.text for b in r.content if b.type == "text")


def claude_json(system, content, tools=None, max_tokens=8000):
    text = claude_text(system, content, tools, max_tokens)
    for attempt in range(3):
        try:
            return extract_json(text)
        except Exception as e:
            log("JSON problem, asking for a repair:", e)
            text = claude_text("You repair broken JSON. Output only the corrected JSON object. Escape any double quotes inside strings and remove any trailing text.",
                               f"Error: {e}\n\nBROKEN JSON:\n{text}", max_tokens=max_tokens)
    return extract_json(text)


def history_summary():
    rows = []
    for p in sorted((ROOT / "editions").glob("20*.json"))[-10:]:
        try:
            d = json.loads(p.read_text())
            if d.get("status") not in ("published", "scheduled", "generated"):
                continue
            rows.append({"date": d.get("date"), "concept": d.get("concept"), "layout": d.get("layout"),
                         "mood": d.get("mood"), "palette": d.get("palette"),
                         "standout_features": d.get("standout_features"),
                         "continuing_threads": d.get("continuing_threads"),
                         "stories": [x.get("summary", "")[:160] for x in d.get("stories", [])]})
        except Exception:
            pass
    return rows


def research(target, window_start, window_end):
    brief = (ROOT / "brief.md").read_text()
    # Step 1: web research, plain-text notes (no JSON to get wrong)
    notes = claude_text(
        "You are a global news researcher for StreetJunk. Use web search extensively. Report only real, verified events.",
        f"""Edition date (London): {target}. Editorial window: {window_start} to {window_end} (Europe/London).
Recent editions (avoid repeating stories): {json.dumps(history_summary())}

The run happens in the early morning, so little will have happened overnight in Europe: use the FULL 24 hours and favour the freshest developments (including stories breaking in Asia, Oceania and the Americas).
Search globally (about 12 searches across continents; include non-English and regional/local sources, not just US/UK media). Find 8-10 real stories from the window with a balanced spread: geopolitics, conflict or humanitarian, science/tech, nature, sport, culture, humour or absurdity, and something hopeful. Verify each against reliable reporting.
For each story write one short block: summary (one or two sentences, plain words), publication, url, published date, location, status (confirmed, developing or alleged), and whether it repeats a story from the recent editions above (new, or continuing with what the new development is).
Plain text list only.""",
        tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 20}], max_tokens=6000)
    log("research notes collected:", len(notes), "chars")
    # Step 2: design + JSON, no tools
    system = "You are the editorial director and art director of StreetJunk. Reply with a single valid JSON object only. Do not use double quotes inside string values (use single quotes). No line breaks inside strings."
    user = f"""MASTER BRIEF:
{brief}

VERIFIED STORY NOTES FOR {target}:
{notes}

RECENT EDITIONS (for repetition control): {json.dumps(history_summary())}

REPETITION GUIDANCE (loose, use judgement):
- Prefer fresh stories over ones already covered recently, and avoid several stories from the same event dominating.
- A genuinely dominant story may come back. If it does, keep its recurring characters, symbols and themes (note them in continuing_threads), but change the narrative moment, surroundings, other scenes, monumental elements, layout and palette so the picture still feels new.
- Aim for a layout that differs from recent ones, but this is a preference, not a hard rule.

Task:
1. Convert the notes into the stories list (keep 8-10).
2. Design ONE coherent miniature-world composition for the day (not separate scenes), with 2-4 monumental standout elements, plus mood and palette notes.
3. Write scene_description: a detailed, concrete visual description of the whole image (landscape, monumental elements, crowd groups, small hidden details tied to the stories), 250-400 words. It must contain NO text, signage, letters, logos or flags with writing. Do not depict identifiable real people photorealistically; use caricature archetypes and symbols. Treat tragedy with dignity.
4. Score the day as a whole, integers 0-9: T tension, G grief and suffering, A absurdity, H hope, W wonder.

JSON schema:
{{"stories":[{{"summary":"","publication":"","url":"","published":"YYYY-MM-DD","location":"","status":"confirmed"}}],
"concept":"one sentence","layout":"one sentence on where the main elements sit","continuing_threads":[""],"mood":"","palette":"","standout_features":[""],"scene_description":"","scores":{{"T":0,"G":0,"A":0,"H":0,"W":0}},"editorial_notes":""}}"""
    return claude_json(system, user, max_tokens=6000)


STYLE_PROMPT = """Create a portrait 4:5 illustration in the exact visual language of the reference images (the first reference is the principal guide for colour, tone and aesthetic; do not copy any composition from them).
Dense, panoramic, interconnected miniature world with hundreds of tiny, individually drawn, highly varied people and small scenes; monumental elements emerging from the crowd; a sophisticated, slightly dystopian Where's Wally for adults, independent graphic design from Copenhagen, London and New York.
Hand-drawn, imperfect, idiosyncratic characters: different silhouettes, proportions, expressions and postures, uneven eyes, unusual faces, crooked stances, wobbly ink outlines, uneven line weight, rough screen-print and printed-paper texture, grain, imperfect fills, subtle misregistration. Muted dusty aged palette (dusty reds, sage greens, faded blues, muted yellows, ochre, rust, charcoal, off-white) adapted to the mood. No empty areas; many small discoveries rewarding close inspection.
ABSOLUTELY NO words, letters, numbers, headlines, slogans, labels, signs with writing, typography, logos, signatures or watermarks anywhere. No title or caption in the image. Not glossy, not vector-perfect, not children's cartoon, not stock art.

TODAY'S EDITION
Mood: {mood}
Palette: {palette}
Standout features: {standouts}
Scene: {scene}
"""


# ---------- images ----------
PRINCIPAL_HINTS = ("C47F1EE3", "01")  # file name contains/starts with this = the main style reference


def pick_references():
    exts = (".png", ".jpg", ".jpeg", ".webp")
    folders = [ROOT / "references", ROOT]  # images in the repo root also count
    refs = sorted({p for f in folders if f.exists() for p in f.iterdir() if p.is_file() and p.suffix.lower() in exts})
    if not refs:
        raise RuntimeError("no reference images found")
    main = []
    for h in PRINCIPAL_HINTS:
        main = [p for p in refs if (h in p.name if len(h) > 2 else p.name.startswith(h))]
        if main:
            break
    main = main[:1] or refs[:1]
    others = [p for p in refs if p not in main]
    chosen = main + random.sample(others, min(3, len(others)))
    out = []
    for p in chosen:
        im = Image.open(p).convert("RGB")
        im.thumbnail((1024, 1024))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        out.append((p.name, buf.getvalue()))
    return out


def generate_image(prompt, refs):
    last = None
    for size in ("1280x1600", "1024x1536"):
        files = [("image[]", (n + ".jpg", b, "image/jpeg")) for n, b in refs]
        data = {"model": IMAGE_MODEL, "prompt": prompt, "quality": "high", "size": size, "n": "1"}
        r = requests.post("https://api.openai.com/v1/images/edits",
                          headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
                          data=data, files=files, timeout=900)
        if r.status_code == 200:
            return Image.open(io.BytesIO(base64.b64decode(r.json()["data"][0]["b64_json"]))).convert("RGB")
        last = f"{r.status_code} {r.text[:400]}"
        log("image request failed:", last)
        if r.status_code in (429, 500, 502, 503):
            time.sleep(20)
    raise RuntimeError("OpenAI image generation failed: " + str(last))


def to_4x5(im):
    w, h = im.size
    if w / h > 0.8:
        nw = int(h * 0.8)
        im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w / 0.8)
        im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return im


def qa(path):
    im = Image.open(path)
    im.thumbnail((1800, 1800))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode()
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
               {"type": "text", "text": """Quality-check this StreetJunk artwork. Reply with JSON only:
{"pass":true|false,"issues":["..."]}
FAIL if any of: legible words, letters, numbers, logos, signatures or watermarks anywhere; large empty or simplistic areas; not a dense crowded miniature world; glossy or generic AI look; repetitive identical faces; badly broken anatomy or melted details across main figures; offensive stereotype imagery; cropped or broken composition. Minor imperfections are fine because the style is hand-drawn."""}]
    return claude_json("You are a strict art director.", content, max_tokens=800)


# ---------- Instagram ----------
def ig_headers():
    return {"Authorization": "Bearer " + IG_TOKEN}


def refresh_token():
    """Unified Login tokens are system-user tokens; nothing to refresh here."""
    return


def ig_check():
    r = requests.get(f"{IG}/me/assigned_instagram_accounts", params={"fields": "id,username"}, headers=ig_headers(), timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Instagram token check failed {r.status_code}: {r.text[:400]}")
    accounts = r.json().get("data", [])
    log("Instagram accounts this token can use:", accounts)
    for acc in accounts:
        print(f"ACCOUNT: @{acc.get('username')}  ID: {acc.get('id')}")
    if not IG_USER:
        print("Add the ID above as the GitHub secret IG_USER_ID, then run ig_check again.")
        return accounts
    r2 = requests.get(f"{IG}/{IG_USER}", params={"fields": "id,username"}, headers=ig_headers(), timeout=60)
    if r2.status_code != 200:
        raise RuntimeError(f"IG_USER_ID not usable {r2.status_code}: {r2.text[:400]}")
    log("Account OK:", r2.json())
    return accounts


def already_posted(caption):
    r = requests.get(f"{IG}/{IG_USER}/media", params={"fields": "id,caption,permalink,timestamp", "limit": 10},
                     headers=ig_headers(), timeout=60)
    if r.status_code == 200:
        for m in r.json().get("data", []):
            if (m.get("caption") or "").strip() == caption:
                return m
    return None


def ig_publish(caption, url):
    for _ in range(12):  # wait for raw.githubusercontent.com to serve the new file
        if requests.head(url, timeout=30).status_code == 200:
            break
        time.sleep(5)
    data = {"image_url": url, "caption": caption, "is_ai_generated": "true"}
    r = requests.post(f"{IG}/{IG_USER}/media", data=data, headers=ig_headers(), timeout=120)
    if r.status_code == 400 and "is_ai_generated" in r.text:
        log("is_ai_generated not accepted on this host; retrying without it")
        data.pop("is_ai_generated")
        r = requests.post(f"{IG}/{IG_USER}/media", data=data, headers=ig_headers(), timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"Instagram container failed {r.status_code}: {r.text[:500]}")
    cid = r.json()["id"]
    for _ in range(30):
        st = requests.get(f"{IG}/{cid}", params={"fields": "status_code,status"}, headers=ig_headers(), timeout=60).json()
        log("container status:", st)
        if st.get("status_code") == "FINISHED":
            break
        if st.get("status_code") in ("ERROR", "EXPIRED"):
            raise RuntimeError("Instagram container error: " + json.dumps(st))
        time.sleep(5)
    else:
        raise RuntimeError("Instagram container never finished")
    r = requests.post(f"{IG}/{IG_USER}/media_publish", data={"creation_id": cid}, headers=ig_headers(), timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"Instagram publish failed {r.status_code}: {r.text[:500]}")
    mid = r.json()["id"]
    info = requests.get(f"{IG}/{mid}", params={"fields": "id,permalink,timestamp,caption"}, headers=ig_headers(), timeout=60)
    if info.status_code != 200:
        raise RuntimeError("Published but could not read the post back: " + info.text[:300])
    return mid, info.json()


# ---------- modes ----------
def run_edition():
    now = dt.datetime.now(LONDON)
    target = now.date()
    publish = MODE in ("publish", "publish_now")
    stamp = str(target) if publish else "test/" + now.strftime("%Y%m%d-%H%M%S")
    rec_path, img_path = ROOT / "editions" / f"{stamp}.json", ROOT / "editions" / f"{stamp}.jpg"
    rec = {"date": str(target), "mode": MODE, "status": "started", "stage": "start", "started": now.isoformat()}
    if publish and rec_path.exists():
        old = json.loads(rec_path.read_text())
        if old.get("status") in ("published", "scheduled"):
            log("edition already published for", target, "- nothing to do")
            return
        if old.get("status") == "generated" and img_path.exists():
            rec = old
            log("resuming from generated image")
    try:
        if rec["status"] != "generated":
            rec["stage"] = "research"
            window_end = now.replace(minute=0, second=0, microsecond=0)
            data = None
            for attempt in range(3):
                try:
                    data = research(target, (window_end - dt.timedelta(hours=24)).isoformat(), window_end.isoformat())
                    break
                except Exception as e:
                    log("research attempt failed:", e)
                    time.sleep(15)
            if not data:
                raise RuntimeError("research failed after 3 attempts")
            rec.update(stories=data["stories"], concept=data["concept"], layout=data.get("layout", ""),
                       continuing_threads=data.get("continuing_threads", []), mood=data["mood"], palette=data["palette"],
                       standout_features=data["standout_features"], scene_description=data["scene_description"],
                       scores={k: max(0, min(9, int(v))) for k, v in data["scores"].items()},
                       editorial_notes=data.get("editorial_notes", ""))
            doy = target.timetuple().tm_yday
            s = rec["scores"]
            rec["caption"] = f"SJ/{target.year}.{doy:03d} // T{s['T']:02d}-G{s['G']:02d}-A{s['A']:02d}-H{s['H']:02d}-W{s['W']:02d}"
            rec["stage"] = "image"
            prompt = STYLE_PROMPT.format(mood=rec["mood"], palette=rec["palette"],
                                         standouts="; ".join(rec["standout_features"]), scene=rec["scene_description"])
            ok = False
            for attempt in range(1, 4):
                refs = pick_references()
                rec["references_used"] = [n for n, _ in refs]
                im = to_4x5(generate_image(prompt, refs))
                img_path.parent.mkdir(parents=True, exist_ok=True)
                im.save(img_path, "JPEG", quality=95)
                verdict = qa(img_path)
                rec.setdefault("qa", []).append(verdict)
                log(f"attempt {attempt} QA:", verdict)
                if verdict.get("pass"):
                    ok = True
                    break
            if not ok:
                raise RuntimeError("image failed QA 3 times; not publishing")
            rec["status"], rec["stage"], rec["image"] = "generated", "saved", img_path.name
            save(rec_path, rec)
            git_push(f"edition {stamp} ({MODE})")
        if not publish:
            rec["status"] = "test_complete"
            save(rec_path, rec)
            git_push(f"test edition {stamp}")
            print("DRY RUN COMPLETE. Caption:", rec["caption"], "| image:", img_path.name)
            return
        rec["stage"] = "instagram"
        if not IG_USER:
            raise RuntimeError("IG_USER_ID secret is missing")
        ig_check()
        pub_dt = dt.datetime.combine(target, dt.time(7, 0), LONDON)
        while MODE == "publish" and dt.datetime.now(LONDON) < pub_dt:  # hold until 07:00 London (publish_now skips this)
            time.sleep(min(60, max(1, (pub_dt - dt.datetime.now(LONDON)).total_seconds())))
        prior = already_posted(rec["caption"])  # guards against double posting after a partial failure
        if prior:
            mid, info = prior["id"], prior
            log("this edition is already on Instagram; not posting again")
        else:
            url = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/editions/{stamp}.jpg"
            mid, info = ig_publish(rec["caption"], url)
        rec.update(instagram_media_id=mid, instagram_permalink=info.get("permalink"), instagram_timestamp=info.get("timestamp"),
                   status="published", stage="done", confirmed_at=dt.datetime.now(LONDON).isoformat())
        save(rec_path, rec)
        git_push(f"published {stamp}")
        print("PUBLISHED", rec["caption"], info.get("permalink"))
    except Exception as e:
        rec.update(status="failed" if rec.get("status") != "generated" else "generated", error=str(e), failed_stage=rec.get("stage"))
        save(rec_path, rec)
        try:
            git_push(f"failure record {stamp}")
        except Exception:
            pass
        raise


if __name__ == "__main__":
    log("mode:", MODE, "| text model:", TEXT_MODEL, "| image model:", IMAGE_MODEL)
    if MODE == "ig_check":
        ig_check()
        print("INSTAGRAM CHECK DONE (nothing was posted)")
    else:
        run_edition()
