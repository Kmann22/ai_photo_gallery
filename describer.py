"""Turns a photo into a structured text description.

Two interchangeable describers return the same JSON shape:
  GeminiDescriber - a vision LLM writes rich descriptions (needs GEMINI_API_KEY; the photo is sent to Google)
  ClipDescriber   - offline zero-shot tagging with the CLIP vectors you already have (nothing leaves your machine)
"""
import json
import time

import numpy as np

import config
import quota

DESCRIPTION_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string", "description": "One or two factual sentences describing the photo."},
        "objects": {"type": "array", "items": {"type": "string"}, "description": "Notable visible objects."},
        "activities": {"type": "array", "items": {"type": "string"}, "description": "What people or animals are doing."},
        "scene": {"type": "string", "description": "Kind of place, e.g. beach, city street, restaurant, mountain trail."},
        "setting": {"type": "string", "enum": ["indoor", "outdoor", "unknown"]},
        "people_count": {"type": "integer", "description": "Number of people visible (0 if none)."},
        "mood": {"type": "string", "description": "One word for the overall mood, e.g. calm, festive, dramatic."},
    },
    "required": ["description", "objects", "activities", "scene", "setting", "people_count", "mood"],
}

PROMPT = """Describe this personal photo for a search index.
Be literal and specific: what is visible, where it seems to be, what people are doing, notable objects,
time of day or weather if obvious. Do not guess names of people. Return only JSON that matches the schema."""


class GeminiDescriber:
    source = "gemini"

    def __init__(self, api_key=None, model=None):
        from google import genai
        self.client = genai.Client(api_key=api_key or config.GEMINI_API_KEY)
        self.model = model or config.GEMINI_VISION_MODEL

    def describe(self, filename, image_path, clip_vector=None):
        from google.genai import types
        with open(image_path, "rb") as f:
            data = f.read()
        mime = "image/png" if image_path.lower().endswith(".png") else \
               "image/webp" if image_path.lower().endswith(".webp") else "image/jpeg"
        cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=DESCRIPTION_SCHEMA,
            temperature=0.2,
        )
        for attempt in range(4):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=[types.Part.from_bytes(data=data, mime_type=mime), PROMPT],
                    config=cfg)
                if not resp.text:
                    # Gemini answered with nothing (often a safety block); try once more, then give the reason
                    cand = resp.candidates[0] if resp.candidates else None
                    reason = getattr(cand, "finish_reason", None) or getattr(
                        getattr(resp, "prompt_feedback", None), "block_reason", None) or "unknown"
                    if attempt == 0:
                        continue
                    raise ValueError(f"Gemini returned no description (reason: {reason}); keeping the existing one")
                return _clean(json.loads(resp.text))
            except Exception as e:
                if quota.is_quota(e):
                    if quota.is_daily(e) or attempt == 3:
                        raise quota.QuotaExhausted(quota.explain(e)) from e
                    time.sleep(quota.retry_after(e))          # per-minute limit: wait as Gemini asks
                    continue
                if getattr(e, "code", None) in (500, 503) and attempt < 3:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise


class ClipDescriber:
    """Zero-shot tagging: compares the photo's CLIP vector with short text prompts."""
    source = "clip"

    SETTINGS = {"indoor": "a photo taken indoors", "outdoor": "a photo taken outdoors"}
    SCENES = ["beach", "mountains", "city street", "old town square", "forest", "park", "lake", "river",
              "countryside", "snowy landscape", "desert", "restaurant", "cafe", "kitchen", "living room",
              "bedroom", "office", "museum", "church interior", "concert", "stadium", "airport", "road trip",
              "garden", "harbour", "night city skyline", "classroom", "party", "wedding", "graduation ceremony"]
    PEOPLE = [(0, "a photo with no people in it"), (1, "a photo of one person"), (2, "a photo of two people"),
              (4, "a photo of a small group of people"), (12, "a photo of a large crowd of people")]
    TIMES = {"daytime": "a photo taken in daylight", "sunset": "a photo taken at sunset",
             "night": "a photo taken at night"}
    MOODS = ["calm", "joyful", "festive", "dramatic", "romantic", "busy", "gloomy", "cosy"]
    OBJECTS = ["car", "bicycle", "boat", "train", "airplane", "building", "church", "bridge", "tower", "statue",
               "fountain", "tree", "flowers", "sea", "sky", "clouds", "sunset", "snow", "mountain", "dog", "cat",
               "bird", "horse", "food", "drinks", "cake", "table", "chair", "laptop", "phone", "book", "camera",
               "street sign", "shop", "market", "umbrella", "sand", "rocks", "certificate", "graduation gown",
               "balloons", "candles", "painting", "screen", "guitar", "ball"]
    ACTIVITIES = ["walking", "posing for a photo", "eating", "drinking", "dancing", "swimming", "hiking", "cycling",
                  "driving", "celebrating", "playing sports", "working", "reading", "sightseeing", "shopping",
                  "relaxing", "cooking", "playing music"]

    def __init__(self):
        import clip_engine
        enc = lambda texts: clip_engine.encode_text(list(texts))
        self.t_setting = enc(self.SETTINGS.values())
        self.t_scene = enc(f"a photo of a {s}" for s in self.SCENES)
        self.t_people = enc(p for _, p in self.PEOPLE)
        self.t_time = enc(self.TIMES.values())
        self.t_mood = enc(f"a {m} photo" for m in self.MOODS)
        self.t_obj = enc(f"a photo with a {o} in it" for o in self.OBJECTS)
        self.t_act = enc(f"a photo of people {a}" for a in self.ACTIVITIES)

    @staticmethod
    def _probs(vec, mat):
        logits = 100.0 * (mat @ vec)
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def describe(self, filename, image_path=None, clip_vector=None):
        if clip_vector is None:
            import clip_engine
            from PIL import Image
            clip_vector = clip_engine.encode_image(Image.open(image_path))
        v = np.asarray(clip_vector, dtype="float32")
        setting = list(self.SETTINGS)[int(self._probs(v, self.t_setting).argmax())]
        scene = self.SCENES[int(self._probs(v, self.t_scene).argmax())]
        people = self.PEOPLE[int(self._probs(v, self.t_people).argmax())][0]
        tod = list(self.TIMES)[int(self._probs(v, self.t_time).argmax())]
        mood = self.MOODS[int(self._probs(v, self.t_mood).argmax())]
        obj_p = self._probs(v, self.t_obj)
        objects = [self.OBJECTS[i] for i in obj_p.argsort()[::-1][:4] if obj_p[i] > 1.5 / len(self.OBJECTS)]
        activities = []
        if people:
            act_p = self._probs(v, self.t_act)
            activities = [self.ACTIVITIES[i] for i in act_p.argsort()[::-1][:2] if act_p[i] > 2.0 / len(self.ACTIVITIES)]
        who = {0: "", 1: " with one person", 2: " with two people", 4: " with a small group of people",
               12: " with a crowd of people"}[people]
        text = f"An {setting} photo of a {scene}{who}, taken at {tod}." if tod != "daytime" else \
               f"An {setting} photo of a {scene}{who} in daylight."
        if objects:
            text += " Visible: " + ", ".join(objects) + "."
        if activities:
            text += " People appear to be " + " and ".join(activities) + "."
        return _clean({"description": text, "objects": objects, "activities": activities, "scene": scene,
                       "setting": setting, "people_count": people, "mood": mood})


def _clean(d):
    """Normalise whatever came back into the shape the database expects."""
    def as_list(x):
        if isinstance(x, str):
            x = [x]
        return [str(i).strip() for i in (x or []) if str(i).strip()][:12]
    try:
        people = int(d.get("people_count") or 0)
    except (TypeError, ValueError):
        people = 0
    setting = str(d.get("setting") or "unknown").lower()
    return {
        "description": str(d.get("description") or "").strip()[:600],
        "objects": as_list(d.get("objects")),
        "activities": as_list(d.get("activities")),
        "scene": str(d.get("scene") or "").strip()[:80] or None,
        "setting": setting if setting in ("indoor", "outdoor") else "unknown",
        "people_count": max(0, people),
        "mood": str(d.get("mood") or "").strip()[:40] or None,
    }


def make_describer(kind=None):
    """Pick the describer from config.DESCRIBER ('auto' | 'gemini' | 'clip')."""
    kind = (kind or config.DESCRIBER).lower()
    if kind == "gemini" or (kind == "auto" and config.LLM_ENABLED):
        if not config.GEMINI_API_KEY:
            raise RuntimeError("DESCRIBER=gemini needs GEMINI_API_KEY in your .env")
        return GeminiDescriber()
    return ClipDescriber()
