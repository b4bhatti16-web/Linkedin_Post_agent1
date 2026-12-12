"""LinkedIn Post Agent: Streamlit + Groq + LinkedIn REST API."""
import hashlib
import hmac
import os
import re
import time
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq

st.set_page_config(page_title="LinkedIn Post Agent", page_icon="✍️", layout="centered")

MODEL = "openai/gpt-oss-120b"
API_VERSION = "202606"  # LinkedIn retires old versions; bump about once a year
CHUNK_LIMIT = 2950
RESERVED = set("\\|{}@[]()<>#*_~")  # LinkedIn "little text" reserved characters

SYSTEM_PROMPT = """You are an expert LinkedIn SEO and inbound lead-generation writer.
Write one post about the user's topic:
- A strong hook in the first 2 lines, containing the main search keywords.
- Short paragraphs with practical, scannable insights; use "- " for bullets.
- A low-friction call to action (comment a word or send a DM).
- End with 3 to 5 relevant hashtags.
Never invent statistics, clients, results or personal experiences.
Aim for under 2,500 characters unless the user asks for long form.
Return only the post, with no preamble and no code fences."""


# ---------- Configuration ----------
def secret(name: str) -> str:
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets.toml (local runs using env vars)
        value = None
    value = str(value or os.environ.get(name, ""))
    return "".join(ch for ch in value if ord(ch) < 128).strip().strip("\"'")


GROQ_API_KEY = secret("GROQ_API_KEY")
CLIENT_ID = secret("LINKEDIN_CLIENT_ID")
CLIENT_SECRET = secret("LINKEDIN_CLIENT_SECRET")
REDIRECT_URI = secret("LINKEDIN_REDIRECT_URI")


# ---------- Formatting ----------
def style(text: str, upper: int, lower: int, digit: int | None = None) -> str:
    out = []
    for ch in text:
        if "A" <= ch <= "Z":
            ch = chr(upper + ord(ch) - ord("A"))
        elif "a" <= ch <= "z":
            ch = chr(lower + ord(ch) - ord("a"))
        elif digit and "0" <= ch <= "9":
            ch = chr(digit + ord(ch) - ord("0"))
        out.append(ch)
    return "".join(out)


def bold(m):
    return style(m.group(1), 0x1D5D4, 0x1D5EE, 0x1D7EC)


def italic(m):
    return style(m.group(1), 0x1D608, 0x1D622)


def bold_italic(m):
    return style(m.group(1), 0x1D63C, 0x1D656, 0x1D7EC)


def format_for_linkedin(text: str) -> str:
    """Convert Markdown to LinkedIn-friendly Unicode. Safe to run twice."""
    kept = []

    def keep(m):  # shield URLs and hashtags behind private-use characters
        kept.append(m.group(0))
        return chr(0xE000 + len(kept) - 1)

    text = text.replace("\r\n", "\n")
    text = re.sub(r"(?m)^[ \t]*```.*$\n?", "", text).replace("`", "")
    text = re.sub(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)", r"\1: \2", text)
    text = re.sub(r"https?://[^\s)\]*]+", keep, text)
    text = re.sub(r"(?<![\w&])#\w+", keep, text)
    text = re.sub(r"(?m)^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", "", text)
    text = re.sub(r"(?m)^([ \t]*)[-*][ \t]+", r"\1• ", text)
    text = re.sub(
        r"(?m)^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*$",
        lambda m: style(m.group(1).replace("**", ""), 0x1D5D4, 0x1D5EE, 0x1D7EC),
        text,
    )
    rules = [
        (r"\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*", bold_italic),
        (r"\*\*(?=\S)(.+?)(?<=\S)\*\*", bold),
        (r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)", bold),
        (r"(?<![:/\w])//(?=\S)([^\n]+?)(?<=\S)//(?![/\w])", bold),
        (r"(?<![\w*])\*(?=[^\s*])([^\n]+?)(?<=[^\s*])\*(?![\w*])", italic),
        (r"(?<!\w)_(?=[^\s_])([^\n]+?)(?<=[^\s_])_(?!\w)", italic),
    ]
    for pattern, func in rules:
        text = re.sub(pattern, func, text)
    for i, original in enumerate(kept):
        text = text.replace(chr(0xE000 + i), original)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ---------- Splitting and escaping ----------
def cost(ch: str) -> int:
    """Conservative size: UTF-16 units, plus one for an escape backslash."""
    return (2 if ord(ch) > 0xFFFF else 1) + (ch in RESERVED)


def size(text: str) -> int:
    return sum(map(cost, text))


def split_into_linkedin_chunks(text: str, limit: int = CHUNK_LIMIT) -> list[str]:
    text = text.strip()
    if size(text) <= limit:
        return [text] if text else []
    room = limit - 20  # space for the "(i/N)" label
    chunks = []
    while size(text) > room:
        used = end = 0
        while used + cost(text[end]) <= room:
            used += cost(text[end])
            end += 1
        window = text[:end]
        cut = 0
        for pattern in (r"\n\n", r"[.!?…](?=\s)", r"\n", r"\s"):
            ends = [m.end() for m in re.finditer(pattern, window)]
            if ends and ends[-1] > end // 3:
                cut = ends[-1]
                break
        cut = cut or end
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        chunks.append(text)
    return [f"({i}/{len(chunks)})\n\n{c}" for i, c in enumerate(chunks, 1)]


def escape_little_text(text: str) -> str:
    """Escape reserved characters, keeping hashtags clickable."""
    def esc(s):
        return "".join("\\" + c if c in RESERVED else c for c in s)

    parts = re.split(r"(?<![\w&])#(\w+)", text)  # odd items are hashtags
    return "".join(
        "{hashtag|\\#|" + esc(p) + "}" if i % 2 else esc(p)
        for i, p in enumerate(parts)
    )


# ---------- LinkedIn OAuth ----------
def sign_state(stamp: str) -> str:
    return hmac.new(CLIENT_SECRET.encode(), stamp.encode(), hashlib.sha256).hexdigest()


def auth_url() -> str:
    stamp = str(int(time.time()))
    return "https://www.linkedin.com/oauth/v2/authorization?" + urlencode({
        "response_type": "code",
        "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI,
        "scope": "openid profile w_member_social",
        "state": f"{stamp}.{sign_state(stamp)}",
    })


def show_http_error(label: str, response: requests.Response):
    st.error(f"{label} failed: HTTP {response.status_code}")
    st.code(response.text or "(empty response body)")


def handle_oauth_redirect():
    params = st.query_params
    if "error" in params:
        message = params.get("error_description", params["error"])
        st.query_params.clear()
        st.error(f"LinkedIn sign-in was not completed: {message}")
        return
    if "code" not in params:
        return
    code, state = params["code"], params.get("state", "")
    st.query_params.clear()  # codes are single-use
    stamp, _, signature = state.partition(".")
    if not (stamp.isdigit() and time.time() - int(stamp) < 900
            and hmac.compare_digest(signature.encode(), sign_state(stamp).encode())):
        st.error("That sign-in link expired or is invalid. Please connect again.")
        return
    try:
        token_res = requests.post(
            "https://www.linkedin.com/oauth/v2/accessToken",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": CLIENT_ID,
                "client_secret": CLIENT_SECRET,
                "redirect_uri": REDIRECT_URI,
            },
            timeout=30,
        )
        if token_res.status_code != 200:
            return show_http_error("Token exchange", token_res)
        token = token_res.json()["access_token"]
        user_res = requests.get(
            "https://api.linkedin.com/v2/userinfo",
            headers={"Authorization": f"Bearer {token}"},
            timeout=30,
        )
        if user_res.status_code != 200:
            return show_http_error("Profile lookup", user_res)
        user = user_res.json()
        st.session_state.token = token
        st.session_state.urn = f"urn:li:person:{user['sub']}"
        st.session_state.name = user.get("name") or "LinkedIn member"
    except (requests.RequestException, KeyError, ValueError) as exc:
        st.error(f"Could not connect to LinkedIn: {exc}")
        return
    st.rerun()


# ---------- Generate and publish ----------
def generate_post(topic: str) -> str:
    result = Groq(api_key=GROQ_API_KEY).chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Topic: {topic}"},
        ],
        temperature=0.7,
        max_completion_tokens=4000,
        reasoning_effort="low",
    )
    post = format_for_linkedin(result.choices[0].message.content or "")
    if not post:
        raise ValueError("The model returned an empty post. Please try again.")
    return post


def publish(chunks: list[str]):
    # Remember progress so a retry never re-posts parts that already succeeded.
    key = hashlib.sha256((st.session_state.urn + "".join(chunks)).encode()).hexdigest()
    progress = st.session_state.setdefault("progress", {})
    done = progress.get(key, 0)
    if done == len(chunks):
        st.info("This draft is already published. Edit it to post again.")
        return
    headers = {
        "Authorization": f"Bearer {st.session_state.token}",
        "Linkedin-Version": API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }
    for index in range(done, len(chunks)):
        body = {
            "author": st.session_state.urn,
            "commentary": escape_little_text(chunks[index]),
            "visibility": "PUBLIC",
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        try:
            res = requests.post("https://api.linkedin.com/rest/posts",
                                headers=headers, json=body, timeout=30)
        except requests.RequestException as exc:
            st.error(f"Network error on part {index + 1}: {exc}. "
                     "Check your profile before retrying.")
            return
        if res.status_code != 201:
            show_http_error(f"Publishing part {index + 1} of {len(chunks)}", res)
            if res.status_code == 401:
                st.warning("Your session expired. Disconnect and connect again.")
            return
        progress[key] = index + 1
        st.success(f"Published part {index + 1} of {len(chunks)}")
        post_id = res.headers.get("x-restli-id")
        if post_id:
            st.markdown(f"[View post](https://www.linkedin.com/feed/update/{post_id}/)")
        if index + 1 < len(chunks):
            time.sleep(2)


# ---------- Interface ----------
st.title("LinkedIn Post Agent")

if not all([GROQ_API_KEY, CLIENT_ID, CLIENT_SECRET, REDIRECT_URI]):
    st.error("This app isn't set up yet. Please contact the app owner.")
    st.stop()

handle_oauth_redirect()
connected = "token" in st.session_state

if connected:
    left, right = st.columns([4, 1], vertical_alignment="center")
    left.success(f"Connected to LinkedIn as {st.session_state.name}")
    if right.button("Disconnect", use_container_width=True):
        for k in ("token", "urn", "name"):
            st.session_state.pop(k, None)
        st.rerun()
else:
    st.link_button("Connect LinkedIn (Sign in with Google)", auth_url(),
                   use_container_width=True)
    st.caption('LinkedIn opens in a new tab. Choose "Sign in with Google" there '
               "if you see it, then continue in that tab.")

topic = st.text_input("Enter your topic")
if st.button("Generate LinkedIn Post", type="primary", use_container_width=True):
    if not topic.strip():
        st.warning("Enter a topic first.")
    else:
        try:
            with st.spinner("Writing your post..."):
                st.session_state.draft = generate_post(topic.strip())
        except Exception as exc:
            st.error(f"Generation failed (HTTP {getattr(exc, 'status_code', 'n/a')})")
            response = getattr(exc, "response", None)
            st.code(response.text if response is not None else str(exc))

if "draft" in st.session_state:
    # max_chars turns on Streamlit's as-you-type counter
    draft = st.text_area("Your draft", key="draft", height=420, max_chars=50000)
    final = format_for_linkedin(draft)
    chunks = split_into_linkedin_chunks(final)
    st.caption(f"{len(final):,} characters. Publishes as {len(chunks)} post(s).")
    if len(chunks) > 1:
        with st.expander("Preview the split"):
            for chunk in chunks:
                st.text(chunk)
    if st.button("Publish to LinkedIn", disabled=not (connected and chunks),
                 use_container_width=True):
        with st.spinner("Publishing..."):
            publish(chunks)
    if not connected:
        st.caption("Connect LinkedIn above to publish.")
