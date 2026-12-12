import os
from datetime import datetime, timezone
import streamlit as st

from groq_agent import (
    DEFAULT_GROQ_MODEL,
    RECOMMENDED_GROQ_MODELS,
    LengthType,
    LinkedInPostAgent,
    ToneType,
)
from linkedin_client import LinkedInClient


def get_config_value(key: str, default: str = "") -> str:
    """Reads a config value from environment variables first, then st.secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val.strip()
    try:
        if key in st.secrets and st.secrets[key] is not None:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


st.set_page_config(
    page_title="LinkedIn Post Agent",
    page_icon="💼",
    layout="wide",
)

# Initialize session state
st.session_state.setdefault("draft_post", "")
st.session_state.setdefault("publish_history", [])
st.session_state.setdefault("member_urn", get_config_value("LINKEDIN_PERSON_URN", ""))

st.title("💼 LinkedIn Post Agent")
st.caption("Generate, refine, and publish LinkedIn posts with Groq and the LinkedIn REST API.")

# --- Sidebar: API Keys & LinkedIn Configuration ---
with st.sidebar:
    st.header("Configuration")

    default_groq_key = get_config_value("GROQ_API_KEY", "")
    groq_api_key = st.text_input(
        "Groq API Key",
        value=default_groq_key,
        type="password",
        help="Loaded from GROQ_API_KEY environment variable or Streamlit Secrets if set.",
    )
    groq_model = st.selectbox(
        "Groq Model",
        options=RECOMMENDED_GROQ_MODELS,
        index=RECOMMENDED_GROQ_MODELS.index(DEFAULT_GROQ_MODEL),
    )

    st.divider()
    st.subheader("LinkedIn REST API")

    default_li_token = get_config_value("LINKEDIN_ACCESS_TOKEN", "")
    linkedin_token = st.text_input(
        "LinkedIn Access Token",
        value=default_li_token,
        type="password",
        help="OAuth 2.0 access token with 'w_member_social' (and 'openid' + 'profile' to auto-fetch URN).",
    )
    linkedin_version = st.text_input(
        "LinkedIn-Version Header (YYYYMM)",
        value="202605",
        help="Versioned LinkedIn REST API release date in YYYYMM format.",
    )
    visibility = st.selectbox("Post Visibility", options=["PUBLIC", "CONNECTIONS"], index=0)

    col_urn_1, col_urn_2 = st.columns([2, 1])
    with col_urn_1:
        member_urn_input = st.text_input(
            "Author Person URN",
            value=st.session_state.member_urn,
            placeholder="urn:li:person:...",
        )
    with col_urn_2:
        st.write("")
        st.write("")
        if st.button("Fetch URN", use_container_width=True):
            try:
                li = LinkedInClient(access_token=linkedin_token, api_version=linkedin_version)
                fetched_urn = li.get_member_urn(explicit_urn=member_urn_input)
                st.session_state.member_urn = fetched_urn
                st.success("URN resolved!")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.member_urn:
        st.caption(f"Active Author: `{st.session_state.member_urn}`")

# --- Main Layout: Left = Prompt Builder, Right = Editor & Publisher ---
left_col, right_col = st.columns([1, 1.15], gap="large")

with left_col:
    st.subheader("1. Brief & Generation Controls")

    topic = st.text_area(
        "Core Topic / Key Takeaway *",
        height=110,
        placeholder="e.g., Why shipping small weekly iterations beats months of stealth development for AI products.",
    )
    audience = st.text_input(
        "Target Audience",
        value="Software engineers, founders, and product builders",
    )

    c1, c2 = st.columns(2)
    with c1:
        tone: ToneType = st.selectbox(
            "Tone",
            options=[
                "Insightful & Analytical",
                "Storytelling & Personal",
                "Bold & Contrarian",
                "Actionable How-To",
                "Executive & Concise",
            ],
        )
    with c2:
        length: LengthType = st.selectbox(
            "Target Length",
            options=[
                "Short (100–150 words)",
                "Medium (150–250 words)",
                "Long (250–350 words)",
            ],
            index=1,
        )

    cta = st.text_input(
        "Call to Action (Optional)",
        placeholder="e.g., How do you balance speed and polish on your team?",
    )
    extra_context = st.text_area(
        "Supporting Points / Context (Optional)",
        height=85,
        placeholder="Include specific metrics, lessons learned, or examples to ground the post.",
    )
    include_hashtags = st.checkbox("Include 3–5 hashtags at the end", value=True)

    generate_clicked = st.button("✨ Generate Draft", type="primary", use_container_width=True)

    if generate_clicked:
        if not topic.strip():
            st.warning("Please enter a core topic before generating a post.")
        else:
            try:
                with st.spinner("Drafting post with Groq..."):
                    agent = LinkedInPostAgent(api_key=groq_api_key, model=groq_model)
                    draft = agent.generate_post(
                        topic=topic,
                        audience=audience,
                        tone=tone,
                        length=length,
                        call_to_action=cta,
                        include_hashtags=include_hashtags,
                        extra_context=extra_context,
                    )
                st.session_state.draft_post = draft
                st.rerun()
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

with right_col:
    st.subheader("2. Review, Edit & Publish")

    edited_draft = st.text_area(
        "Post Draft",
        value=st.session_state.draft_post,
        height=310,
        placeholder="Your generated LinkedIn post will appear here. You can also write or paste directly.",
    )
    st.session_state.draft_post = edited_draft

    word_count = len(edited_draft.split()) if edited_draft.strip() else 0
    char_count = len(edited_draft)
    st.caption(f"Words: **{word_count}** | Characters: **{char_count} / 3,000**")

    if char_count > 3000:
        st.warning("Post exceeds LinkedIn's typical 3,000-character limit. Trim before publishing.")

    # Quick AI Revision
    with st.expander("🛠️ Revise Draft with Groq"):
        revision_prompt = st.text_input(
            "Revision instruction",
            placeholder="e.g., Make the opening hook punchier and tighten the middle paragraphs.",
        )
        if st.button("Apply Revision", use_container_width=True):
            if not edited_draft.strip():
                st.warning("Draft is empty.")
            elif not revision_prompt.strip():
                st.warning("Enter a revision instruction.")
            else:
                try:
                    with st.spinner("Revising draft..."):
                        agent = LinkedInPostAgent(api_key=groq_api_key, model=groq_model)
                        revised = agent.revise_post(edited_draft, revision_prompt)
                    st.session_state.draft_post = revised
                    st.rerun()
                except Exception as exc:
                    st.error(f"Revision failed: {exc}")

    st.divider()
    confirm_publish = st.checkbox("I have reviewed the post and want to publish it live to LinkedIn.")

    if st.button(
        "🚀 Publish to LinkedIn",
        type="primary",
        disabled=not confirm_publish or not edited_draft.strip() or char_count > 3000,
        use_container_width=True,
    ):
        try:
            with st.spinner("Publishing to LinkedIn REST API..."):
                li = LinkedInClient(access_token=linkedin_token, api_version=linkedin_version)
                author_urn = li.get_member_urn(explicit_urn=member_urn_input)
                st.session_state.member_urn = author_urn
                result = li.publish_text_post(
                    text=edited_draft,
                    author_urn=author_urn,
                    visibility=visibility,
                )

            if result.success:
                st.success(f"{result.message} (URN: `{result.post_urn or 'N/A'}`)")
                st.session_state.publish_history.insert(
                    0,
                    {
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                        "urn": result.post_urn or "N/A",
                        "visibility": visibility,
                        "preview": edited_draft.strip().splitlines()[0][:90],
                    },
                )
            else:
                st.error(result.message)
        except Exception as exc:
            st.error(f"Publish failed: {exc}")

# --- Session Publish Log ---
if st.session_state.publish_history:
    st.divider()
    st.subheader("Published This Session")
    st.dataframe(st.session_state.publish_history, use_container_width=True, hide_index=True)
