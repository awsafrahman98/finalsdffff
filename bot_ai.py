# bot_ai.py
# Tigris Bot — AI-enabled (HuggingFace). Savage + Smart Banglish tone.
import os
import random
import re
import asyncio
import textwrap
from dotenv import load_dotenv

load_dotenv()

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")  # optional: HuggingFace Inference API token
USE_LOCAL_MODEL = os.getenv("USE_LOCAL_MODEL", "true").lower() in ("1", "true", "yes")

# Discord imports
import discord
from discord.ext import commands

# Optional imports for HF / local model
requests = None
pipeline = None
torch = None
transformers = None

if HF_API_TOKEN:
    import requests

if USE_LOCAL_MODEL and not HF_API_TOKEN:
    # local model path: will download distilgpt2 if not present
    try:
        import torch
        from transformers import pipeline, set_seed
        transformers = True
    except Exception as e:
        # If transformers/torch not installed, we will fall back to a simple template reply later
        pipeline = None
        torch = None

intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents, help_command=None)

# Personality lines (savage + smart + chill flavor)
START_PROMPT_SYSTEM = (
    "You are Tigris Bot — a Savage + Smart Banglish assistant. "
    "Reply in Banglish (mix of Bangla and English). Be witty, slightly savage but helpful. "
    "Keep replies short (1-5 sentences) and clear. Use casual words like 'bro', 'bhaI', 'ki', 'kintu'. "
    "If asked for step-by-step help, produce concise numbered steps. Avoid profanity."
)

JOKES = [
    "Tor ping ta legendary—9000ms. Upgrade korle valo hoy. 😏",
    "Bro, amar brain 200% overclocked. Tui ki ready? 🤖",
    "Assignment e cheat korte chaile amar kache ekta logic ache—but mone rakh, porashona valo. 😼"
]

COOL_PHRASES = [
    "Bro chill, ami achi — bol.",
    "Ki obostha bhai? bol ekta.",
    "Hmm interesting bro, dekhi kisu korte pari."
]

def savage_style(text: str) -> str:
    """
    Wrap a generated or canned reply into the Savage+Smart Banglish persona.
    Ensures shortness and Banglish flavor.
    """
    # small replacements to add Banglish flavor
    text = text.strip()
    # ensure ends politely
    if not text.endswith(('.', '!', '?')):
        text += '.'
    prefix = random.choice(["Dekho bro,", "Sun bro,", "Dekhe dekh,"])
    suffix = random.choice([" Ki bolish?", " Bujhle bolo.", " Chill kor."])
    # 40% chance to be more savage
    if random.random() < 0.4:
        prefix = random.choice(["Arekto logic use kor, bro —", "Come on bro, fokir noi —"])
        suffix = random.choice([" Bhalo kore bujhe nao.", " Tumi try kor."])
    # combine but keep short
    out = f"{prefix} {text} {suffix}"
    # small Bangla tokens
    out = out.replace(" yes", " ha").replace(" no", " na")
    return out

# --- HuggingFace Inference API call (if HF_API_TOKEN provided) ---
def hf_api_generate(prompt: str, model: str = "bigscience/bloomz-560m", max_tokens: int = 120):
    """
    Call HuggingFace Inference API using HF_API_TOKEN. Model selection defaults to a smaller instruction-following model.
    Returns text or None on error.
    """
    if not HF_API_TOKEN:
        return None
    try:
        headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
        # we use the text-generation endpoint
        API_URL = f"https://api-inference.huggingface.co/models/{model}"
        payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_tokens, "temperature": 0.7, "top_p": 0.9}}
        resp = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            # HF may return a list with 'generated_text'
            if isinstance(data, dict) and data.get("error"):
                return None
            if isinstance(data, list) and "generated_text" in data[0]:
                return data[0]["generated_text"]
            # some models return plain text
            if isinstance(data, str):
                return data
            # try to extract text
            for item in data:
                if isinstance(item, dict) and "generated_text" in item:
                    return item["generated_text"]
        return None
    except Exception:
        return None

# --- Local small model generation (distilgpt2) if HF_API_TOKEN not set and transformers installed ---
_local_generator = None
if USE_LOCAL_MODEL and not HF_API_TOKEN:
    try:
        from transformers import pipeline, set_seed
        _local_generator = pipeline("text-generation", model="distilgpt2", device=0 if torch and torch.cuda.is_available() else -1)
        set_seed(42)
    except Exception:
        _local_generator = None

def local_generate(prompt: str, max_length: int = 120):
    """
    Use local transformers pipeline if available to generate text.
    Returns text or None.
    """
    if not _local_generator:
        return None
    try:
        out = _local_generator(prompt, max_length=max_length, num_return_sequences=1, do_sample=True, top_p=0.9, temperature=0.7)
        if isinstance(out, list) and len(out) > 0 and "generated_text" in out[0]:
            return out[0]["generated_text"]
        return None
    except Exception:
        return None

async def ai_reply(user_content: str) -> str:
    """
    Produce an AI reply. Priority:
      1) HuggingFace Inference API (if HF_API_TOKEN)
      2) Local DistilGPT2 (if available)
      3) Simple template fallback
    The function will encourage the model to reply in Savage + Smart Banglish.
    """
    # create an instruction-style prompt
    instruction = textwrap.dedent(f"""
    {START_PROMPT_SYSTEM}

    User: \"\"\"{user_content}\"\"\"

    Assistant (reply short, 1-5 sentences, Banglish, savage+smart):
    """).strip()

    # 1) Try HF API
    if HF_API_TOKEN:
        # recommend using a smaller instruction-following model; try bloomz or flan if available
        # We'll attempt a few model names; servers may or may not have them public
        for model in ("bigscience/bloomz-560m", "flan-t5-small", "stabilityai/stablelm-base-alpha-3b"):
            text = hf_api_generate(instruction, model=model, max_tokens=120)
            if text:
                # cleanup: remove prompt echo
                reply = text
                # If the model echoes the prompt up to "Assistant", try to split
                if "Assistant" in reply and "User" in reply:
                    # naive split: take last part
                    parts = reply.split("Assistant")
                    reply = parts[-1].strip()
                # post-process to ensure shortness
                reply = reply.split("\n")[0].strip()
                return savage_style(reply)

    # 2) Try local generator
    local_text = local_generate(instruction, max_length=120)
    if local_text:
        # remove prompt echo if present
        reply = local_text
        # keep short: first 2 lines or 200 chars
        reply = reply.replace(instruction, "").strip()
        reply = reply.split("\n")[0][:350].strip()
        return savage_style(reply)

    # 3) Fallback deterministic replies (still Savage+Smart)
    canned = [
        "Tui obviously confused — step wise kor: 1) Problem identify kor, 2) small test koro, 3) fix deploy kor.",
        "Logic apply kor bro: prothome root cause ta find kor, pore short solution implement kor.",
        "Bujhte problem? Arekbar bolo—ami short steps diye dibo, no nonsense."
    ]
    return savage_style(random.choice(canned))

# --- Logical rule-based quick replies (fast answers for known topics) ---
def quick_logical_answer(message_text: str):
    text = message_text.lower()
    # heuristics
    if any(w in text for w in ("how to", "kivabe", "kemon kore", "how do", "how")):
        return "Step by step: 1) Problem bujho, 2) small step implement koro, 3) test and fix."
    if any(w in text for w in ("why", "keno")):
        return "Karon check koro: cause dekho, pore fix plan koro."
    if any(w in text for w in ("ping", "lag", "ms")):
        return "Router reboot koro, background downloads bondho, and test again."
    if any(w in text for w in ("cape", "twitch", "minecraft")):
        return "Twitch cape delay hole linked account check koro, relog and wait 10-15 min."
    return None

# --- Discord handlers ---
@bot.event
async def on_ready():
    print(f"✅ Logged in as {bot.user} (id: {bot.user.id})")
    print("Tigris Bot (AI-enabled) ready. Savage + Smart mode active.")

@bot.command(name="ping")
async def cmd_ping(ctx):
    await ctx.reply(savage_style(f"Latency {round(bot.latency*1000)}ms"), mention_author=False)

@bot.command(name="joke")
async def cmd_joke(ctx):
    await ctx.reply(savage_style(random.choice(JOKES)), mention_author=False)

@bot.command(name="helpme")
async def cmd_help(ctx):
    txt = (
        "`!ping` - check latency\n"
        "`!joke` - get a savage one-liner\n"
        "Mention me or start a message with `!` and I will reply intelligently in Banglish.\n"
        "If AI is slow, I will use quick logical rules first."
    )
    await ctx.reply(savage_style(txt), mention_author=False)

@bot.event
async def on_message(message):
    if message.author.bot:
        return

    await bot.process_commands(message)

    is_mentioned = bot.user in message.mentions
    starts_with_prefix = message.content.strip().startswith("!")
    if not (is_mentioned or starts_with_prefix):
        return

    # prepare content
    content = message.content
    # remove mention text
    if is_mentioned:
        content = re.sub(rf"<@!?{bot.user.id}>", "", content).strip()
    if starts_with_prefix:
        # remove leading `!`
        content = content.lstrip("!").strip()

    if not content:
        await message.reply(savage_style("Bol to, kono question dao, ami abar try korbo."), mention_author=False)
        return

    # 1) quick deterministic answer
    q = quick_logical_answer(content)
    if q:
        await message.reply(savage_style(q), mention_author=False)
        return

    # 2) Use AI to craft a reply (may be slower)
    try:
        # send a typing indicator while generating
        async with message.channel.typing():
            reply_text = await ai_reply(content)
            await message.reply(reply_text, mention_author=False)
    except Exception as e:
        # fallback
        await message.reply(savage_style("Kichu error hoyeche — ami short advise dicchi: check logic and retry."), mention_author=False)

# --- Run ---
if __name__ == "__main__":
    if not DISCORD_TOKEN:
        print("ERROR: DISCORD_TOKEN missing. Create a Discord app and set DISCORD_TOKEN in env.")
    else:
        bot.run(DISCORD_TOKEN)
