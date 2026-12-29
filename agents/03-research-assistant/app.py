"""Research assistant that has to prove every fact with an exact quote."""
import datetime, json, os, re, time, requests
import gradio as gr
from bs4 import BeautifulSoup
from ddgs import DDGS
from smolagents import ToolCallingAgent, OpenAIModel, tool

DAILY_LIMIT = 20   # protects the shared API quota
used = {"day": None, "count": 0}

model = OpenAIModel(
    model_id="gemini-3.5-flash-lite",
    api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ["GEMINI_API_KEY"],   # from secrets, never written here
)

pages = {}     # link -> text of every page that really opened
searches = 0   # searches since the last opened page
rejected = []  # everything the proof check refused

# ---------- TOOLS ----------
@tool
def web_search(query: str) -> str:
    """Search the web. Returns the title, link and a short snippet for each result.

    Args:
        query: what to search for, in a few keywords.
    """
    global searches
    if searches >= 3:
        return "Search limit reached. Open a page from the results you already have."
    print(f"[tool] web_search({query!r})")
    for attempt in range(3):
        try:
            results = DDGS().text(query, max_results=5)
            searches += 1
            return "\n\n".join(f"{r['title'][:100]}\n{r['href']}\n{r['body'][:300]}" for r in results)
        except Exception:
            time.sleep(3)
    return "Search is not working for this query. Try different keywords."

@tool
def open_page(url: str) -> str:
    """Open a web page and return its text. Use it to check a search result before trusting it.

    Args:
        url: the full link, copied from a search result.
    """
    global searches
    searches = 0
    print(f"[tool] open_page({url!r})")
    page = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    page.raise_for_status()
    text = BeautifulSoup(page.text, "html.parser").get_text(" ", strip=True)[:6000]
    pages[url.rstrip("/")] = text
    return text

# ---------- PROOF CHECK: is every quote really on the page? ----------
def clean(text):
    return " ".join(text.lower().split())

def proof_is_real(answer, memory, agent):
    proofs = re.findall(r'PROOF:\s*"(.+?)"\s*\((https?://[^\s)]+)\)', str(answer))
    problems = []
    gave_up = "couldn't find" in str(answer).lower()
    if not proofs and not gave_up:
        problems.append('Add a line for each fact: PROOF: "exact words from the page" (link)')
    if not proofs and gave_up and len(str(answer)) > 150:   # giving up is fine, extra facts need proof
        problems.append('Say only "I couldn\'t find it" in one short sentence, or add a PROOF line for every other fact.')
    for quote, link in proofs:
        page = pages.get(link.rstrip("/"))
        if page is None:
            problems.append(f"You never opened {link}. Open it first.")
        elif clean(quote) not in clean(page):
            problems.append(f"These words are not on {link}: {quote}")
    if problems:
        rejected.extend(problems)
        raise ValueError("\n".join(problems))
    return True

# ---------- MEMORY: read-only online, so visitors can't poison it ----------
NOTES = "notes.json"

def load_notes():
    return json.load(open(NOTES)) if os.path.exists(NOTES) else []

# ---------- THE AGENT ----------
rules = """You are a research assistant.
1. Search with 3 to 6 plain keywords. No quotes, no OR.
2. If a search fails or is off-topic, reword it once.
3. Open at least 2 pages. Prefer papers and dataset pages over companies selling something.
4. Only state facts you read in a page you opened. After each fact add a line: PROOF: "exact words copied from the page" (link)
5. If the pages don't answer the question, say only "I couldn't find it" in one short sentence."""

assistant = ToolCallingAgent(
    tools=[web_search, open_page], model=model, max_steps=12,
    instructions=rules, final_answer_checks=[proof_is_real],
)

def ask(question):
    global searches
    searches = 0
    pages.clear()
    rejected.clear()
    task = question
    last_notes = load_notes()[-3:]
    if last_notes:
        lessons = "\n".join("- " + n["lesson"] for n in last_notes)
        task += f"\n\nNotes from your past runs (hints, not proof):\n{lessons}"
        print("[memory] reading:\n" + lessons)
    result = assistant.run(task, return_full_result=True)
    answer = result.output
    if result.state == "max_steps_error":
        answer = "I couldn't find a reliable answer. Pages I opened: " + (", ".join(pages) or "none")
    return answer

# ---------- THE WEB PAGE ----------
def answer_visitor(question):
    question = question.strip()[:300]
    if not question:
        return "Type a question first."
    today = datetime.date.today()
    if used["day"] != today:
        used.update(day=today, count=0)
    if used["count"] >= DAILY_LIMIT:
        return "The daily limit is reached. Come back tomorrow."
    used["count"] += 1
    try:
        return str(ask(question)).replace("PROOF:", "\n\n> **PROOF:**")   # each proof on its own line
    except Exception as e:
        print("ERROR:", e)   # only I see this, not the visitor
        return "The assistant is unavailable right now, often because of the model quota. Please try again later."

with gr.Blocks(title="Prove It: research assistant") as demo:
    gr.Markdown(
        "# Prove It\nA research assistant that must back every fact with an exact quote "
        "from a page it opened. If it can't, it says so."
    )
    box = gr.Textbox(label="Your question", max_length=300)
    button = gr.Button("Research it", variant="primary")
    out = gr.Markdown()
    gr.Examples(["Which Arabic dialects does the Casablanca speech dataset cover? Is Lebanese one of them?"], box)
    # one question at a time: the page list and counters are shared
    button.click(answer_visitor, box, out, concurrency_limit=1)

if __name__ == "__main__":
    demo.launch()
