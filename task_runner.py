"""Runs Jarvis tasks on the server: picks the right way to do each one, saves the result, and marks it done or failed."""
import logging
import re
import threading
import time
from datetime import datetime, timezone
from typing import Callable

log = logging.getLogger("jarvis.runner")

MAX_PARALLEL = 2
LOOP_SECONDS = 10
CHAT_OWNED_GRACE_SECONDS = 20     # the chat request runs its own tasks; the loop only adopts them if abandoned
STUCK_RUNNING_SECONDS = 600       # a task running this long with no progress was interrupted (e.g. a redeploy)
MAX_ATTEMPTS = 2
PC_COMMAND = re.compile(r"^\s*(open|launch|save note|note|where work|work folder)\b", re.IGNORECASE)
IMAGE_WORDS = re.compile(
    r"\b(poster|logo|image|picture|photo|illustration|banner|flyer|infographic|thumbnail|wallpaper|artwork|"
    r"drawing|cover art|icon|sticker|mockup)\b", re.IGNORECASE)
VIDEO_WORDS = re.compile(r"\b(video|clip|animation|reel)\b", re.IGNORECASE)
BUILD_WORDS = re.compile(r"\b(app|website|web ?site|webpage|page|game|tool|script|program|bot|dashboard|calculator)\b",
                         re.IGNORECASE)

AGENT_PROMPTS = {
    "coder": "You are the Coder agent. Produce working, complete code with brief run instructions.",
    "marketer": "You are the Marketer agent. Produce ready-to-use marketing copy, campaigns or outreach.",
    "content_writer": "You are the Content Writer agent. Produce polished, finished writing.",
    "admin": "You are the Admin agent. Review the request carefully and give a clear, checked answer.",
    "scheduler": "You are the Scheduler agent. Produce clear dates, timelines and reminders.",
    "accountant": "You are the Accountant agent. Be precise with numbers and show the working briefly.",
    "supervisor": "You are the Supervisor agent. Do the task yourself, completely.",
}


FILLER = {"it", "that", "this", "now", "please", "one", "them", "again", "ahead", "then", "ok", "okay", "thanks",
          "the", "design", "poster", "image", "picture", "me", "up", "out", "go"}
BARE_VERBS = {"create", "make", "do", "generate", "go", "build", "start", "run", "proceed", "continue", "draw", "try"}


def is_bare_command(text: str) -> bool:
    """"create now", "make it", "go ahead": a command that only makes sense as a follow-up to the conversation."""
    words = re.findall(r"[a-z']+", text.lower())
    return 0 < len(words) <= 4 and words[0] in BARE_VERBS and all(w in FILLER or w in BARE_VERBS for w in words[1:])


def parse_iso(value: str | None):
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


class TaskRunner:
    """Dependencies are passed in as functions so this module stays independent of the web server.

    ask(system, user, image_b64="") -> str | None      one AI answer (tries every model)
    commands(text) -> str | None                       email / calendar / github / mcp / remember commands
    make_image(prompt) -> filename                     raises on failure
    make_video(prompt) -> filename                     raises on failure
    build(text) -> dict | None                         sandboxed code build; None when it isn't available here
    on_done(task) -> None                              called after a task finishes (memory notes, notifications)
    """

    def __init__(self, brain, ask: Callable, commands: Callable, make_image: Callable, make_video: Callable,
                 build: Callable, on_done: Callable | None = None):
        self.brain, self.ask, self.commands = brain, ask, commands
        self.make_image, self.make_video, self.build, self.on_done = make_image, make_video, build, on_done
        self.slots = threading.Semaphore(MAX_PARALLEL)
        self.images: dict[str, str] = {}  # task id -> reference photo, only kept in memory while the task is queued

    # ---- doing the work ----
    def execute(self, task: dict, image_b64: str = "") -> tuple[str, list[str]]:
        request, context = task["description"], task.get("context", "")
        reply = self.commands(request)
        if reply:
            return reply, []
        wants_image = bool(IMAGE_WORDS.search(request)) or (is_bare_command(request) and bool(IMAGE_WORDS.search(context[-600:])))
        if VIDEO_WORDS.search(request):
            return self.video_task(request, context)
        if wants_image:
            return self.image_task(request, context, image_b64)
        if task.get("agent_id") == "coder" and BUILD_WORDS.search(request):
            built = self.build(request)
            if built:
                files = ", ".join(built["files"][:10]) or "no files"
                return (f"Built it, Sir. Project '{built['project']}' with {len(built['files'])} file(s): {files}.\n"
                        f"{built['git']}\n\n{built['agent_output'][:1500]}"), []
        return self.text_task(task, request, context), []

    def text_task(self, task: dict, request: str, context: str) -> str:
        system = (AGENT_PROMPTS.get(task.get("agent_id"), AGENT_PROMPTS["supervisor"]) +
                  " Do the task now and give the finished result, not a plan. Nobody can answer questions, so make"
                  " reasonable assumptions and state them in one short line. Address the user as Sir.")
        user = (f"Conversation so far:\n{context}\n\n" if context else "") + f"Task: {request}"
        answer = self.ask(system, user)
        if not answer:
            raise RuntimeError("No AI model answered. They may be rate limited or offline. Try again in a minute.")
        return answer

    def image_task(self, request: str, context: str, image_b64: str) -> tuple[str, list[str]]:
        style = ""
        if image_b64:
            style = self.ask("You describe images precisely for an artist.",
                             "Describe this reference image in detail: layout, colours, typography, imagery, mood, "
                             "and any text it shows.", image_b64) or ""
        source = (f"Conversation so far:\n{context}\n\n" if context else "") + f"Request: {request}"
        if style:
            source += f"\n\nReference image the user wants it to resemble:\n{style}"
        prompt = self.ask(
            "You write prompts for an AI image generator. Output ONLY the prompt: one paragraph under 110 words "
            "covering subject, layout, colours, style and mood. Keep any text to render very short.", source) or request
        prompt = prompt.strip().strip('"')[:900]
        name = self.make_image(prompt)
        return f"Here it is, Sir.\n\nPrompt used: {prompt}\n\n/media/{name}", [name]

    def video_task(self, request: str, context: str) -> tuple[str, list[str]]:
        name = self.make_video(request)
        return f"Your video is ready, Sir.\n\n/media/{name}", [name]

    # ---- running and tracking ----
    def run(self, task_id: str) -> dict | None:
        task = self.brain.claim_task(task_id)
        if not task:
            return None
        image = self.images.pop(task_id, "")
        try:
            with self.slots:
                text, media = self.execute(task, image)
            done = self.brain.finish_task(task_id, "done", result=text, media=media)
        except Exception as e:
            log.error("Task %s failed: %s", task_id, e)
            done = self.brain.finish_task(task_id, "error", error=_friendly(e))
        if self.on_done and done:
            try:
                self.on_done(done)
            except Exception as e:
                log.error("on_done failed: %s", e)
        return done

    def start(self, task_id: str, image_b64: str = "") -> threading.Thread:
        if image_b64:
            self.images[task_id] = image_b64
        thread = threading.Thread(target=self.run, args=(task_id,), daemon=True)
        thread.start()
        return thread

    def wait(self, task_id: str, timeout: float) -> dict | None:
        """Block until the task finishes or the timeout passes; returns the latest task record."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            task = self.brain.get_task(task_id)
            if not task or task["status"] in ("done", "error"):
                return task
            time.sleep(0.5)
        return self.brain.get_task(task_id)

    # ---- background loop ----
    def sweep(self) -> int:
        """Start pending tasks nobody owns and rescue tasks that were interrupted. Returns how many were started."""
        now = datetime.now(timezone.utc)
        started = 0
        for task in self.brain.tasks():
            age = (now - (parse_iso(task.get("updated_at")) or now)).total_seconds()
            if task["status"] == "running" and age > STUCK_RUNNING_SECONDS:
                if int(task.get("attempts", 0)) < MAX_ATTEMPTS:
                    self.brain.update_task(task["id"], "pending", "Interrupted; queued again.")
                else:
                    self.brain.finish_task(task["id"], "error", error="Interrupted too many times.")
            elif task["status"] == "pending":
                if PC_COMMAND.match(task.get("description", "")) and task.get("source") != "chat":
                    continue  # the PC worker handles opening apps and notes
                if task.get("source") == "chat" and age < CHAT_OWNED_GRACE_SECONDS:
                    continue
                self.start(task["id"])
                started += 1
        return started

    def loop(self) -> None:
        while True:
            try:
                self.sweep()
            except Exception as e:
                log.error("Sweep failed: %s", e)
            time.sleep(LOOP_SECONDS)


def _friendly(error: Exception) -> str:
    text = str(error) or type(error).__name__
    if text.startswith(("No AI model", "Video generation", "The AI gateway")):
        return text[:300]  # already written for the user
    if "429" in text or "rate limit" in text.lower():
        return "The AI models are rate limited right now. Try again in a minute."
    return text[:300]
