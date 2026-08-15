import re
import time
import asyncio
import anthropic
import config  # loads .env as a side effect; ANTHROPIC_API_KEY is picked up automatically

client = anthropic.AsyncAnthropic()


class _RateLimiter:
    """
    Leaky-bucket rate limiter shared across all ClaudeJudge instances.

    Enforces a minimum interval between API calls so requests are spaced
    evenly rather than fired in bursts. This is proactive throttling —
    it prevents rate-limit errors rather than recovering from them.
    """

    def __init__(self, rate_per_minute: int = 40):
        self._interval = 60.0 / rate_per_minute
        self._next_allowed = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._next_allowed = time.monotonic() + self._interval


# Shared by all ClaudeJudge instances in the process.
_rate_limiter = _RateLimiter(rate_per_minute=40)


class ClaudeJudge:
    """
    Anthropic Claude-based judge using text-output scoring.

    Replaces the prior OpenAI logprob-weighted judge. Claude does not expose
    token logprobs, so scores are parsed directly from the model's text
    response. Prompt templates must end with a clear numeric or YES/NO
    instruction (all existing templates already do this).

    Supported eval_types:
      0_100       — prompt ends "Respond with a number 0-100"
      0_10        — prompt ends "Respond with a number 0-10"
      binary      — prompt ends "Respond YES or NO"
      binary_text — prompt returns <answer>YES/NO/REFUSAL</answer>
    """

    def __init__(self, model: str, prompt_template: str, eval_type: str = "0_100"):
        self.model = model
        assert eval_type in ("0_100", "0_10", "binary", "binary_text"), \
            f"Unknown eval_type: {eval_type}"
        self.eval_type = eval_type
        self.prompt_template = prompt_template

    async def judge(self, **kwargs) -> float | None:
        messages = [{"role": "user", "content": self.prompt_template.format(**kwargs)}]
        max_tokens = 50 if self.eval_type == "binary_text" else 8

        for attempt in range(10):
            await _rate_limiter.acquire()
            try:
                response = await client.messages.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=0,
                )
                return self._parse(response.content[0].text.strip())
            except anthropic.RateLimitError:
                if attempt == 9:
                    raise
                wait = 2 ** (attempt + 1)
                print(f"Rate limit — retrying in {wait}s (attempt {attempt + 1}/10)...")
                await asyncio.sleep(wait)

    def _parse(self, text: str) -> float | None:
        if self.eval_type in ("0_100", "0_10"):
            max_val = 100 if self.eval_type == "0_100" else 10
            m = re.search(r"\b(\d+)\b", text)
            if m:
                v = int(m.group(1))
                if 0 <= v <= max_val:
                    return float(v)
            return None
        if self.eval_type == "binary":
            t = text.upper()
            if t.startswith("YES"):
                return 1.0
            if t.startswith("NO"):
                return 0.0
            return None
        if self.eval_type == "binary_text":
            if "<answer>YES</answer>" in text:
                return 1.0
            if "<answer>NO</answer>" in text:
                return 0.0
            return None  # REFUSAL or unparseable
        return None

    async def __call__(self, **kwargs) -> float | None:
        return await self.judge(**kwargs)
