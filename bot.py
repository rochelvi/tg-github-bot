"""Telegram bot that polls GitHub repositories and announces new commits."""
import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiohttp

LOG = logging.getLogger("gh-commit-bot")

GITHUB_API = "https://api.github.com"
TELEGRAM_API = "https://api.telegram.org"


def env_str(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name, default)
    if value is not None:
        value = value.strip()
    return value or default


def env_int(name: str, default: int) -> int:
    raw = env_str(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        LOG.warning("Invalid integer in %s=%r, using %s", name, raw, default)
        return default


def env_list(name: str) -> List[str]:
    raw = env_str(name, "") or ""
    return [item.strip() for item in raw.replace("\n", ",").split(",") if item.strip()]


class Target(NamedTuple):
    """A destination for messages: a chat and, optionally, a forum topic."""

    chat_id: str
    thread_id: Optional[int] = None

    @classmethod
    def parse(cls, raw: str) -> "Target":
        chat, _, thread = raw.partition(":")
        chat = chat.strip()
        thread = thread.strip()
        if not thread:
            return cls(chat)
        try:
            return cls(chat, int(thread))
        except ValueError:
            raise SystemExit(
                f"Invalid chat id {raw!r}, expected <chat_id> or <chat_id>:<topic_id>"
            ) from None

    def __str__(self) -> str:
        return self.chat_id if self.thread_id is None else f"{self.chat_id}:{self.thread_id}"


class Config:
    def __init__(self) -> None:
        self.bot_token = env_str("TELEGRAM_BOT_TOKEN")
        self.targets = [
            Target.parse(item)
            for item in (env_list("TELEGRAM_CHAT_IDS") or env_list("TELEGRAM_CHAT_ID"))
        ]
        self.repos = env_list("GITHUB_REPOS")
        self.github_token = env_str("GITHUB_TOKEN")
        self.branches = env_list("GITHUB_BRANCHES")
        self.poll_interval = env_int("POLL_INTERVAL_SECONDS", 60)
        self.max_commits_per_message = env_int("MAX_COMMITS_PER_MESSAGE", 10)
        self.announce_on_first_run = env_str("ANNOUNCE_ON_FIRST_RUN", "false").lower() == "true"
        self.state_file = Path(env_str("STATE_FILE", "/data/state.json"))
        self.timezone = load_timezone(env_str("TIMEZONE", "UTC"))

    def validate(self) -> None:
        missing = []
        if not self.bot_token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not self.targets:
            missing.append("TELEGRAM_CHAT_ID")
        if not self.repos:
            missing.append("GITHUB_REPOS")
        if missing:
            raise SystemExit(f"Missing required environment variables: {', '.join(missing)}")
        for repo in self.repos:
            if repo.count("/") != 1:
                raise SystemExit(f"Invalid repo {repo!r}, expected format owner/name")


class State:
    """Persisted mapping repo -> branch -> last seen commit sha."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: Dict[str, Dict[str, str]] = {}
        self.load()

    def load(self) -> None:
        try:
            self.data = json.loads(self.path.read_text())
        except FileNotFoundError:
            self.data = {}
        except (OSError, ValueError) as exc:
            LOG.warning("Could not read state file %s: %s", self.path, exc)
            self.data = {}

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True))
            tmp.replace(self.path)
        except OSError as exc:
            LOG.error("Could not write state file %s: %s", self.path, exc)

    def get(self, repo: str, branch: str) -> Optional[str]:
        return self.data.get(repo, {}).get(branch)

    def set(self, repo: str, branch: str, sha: str) -> None:
        self.data.setdefault(repo, {})[branch] = sha

    def known_repo(self, repo: str) -> bool:
        return repo in self.data


class Telegram:
    def __init__(self, session: aiohttp.ClientSession, token: str) -> None:
        self.session = session
        self.base = f"{TELEGRAM_API}/bot{token}"

    async def call(self, method: str, **payload: Any) -> Any:
        url = f"{self.base}/{method}"
        async with self.session.post(url, json=payload) as resp:
            body = await resp.json()
        if not body.get("ok"):
            raise RuntimeError(f"Telegram {method} failed: {body}")
        return body["result"]

    async def send(self, target: "Target", text: str) -> None:
        payload: Dict[str, Any] = {
            "chat_id": target.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": False,
        }
        if target.thread_id is not None:
            payload["message_thread_id"] = target.thread_id
        await self.call("sendMessage", **payload)


class GitHub:
    def __init__(self, session: aiohttp.ClientSession, token: Optional[str]) -> None:
        self.session = session
        self.headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    async def get(self, path: str, **params: Any) -> Any:
        url = f"{GITHUB_API}{path}"
        async with self.session.get(url, headers=self.headers, params=params) as resp:
            if resp.status == 403 and resp.headers.get("X-RateLimit-Remaining") == "0":
                raise RuntimeError("GitHub API rate limit exceeded; set GITHUB_TOKEN")
            if resp.status >= 400:
                text = await resp.text()
                raise RuntimeError(f"GitHub GET {path} -> {resp.status}: {text[:200]}")
            return await resp.json()

    async def branches(self, repo: str) -> List[str]:
        result: List[str] = []
        page = 1
        while True:
            chunk = await self.get(f"/repos/{repo}/branches", per_page=100, page=page)
            result.extend(item["name"] for item in chunk)
            if len(chunk) < 100:
                break
            page += 1
        return result

    async def commits(self, repo: str, branch: str, per_page: int = 30) -> List[Dict[str, Any]]:
        return await self.get(f"/repos/{repo}/commits", sha=branch, per_page=per_page)


def load_timezone(name: str) -> timezone | ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        LOG.warning("Unknown TIMEZONE %r, falling back to UTC", name)
        return timezone.utc


DATE_FORMAT = "%d.%m.%Y %H:%M"


def format_time(raw: str, tz: Any) -> str:
    if not raw:
        return ""
    try:
        moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return raw
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    local = moment.astimezone(tz)
    return f"{local.strftime(DATE_FORMAT)} {local.tzname()}"


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def format_commit(repo: str, branch: str, commit: Dict[str, Any], tz: Any = timezone.utc) -> str:
    sha = commit["sha"]
    data = commit.get("commit", {})
    message = (data.get("message") or "").strip().splitlines()
    title = message[0] if message else "(no message)"
    author = (commit.get("author") or {}).get("login") or (data.get("author") or {}).get("name") or "unknown"
    when = format_time((data.get("author") or {}).get("date", ""), tz)
    url = commit.get("html_url", f"https://github.com/{repo}/commit/{sha}")
    return (
        f"🆕 <b>Новый коммит</b> в <code>{escape(repo)}</code> "
        f"[<code>{escape(branch)}</code>]\n"
        f"<b>{escape(title)}</b>\n"
        f"👤 {escape(author)}  •  🕒 {escape(when)}\n"
        f"<code>{sha[:8]}</code> — {url}"
    )


async def new_commits_for_branch(
    gh: GitHub, state: State, repo: str, branch: str, limit: int, announce_first: bool = False
) -> List[Dict[str, Any]]:
    commits = await gh.commits(repo, branch)
    if not commits:
        return []
    last_seen = state.get(repo, branch)
    if last_seen is None:
        state.set(repo, branch, commits[0]["sha"])
        return [commits[0]] if announce_first else []
    fresh: List[Dict[str, Any]] = []
    for commit in commits:
        if commit["sha"] == last_seen:
            break
        fresh.append(commit)
    state.set(repo, branch, commits[0]["sha"])
    return list(reversed(fresh))[-limit:]


class Bot:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.state = State(config.state_file)
        self.last_error: Optional[str] = None
        self.checks = 0
        self.commits_seen = 0

    async def broadcast(self, tg: Telegram, text: str) -> None:
        for target in self.config.targets:
            try:
                await tg.send(target, text)
            except Exception as exc:  # noqa: BLE001
                LOG.error("Failed to send message to %s: %s", target, exc)

    async def check_repo(self, gh: GitHub, tg: Telegram, repo: str) -> int:
        branches = self.config.branches or await self.branches_of(gh, repo)
        sent = 0
        for branch in branches:
            try:
                commits = await new_commits_for_branch(
                    gh,
                    self.state,
                    repo,
                    branch,
                    self.config.max_commits_per_message,
                    announce_first=self.config.announce_on_first_run,
                )
            except RuntimeError as exc:
                LOG.warning("Skipping %s@%s: %s", repo, branch, exc)
                continue
            for commit in commits:
                await self.broadcast(tg, format_commit(repo, branch, commit, self.config.timezone))
                sent += 1
        return sent

    async def branches_of(self, gh: GitHub, repo: str) -> List[str]:
        try:
            return await gh.branches(repo)
        except RuntimeError as exc:
            LOG.warning("Could not list branches of %s: %s", repo, exc)
            return []

    async def poll_github(self, gh: GitHub, tg: Telegram) -> None:
        while True:
            try:
                total = 0
                for repo in self.config.repos:
                    total += await self.check_repo(gh, tg, repo)
                self.state.save()
                self.checks += 1
                self.commits_seen += total
                self.last_error = None
                LOG.info("Check #%s done, %s new commit(s)", self.checks, total)
            except Exception as exc:  # noqa: BLE001
                self.last_error = str(exc)
                LOG.exception("Poll cycle failed")
            await asyncio.sleep(self.config.poll_interval)

    def status_text(self) -> str:
        lines = [
            "<b>Статус бота</b>",
            f"Репозитории: {', '.join(escape(r) for r in self.config.repos)}",
            f"Ветки: {', '.join(escape(b) for b in self.config.branches) if self.config.branches else 'все'}",
            f"Интервал опроса: {self.config.poll_interval} c",
            "Куда пишу: " + ", ".join(f"<code>{escape(str(t))}</code>" for t in self.config.targets),
            f"Часовой пояс: {escape(str(self.config.timezone))}",
            f"Проверок выполнено: {self.checks}",
            f"Коммитов отправлено: {self.commits_seen}",
        ]
        for repo, branches in sorted(self.state.data.items()):
            head = ", ".join(f"{escape(b)}={sha[:8]}" for b, sha in sorted(branches.items()))
            lines.append(f"<code>{escape(repo)}</code>: {head}")
        if self.last_error:
            lines.append(f"⚠️ Последняя ошибка: {escape(self.last_error)}")
        return "\n".join(lines)

    async def handle_command(self, gh: GitHub, tg: Telegram, message: Dict[str, Any]) -> None:
        chat = message.get("chat", {})
        chat_id = str(chat.get("id"))
        thread_id = message.get("message_thread_id") if message.get("is_topic_message") else None
        reply_to = Target(chat_id, thread_id)
        text = (message.get("text") or "").split("@")[0].strip().lower()
        if text in ("/start", "/help"):
            where = (
                f"<code>{chat_id}</code>"
                if thread_id is None
                else f"<code>{chat_id}:{thread_id}</code> (чат:топик)"
            )
            await tg.send(
                reply_to,
                "Я слежу за новыми коммитами в GitHub.\n"
                f"Значение для TELEGRAM_CHAT_ID: {where}\n"
                "Команды: /status — текущее состояние, /check — проверить сейчас.",
            )
        elif text == "/status":
            await tg.send(reply_to, self.status_text())
        elif text == "/check":
            total = 0
            for repo in self.config.repos:
                total += await self.check_repo(gh, tg, repo)
            self.state.save()
            if total == 0:
                await tg.send(reply_to, "Новых коммитов нет.")

    async def poll_telegram(self, gh: GitHub, tg: Telegram) -> None:
        offset: Optional[int] = None
        while True:
            try:
                updates = await tg.call(
                    "getUpdates",
                    timeout=30,
                    offset=offset,
                    allowed_updates=["message"],
                )
                for update in updates:
                    offset = update["update_id"] + 1
                    message = update.get("message")
                    if message and message.get("text", "").startswith("/"):
                        await self.handle_command(gh, tg, message)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                LOG.warning("Telegram polling error: %s", exc)
                await asyncio.sleep(5)

    async def run(self) -> None:
        timeout = aiohttp.ClientTimeout(total=90)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            tg = Telegram(session, self.config.bot_token)
            gh = GitHub(session, self.config.github_token)
            me = await tg.call("getMe")
            LOG.info("Logged in as @%s", me.get("username"))
            if self.config.announce_on_first_run:
                await self.broadcast(
                    tg,
                    "🤖 Бот запущен. Следим за: "
                    + ", ".join(f"<code>{escape(r)}</code>" for r in self.config.repos),
                )
            await asyncio.gather(self.poll_github(gh, tg), self.poll_telegram(gh, tg))


def main() -> None:
    logging.basicConfig(
        level=env_str("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    config = Config()
    config.validate()
    bot = Bot(config)
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        LOG.info("Stopped")


if __name__ == "__main__":
    main()
