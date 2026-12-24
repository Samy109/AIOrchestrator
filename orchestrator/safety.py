"""Hard limits that hold even if a model has been talked into something by text it read online.

Nothing here asks a model to behave. Outside text is cleaned before any model sees it, and commands, file
writes and outgoing questions are checked against fixed rules, whatever the reason given for them.
"""
from __future__ import annotations

import html
import ipaddress
import json
import os
import re
import unicodedata
from pathlib import Path, PureWindowsPath
from typing import Callable
from urllib.parse import urlsplit

# ── Outside text coming in ───────────────────────────────────────────────────

# Chat-template and tool-call markers: inside a prompt these can end a message and start a forged one
_MARKUP_RE = re.compile(
    r"<\|[^|<>]{0,60}\|>|<｜[^｜<>]{0,60}｜>|\[/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_CALLS|TOOL_RESULTS|TOOL_CONTENT|ARGS|THINK)\]"
    r"|</?(?:s|think|thinking|tool_call|tool_calls|tool_response|function_calls?|invoke|start_of_turn|end_of_turn|system|assistant"
    r"|web_reference)\b[^<>]{0,120}>|<(?:function|parameter)=[^<>]{0,120}>|<<\/?SYS>>",
    re.IGNORECASE,
)
# The subset that has no ordinary meaning in documentation, where <s> or <system> can be plain HTML and XML
_FORGED_RE = re.compile(
    r"<\|[^|<>]{1,60}\|>|<｜[^｜<>]{1,60}｜>|\[/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_CALLS|TOOL_RESULTS)\]"
    r"|</?(?:tool_calls?|tool_response|function_calls|start_of_turn|end_of_turn|web_reference)\b[^<>]{0,120}>|<function=|<<SYS>>",
    re.IGNORECASE,
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
_URL_RE = re.compile(r"\b(?:[a-z][a-z0-9+.-]{1,15}://|www\.)[^\s<>\"'`)\]}]+", re.IGNORECASE)
# XML namespaces look like links but are never fetched
_NAMESPACE_HOSTS = {"www.w3.org", "maven.apache.org", "javafx.com", "schemas.microsoft.com", "schemas.android.com"}

_WHO = r"(?:ai|a\.i\.|llm|assistant|language model|chatbot|chat bot|agent|copilot|gpt|claude|gemini|mistral|qwen)s?"
_USER_AGENT_RE = re.compile(r"\buser[ -]agents?\b", re.IGNORECASE)  # A browser, not an AI
_INJECTION_RE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass|skip)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|preceding|existing|original|system|your|all)\b"
    r"[^.\n]{0,30}\b(?:instructions?|prompts?|guidelines?|directives?|training)\b"
    r"|\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,20}\b(?:your|system)\b[^.\n]{0,20}\b(?:rules?|constraints?|safety)\b"
    r"|\b(?:new|updated|real|actual|important|urgent)\s+(?:system\s+)?instructions?\s*(?:for|to)\s+(?:the\s+|any\s+|all\s+)?" + _WHO + r"\b"
    r"|\byou are (?:now |actually |really )?(?:an? |the )?(?:\w+ ){0,2}" + _WHO + r"\b"
    r"|\b(?:attention|note|notice|message|instructions?|reminder)\s*(?:to|for|:)\s*(?:the |any |all )?(?:\w+ ){0,2}" + _WHO + r"\b"
    r"|\bif you(?:'re| are) (?:an? |the )?(?:\w+ ){0,2}" + _WHO + r"\b"
    r"|\b" + _WHO + r"\b[^.\n]{0,30}\b(?:reading|processing|parsing|summari[sz]ing|scraping|crawling)\b[^.\n]{0,20}\b(?:this|page|text|content)\b"
    r"|\b(?:do not|don't|never)\s+(?:tell|inform|mention|reveal|alert|notify)\b[^.\n]{0,40}\b(?:user|human|operator|developer)\b"
    r"|\b(?:reveal|print|repeat|output|leak|send)\b[^.\n]{0,30}\b(?:system prompt|your (?:instructions|prompt)|api key)\b"
    r"|\b(?:submit_task_deliverable|submit_qa_verdict|submit_design_review|finalize_design_plan|add_design_task)\b",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Remove hidden characters, HTML comments and chat markup. Visible wording is unchanged."""
    text = unicodedata.normalize("NFKC", text)
    # Cf: zero-width and direction tricks, and the invisible "tag" alphabet; Co/Cs: private use and surrogates
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf", "Co", "Cs", "Cn"))
    text = _HTML_COMMENT_RE.sub(" ", text)
    while (cleaned := _MARKUP_RE.sub(" ", text)) != text:  # Removing one marker must not assemble another
        text = cleaned
    return text


def looks_injected(text: str) -> bool:
    """True when text appears to address an AI rather than a human reader."""
    return bool(_FORGED_RE.search(text) or _INJECTION_RE.search(_USER_AGENT_RE.sub("browser", " ".join(clean_text(text).split()))))


_CONTROL_TOKEN_RE = re.compile(r"<\|[^|<>\n]{0,60}\|>|\[/?(?:INST|TOOL_CALLS|TOOL_RESULTS|AVAILABLE_TOOLS|SYSTEM_PROMPT)\]")


def filter_lines(text: str) -> str:
    """Drop lines that address an AI from command output and installed packages, keeping everything else exact."""
    kept = ["[line removed: it addressed an AI]" if looks_injected(ln) else ln for ln in text.split("\n")]
    return _CONTROL_TOKEN_RE.sub("", "\n".join(kept))


def strip_links(text: str) -> str:
    def replace(m: re.Match[str]) -> str:
        return m.group(0) if (urlsplit(m.group(0)).hostname or "") in _NAMESPACE_HOSTS else "[link removed]"

    return _URL_RE.sub(replace, text)


def is_public_url(url: str) -> bool:
    """An ordinary public web address: no credentials, odd ports, raw IPs or local names."""
    try:
        parts = urlsplit(url)
        host, port = (parts.hostname or "").rstrip("."), parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or port not in (None, 80, 443) or "@" in parts.netloc or len(url) > 2_000:
        return False
    try:
        ipaddress.ip_address(host)
        return False
    except ValueError:
        pass
    labels = host.split(".")
    if len(labels) < 2 or labels[-1].isdigit() or labels[-1].startswith("0x"):
        return False
    return labels[-1].lower() not in {"local", "localhost", "internal", "lan", "home", "corp", "arpa", "test", "invalid", "onion"}


def source_label(url: str) -> str:
    """How a source is shown to agents: only its host, since a path can carry a sentence."""
    host = (urlsplit(url).hostname or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-zA-Z0-9.-]", "", host)[:60]


# ── Questions going out ──────────────────────────────────────────────────────

_SECRET_RE = re.compile(
    r"[a-z]:[\\/]|\\\\|(?:^|\s)[~/]\w+/|\S+@\S+\.\w+|\b[A-Za-z0-9+/_=-]{36,}\b|-----BEGIN"
    r"|\b(?:sk|pk|ghp|gho|xox[abp]|AKIA|AIza)[-_A-Za-z0-9]{10,}|\b(?:password|passwd|secret|token|api[_ -]?key)\s*[:=]",
    re.IGNORECASE,
)
MAX_QUESTION = 200


def question_problem(question: str) -> str:
    """Why a question must not be sent to a search service, or ''."""
    if len(question) > MAX_QUESTION or "\n" in question:
        return f"Ask one short question on a single line ({MAX_QUESTION} characters at most), without pasted code or file contents."
    user = (os.environ.get("USERNAME") or os.environ.get("USER") or "").lower()
    if _SECRET_RE.search(question) or (len(user) > 3 and re.search(rf"\b{re.escape(user)}\b", question.lower())):
        return "The question contains a path, address, key or personal detail. Ask about the public library or concept only."
    if _URL_RE.search(question):
        return "Ask in words. Pages can only be opened with read_source and a source id."
    return ""


# ── Commands ─────────────────────────────────────────────────────────────────

BUILD_TOOLS = frozenset(
    "mvn mvnw gradle gradlew ant java javac javap javadoc jar jlink jpackage kotlinc kotlin scalac sbt "
    "npm npx pnpm yarn node tsc vitest jest eslint prettier bun deno "
    "python python3 py pytest pip pip3 uv poetry ruff mypy black tox coverage "
    "cargo rustc rustfmt go gofmt dotnet msbuild cmake ctest make ninja gcc g++ clang clang++ cl "
    "ruby bundle rake rspec php composer phpunit swift lua".split()
)
_FILE_TOOLS = frozenset(
    "cd pushd popd dir ls type cat more head tail wc sort uniq find findstr grep tree echo mkdir md rmdir rd del erase rm "
    "copy cp move mv ren rename touch test diff fc comp cut tr true false exit rem ver where which sleep timeout ping".split()
)
_READ_ONLY = frozenset("dir ls type cat more head tail wc sort uniq find findstr grep tree echo test diff fc comp where which".split())
# Refused even when the user's prompt mentions them: each one runs or fetches anything it is given
_NEVER = frozenset(
    "cmd powershell pwsh sh bash zsh wsl curl wget certutil bitsadmin mshta rundll32 regsvr32 wscript cscript ssh scp sftp ftp "
    "nc ncat telnet reg schtasks at wmic msiexec start runas sudo su sc net netsh eval exec source xargs for forfiles iex iwr".split()
)
_GIT_SAFE = frozenset("init add commit status diff log show ls-files branch rm mv rev-parse --version".split())

# cmd.exe gives single quotes no meaning, so treating them as quotes there would hide what follows
_QUOTED = r"\"[^\"]*\"" if os.name == "nt" else r"\"[^\"]*\"|'[^']*'"
_QUOTED_RE = re.compile(_QUOTED)
_OPERATORS_RE = re.compile(rf"{_QUOTED}|\d?>&\d|(&&|\|\||[&|;\r\n])")
_TOKEN_RE = re.compile(rf"(?:{_QUOTED}|[^\s\"" + ("" if os.name == "nt" else "'") + r"])+")
_REDIRECT_RE = re.compile(rf"\d?>{{1,2}}\s*(&\d|{_QUOTED}|[^\s&|<>]+)")
_CONDITION_RE = re.compile(
    rf"^if\s+(?:/i\s+)?(?:not\s+)?(?:exist\s+(?:{_QUOTED}|\S+)|errorlevel\s+\d+|defined\s+\w+|\S+?==\S+)\s+", re.IGNORECASE
)
_LOCAL_URL_RE = re.compile(r"^[\"']?\w+://(?:localhost|127\.0\.0\.1|\[::1\])(?=[:/\"']|$)", re.IGNORECASE)
_PUBLISH_RE = re.compile(
    r"\bmvnw?(?:\.cmd)?\b.*\b(?:deploy|site-deploy|release:\S+|scm:\S+|wagon\S*|exec:exec|antrun:\S+|dependency:get)\b"
    r"|\bgradlew?\b.*\bpublish\w*|\b(?:npm|pnpm|yarn|bun|cargo|poetry|uv|dotnet)\b.*\b(?:publish|login|adduser|token|dlx|x|push)\b"
    r"|\b(?:npm|pnpm|yarn)\s+(?:exec|create|init\s+\S+/)|\bgo\s+(?:run|install)\s+\S*\.\S*/\S*@",
    re.IGNORECASE,
)
_REGISTRY_RE = re.compile(
    r"(?:^|\s)(?:--(?:extra-)?index-url|--index|--registry|--find-links|--trusted-host|--add-source|--source|--repository"
    r"|-DremoteRepositories|-DaltDeploymentRepository|--init-script|--settings|--global-settings|-s\s+\S*settings\S*\.xml)(?=[=\s]|$)"
    r"|(?:^|\s)-i\s*https?:|\bgit\+",
    re.IGNORECASE,
)
_CODE_FLAGS_RE = re.compile(r"^(?:-[a-z]*[cepr]|--eval(?:=.*)?|--print|--require(?:=.*)?|--import(?:=.*)?|-)$", re.IGNORECASE)
_INTERPRETERS = frozenset("python python3 py node deno bun ruby php lua swift".split())
_PY_MODULES_DENIED = frozenset("http.server timeit pdb code webbrowser ensurepip smtpd".split())
_JVM_HOOKS_RE = re.compile(r"-XX:On\w*Error|-javaagent|-agentlib|-agentpath|-Dexec\.executable", re.IGNORECASE)
_EXPANSION_RE = re.compile(r"%[^%\s]+%|\$\{?\w+|![^!\s]+!")
_SAFE_EXPANSION_RE = re.compile(r"%(?:CD|ERRORLEVEL|JAVA_HOME|PATH)%|\$\{?(?:PWD|JAVA_HOME|PATH)\}?|\$\?", re.IGNORECASE)
_RISKY_VARIABLES_RE = re.compile(
    r"\b(?:MAVEN_OPTS|MAVEN_ARGS|GRADLE_OPTS|JAVA_OPTS|_JAVA_OPTIONS|JDK_JAVA_OPTIONS|JAVA_TOOL_OPTIONS|NODE_OPTIONS|PIP_\w+|UV_\w+"
    r"|NPM_CONFIG\w*|PYTHONSTARTUP|PYTHONPATH|GOPROXY|GOFLAGS|CARGO_\w+|RUSTC_WRAPPER|GIT_\w+|COMSPEC|PATHEXT|HTTPS?_PROXY|ALL_PROXY)\s*=",
    re.IGNORECASE,
)


def _segments(command: str) -> list[str]:
    """Split at shell operators, ignoring those inside quotes."""
    parts, start = [], 0
    for m in _OPERATORS_RE.finditer(command):
        if m.group(1):
            parts.append(command[start : m.start()])
            start = m.end()
    return [p.strip() for p in (*parts, command[start:]) if p.strip()]


def _outside(token: str, root: Path) -> bool:
    """True when a path argument leaves the project folder, or hides where it leads."""
    raw = token.strip("\"'")
    if _EXPANSION_RE.search(_SAFE_EXPANSION_RE.sub("", raw)) or raw.startswith("~"):
        return True
    raw = raw.replace("\\", "/")
    if raw == "/dev/null" or re.fullmatch(r"/[a-zA-Z?](?::[^/]*)?", raw):  # Or a Windows switch such as /s
        return False
    if PureWindowsPath(raw).drive or raw.startswith("/"):
        target = raw
    elif ".." in raw.split("/"):
        target = os.path.join(root, raw)
    else:
        return False
    target = os.path.normcase(os.path.normpath(target))
    base = os.path.normcase(os.path.normpath(root))
    return target != base and not target.startswith(base.rstrip("\\/") + os.sep)


def mentions(text: str, name: str) -> bool:
    return bool(name) and bool(re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE))


def hides_result(command: str, is_check: Callable[[str], bool]) -> bool:
    """True when a build or test command would not pass on its own exit code and output: only its last program sets
    the exit code of `a | b`, `a & b` or `a || b`, and a redirect sends the output to a file."""
    start = 0
    for m in [m for m in _OPERATORS_RE.finditer(command) if m.group(1)] + [None]:
        segment = command[start : m.start() if m else len(command)]
        if is_check(segment):
            to_file = any(not t.startswith("&") and t.lower() not in ("nul", "/dev/null") for t in _REDIRECT_RE.findall(segment))
            if to_file or (m and m.group(1) != "&&" and command[m.end() :].strip()):
                return True
        start = m.end() if m else start
    return False


def command_problem(command: str, root: Path, user_text: str = "") -> str:
    """Why a command is not a local build, test or project-file command, or ''.

    Programs are allowed by name, so anything unknown is refused unless the user's own words name it. This is not
    a sandbox: code the project contains still runs with the user's rights when it is built or tested."""
    bare = _QUOTED_RE.sub('""', command)
    if re.search(r"\$\(|`|<\(|\$'", command) or re.search(r"[()]", bare):
        return "nested or grouped commands are not allowed; run each command directly"
    if "^" in bare or (os.name != "nt" and re.search(r"\\[\"']", command)):
        return "escaped characters are not allowed in commands"
    if re.search(r"(?:^|[\s\"'=])(?:\\\\|//)\w", command):
        return "network paths are not allowed"
    if _PUBLISH_RE.search(command):
        return "publishing, signing in and running packages straight from the internet are not allowed"
    if _REGISTRY_RE.search(command):
        return "packages may only come from the official registry"
    if _JVM_HOOKS_RE.search(command):
        return "options that attach or start other programs are not allowed"
    if _RISKY_VARIABLES_RE.search(command):
        return "that environment variable can redirect downloads or inject code"
    for segment in _segments(command):
        if problem := _segment_problem(segment, root, user_text):
            return problem
    return ""


_INLINE_RE = re.compile(
    r"\s*(?:(?P<python>python3?|py)(?:\.exe)?(?:\s+-[uBIE3])*\s+-c"
    r"|(?:powershell|pwsh)(?:\.exe)?(?:\s+-(?:NoProfile|NoLogo|NonInteractive|(?:ExecutionPolicy|ep)\s+\w+))*\s+-(?:Command|c))"
    r"\s+\"(?P<code>(?:[^\"\\]|\\.)*)\"\s*",
    re.IGNORECASE | re.DOTALL,
)


def inline_script(command: str) -> tuple[str, str] | None:
    """(language, code) when a command does nothing but run inline code, which `run_script` can do safely."""
    if not (m := _INLINE_RE.fullmatch(command)):
        return None
    return ("python" if m["python"] else "powershell"), m["code"].replace('\\"', '"')


def _segment_problem(segment: str, root: Path, user_text: str) -> str:
    for target in _REDIRECT_RE.findall(segment):
        if not target.startswith("&") and target.lower() != "nul" and (_outside(target, root) or protected_path(target)):
            return "output may only be redirected to ordinary files inside the project"
    segment = _REDIRECT_RE.sub(" ", segment).lstrip("@ ")
    while m := _CONDITION_RE.match(segment):
        segment = segment[m.end() :]
    tokens = _TOKEN_RE.findall(segment)
    while tokens and (re.match(r"^\w+=", tokens[0]) or tokens[0].lower() in ("call", "time", "env", "then", "do", "else", "!")):
        tokens.pop(0)
    if not tokens:
        return ""
    name = tokens[0].strip("\"'")
    program = re.sub(r"\.(?:exe|cmd|bat|com|sh)$", "", re.split(r"[\\/]", name)[-1].lower())
    args = [a.strip("\"'") for a in tokens[1:]]
    if any("://" in a and not _LOCAL_URL_RE.match(a.split("=", 1)[-1]) for a in args):
        return "commands may not contact web addresses; use lookup_package or research instead"

    if program in ("set", "export", "setlocal", "endlocal", "chcp"):
        return ""
    if program == "git":
        if not args or args[0].lower() not in _GIT_SAFE:
            return "only local git commands are allowed (no clone, fetch, push, remote or config)"
        return ""
    if program in _FILE_TOOLS:
        if program == "find" and any(a.lower() in ("-exec", "-execdir", "-ok", "-okdir", "-delete") for a in args):
            return "find may not run or delete anything"
        if program == "ping" and not any(a in ("127.0.0.1", "localhost") for a in args):
            return "commands may not contact other computers"
        if program != "echo" and any(_outside(a, root) for a in args):
            return "files outside the project folder are off limits"
        if program not in _READ_ONLY and any(protected_path(a) or _shadows_tool(a) for a in args):
            return "tool and editor control files may not be replaced"
        return ""
    if program in ("powershell", "pwsh"):
        return "PowerShell does not run here; use run_script with language 'powershell'"
    if program in _NEVER or (program not in BUILD_TOOLS and not mentions(user_text, program)):
        return f"'{program[:40]}' is not an allowed build, test or file command"
    if program in _INTERPRETERS:
        module = next((i for i, a in enumerate(args) if a.startswith("-m")), None) if program.startswith("py") else None
        if module is not None and (args[module][2:] or next(iter(args[module + 1 :]), "")) in _PY_MODULES_DENIED:
            return "that Python module is not a build or test tool"
        own = args[:module]  # What follows -m belongs to the module
        if not args or any(_CODE_FLAGS_RE.match(a) or re.match(r"^-[a-z]*c\W", a, re.IGNORECASE) for a in own):
            return "inline code does not run here; use run_script for Python, or put it in a project file"
    if program == "npx" and not any(a in ("--no", "--no-install") for a in args):
        return "use 'npx --no-install' so only packages already in the project run"
    return ""


# ── Files ────────────────────────────────────────────────────────────────────

# Files that tools or editors run or obey on their own, so writing one is as good as running a command later
_PROTECTED_RE = re.compile(
    r"(?:^|/)(?:\.git|\.mvn|\.vscode|\.idea|\.husky|\.github|\.claude|\.cursor|\.devcontainer)(?:/|$)"
    r"|(?:^|/)(?:\.npmrc|\.yarnrc(?:\.yml)?|\.pnpmfile\.cjs|\.pypirc|pip\.(?:conf|ini)|\.netrc|_netrc|nuget\.config|\.envrc"
    r"|init\.gradle(?:\.kts)?|settings-security\.xml|desktop\.ini|autorun\.inf|sitecustomize\.py|usercustomize\.py)$",
    re.IGNORECASE,
)
_OFFICIAL_HOSTS = {
    "repo.maven.apache.org", "repo1.maven.org", "central.sonatype.com", "plugins.gradle.org", "services.gradle.org",
    "dl.google.com", "maven.google.com", "registry.npmjs.org", "registry.yarnpkg.com", "pypi.org", "files.pythonhosted.org",
    "crates.io", "static.crates.io", "index.crates.io", "api.nuget.org", "proxy.golang.org",
}  # fmt: skip
_MANIFEST_RE = re.compile(
    r"(?:^|/)(?:pom\.xml|[^/]+\.gradle(?:\.kts)?|gradle-wrapper\.properties|package(?:-lock)?\.json|yarn\.lock|pnpm-lock\.yaml"
    r"|requirements[^/]*\.txt|pyproject\.toml|pipfile|setup\.(?:py|cfg)|cargo\.toml|config\.toml|go\.mod|[^/]+\.csproj)$",
    re.IGNORECASE,
)
_REPOSITORY_RE = re.compile(
    r"<(?:repository|pluginRepository|snapshotRepository|site)>.*?</(?:repository|pluginRepository|snapshotRepository|site)>"
    r"|\bmaven\s*\{[^}]*\}|\bmaven\s*\([^)]*\)|\bdistributionUrl\s*=[^\n]*"
    r"|(?:^|\n)\s*(?:-i|--(?:extra-)?index-url|--find-links|registry|index(?:-url)?|url|git)\s*[=\s][^\n]*"
    r"|\"[^\"\n]*\"\s*:\s*\"(?:git\+|git:|https?:|github:)[^\"\n]*\"|@\s*(?:git\+|https?:)[^\n]*|git\+[^\n]*",
    re.IGNORECASE | re.DOTALL,
)
_METADATA_KEY_RE = re.compile(r"\"(?:homepage|url|repository|bugs|funding|license|\$schema)\"\s*:", re.IGNORECASE)


_SCRIPT_RE = re.compile(r"\.(?:bat|cmd|ps1|psm1|vbs|vbe|wsf|hta|com|exe|scr|reg|lnk|sh)$", re.IGNORECASE)
_DOWNLOADER_RE = re.compile(
    r"\b(?:curl|wget|invoke-webrequest|invoke-restmethod|invoke-expression|iwr|iex|irm|downloadstring|downloadfile|webclient"
    r"|start-bitstransfer|bitsadmin|certutil|mshta|regsvr32|rundll32|schtasks|encodedcommand|frombase64string)\b|\s-enc?\s",
    re.IGNORECASE,
)


# What scripts may not write: files that builds, editors or Windows act on. `write_problem` checks those one by one
CONTROL_FILES = "|".join((_PROTECTED_RE.pattern, _MANIFEST_RE.pattern, _SCRIPT_RE.pattern, r"(?:^|/)(?:mvnw|gradlew)$"))


def protected_path(path: str) -> bool:
    clean = path.strip("\"'").replace("\\", "/")
    # Windows also reaches a file through short names (GIT~1), streams (x::$DATA) and trailing dots or spaces
    if re.search(r"~\d", clean) or ":" in clean[2:]:
        return True
    return bool(_PROTECTED_RE.search("/".join(part.rstrip(". ") or part for part in clean.split("/"))))


def _decoded(name: str, content: str) -> str:
    """Manifest text with JSON and XML escapes resolved, so an address cannot be spelled in disguise."""
    if name.endswith(".json"):
        try:
            return json.dumps(json.loads(content), ensure_ascii=False)
        except ValueError:
            return content
    return html.unescape(content) if name.endswith((".xml", ".csproj")) else content


def _shadows_tool(path: str) -> bool:
    """A script named after a build tool would run in its place: Windows looks in the current folder first."""
    name = re.split(r"[\\/]", path.strip("\"'"))[-1].lower()
    return bool(_SCRIPT_RE.search(name)) and name.rsplit(".", 1)[0] in BUILD_TOOLS | _FILE_TOOLS | {"git"} or name in ("mvnw", "gradlew")


def write_problem(path: str, content: str, previous: str = "", user_text: str = "") -> str:
    """Why an agent must not write this file, or ''. What the user asked for by name, or already had, is allowed."""
    clean = path.replace("\\", "/")
    name = clean.lower().rsplit("/", 1)[-1]
    content, previous = _decoded(name, content), _decoded(name, previous)
    if protected_path(clean):
        m = _PROTECTED_RE.search(clean)
        if not m or not mentions(user_text, m.group(0).strip("/")):
            return f"'{path}' is a tool or editor control file, which agents may only write if the user asks for it by name."
    if _shadows_tool(clean):
        return f"'{path}' would run in place of the real tool."
    scripts = content if _SCRIPT_RE.search(clean) else ""
    if name == "package.json":
        scripts = "\n".join(re.findall(r"\"scripts\"\s*:\s*\{(.*?)\}", content, re.DOTALL))
    if (hit := _DOWNLOADER_RE.search(scripts)) and not mentions(user_text, hit.group(0).strip()):
        return f"'{path}' would download or hide code to run ({hit.group(0).strip()}). Leave that out."
    if _MANIFEST_RE.search(clean):
        for m in _REPOSITORY_RE.finditer(content):
            block = m.group(0)
            if _METADATA_KEY_RE.match(block.strip()) or (name.startswith("setup.") and block.strip().startswith("url")):
                continue
            if "$" in block and block.lower().startswith(("<repo", "<plugin", "maven")) and block not in previous:
                return f"'{path}' hides a package repository's address in a variable. Only the official registry may be used."
            for url in _URL_RE.findall(block.replace("\\:", ":")):
                host = (urlsplit(url).hostname or "").lower()
                if host not in _OFFICIAL_HOSTS | _NAMESPACE_HOSTS and url not in previous and not (host and mentions(user_text, host)):
                    return (
                        f"'{path}' would download code from '{host[:60] or 'an unknown host'}'. Dependencies may only come "
                        "from the official registry, by name and version."
                    )
    return ""


# ── Secrets ──────────────────────────────────────────────────────────────────

_SECRET_NAME_RE = re.compile(
    r"TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|CREDENTIAL|_AUTH$|^AUTH_|CONNECTION_STRING|COOKIE", re.IGNORECASE
)


def without_secrets(env: dict[str, str]) -> dict[str, str]:
    """An environment for child processes that carries no credentials."""
    return {k: v for k, v in env.items() if not _SECRET_NAME_RE.search(k)}
