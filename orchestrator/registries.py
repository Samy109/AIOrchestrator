"""Package versions from the official registries.

Only names, version numbers and dates are taken from a reply, each checked against a strict pattern.
Descriptions, READMEs and links, where a stranger could plant text, are never read.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import quote

import httpx

_MAX_REPLY_BYTES = 60_000_000
_VERSION_RE = re.compile(r"v?[0-9][0-9A-Za-z.+_-]{0,50}")
_PRERELEASE_RE = re.compile(
    r"alpha|beta|snapshot|preview|canary|nightly|experimental|next|dev|(?:^|[._+-])(?:rc|cr|pre|ea|m)[._-]?\d*(?:$|[._+-])|\d(?:a|b|rc)\d+",
    re.IGNORECASE,
)


class LookupFailed(Exception):
    """A lookup that could not be completed. The message is safe to show to an agent."""


async def _get(http: httpx.AsyncClient, url: str, name: str) -> bytes:
    body = bytearray()
    async with http.stream("GET", url) as resp:
        if resp.status_code == 404:
            raise LookupFailed(f"'{name}' does not exist in that registry. Check the exact name; do not guess a similar one.")
        if resp.status_code != 200:
            raise LookupFailed(f"The registry answered with status {resp.status_code}.")
        async for chunk in resp.aiter_bytes():
            body += chunk
            if len(body) > _MAX_REPLY_BYTES:
                raise LookupFailed("The registry sent more data than expected.")
    return bytes(body)


def _json(raw: bytes) -> dict:
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise LookupFailed("The registry sent an unreadable reply.") from exc
    if not isinstance(data, dict):
        raise LookupFailed("The registry sent an unexpected reply.")
    return data


def _date(value: object) -> Optional[datetime]:
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", re.split(r"[+-]", version)[0])[:5])


def _summary(name: str, versions: list[str], first: Optional[datetime], updated: Optional[datetime], extra: str = "") -> str:
    if not versions:
        raise LookupFailed(f"'{name}' has no usable versions.")
    stable = [v for v in versions if not _PRERELEASE_RE.search(v)]
    usable = (stable or versions)[::-1]
    recent = usable[:4]
    majors: dict[int, str] = {}  # Newest release of each, so a runtime or framework can be matched
    for v in usable:
        majors.setdefault((_version_key(v) or (0,))[0], v)
    older = [v for v in majors.values() if v not in recent][:8]
    lines = [f"{name}: latest {'stable version' if stable else 'version (pre-release only)'} is {recent[0]}"]
    if len(recent) > 1:
        lines.append(f"Earlier: {', '.join(recent[1:])}")
    if older:
        lines.append(f"Newest of older major versions: {', '.join(older)}")
    if updated:
        lines.append(f"Last updated: {updated:%Y-%m-%d}")
    if first:
        lines.append(f"First published: {first:%Y-%m-%d}")
    if extra:
        lines.append(extra)
    if len(versions) < 3 or (first and (datetime.now(timezone.utc) - first).days < 90):
        lines.append(
            "WARNING: this package is very new or has few releases. Use it only if the user named it; "
            "otherwise pick an established one."
        )
    return "\n".join(lines)


def _maven_base(group: str, artifact: str) -> str:
    return f"https://repo1.maven.org/maven2/{group.replace('.', '/')}/{artifact}"


async def _maven(http: httpx.AsyncClient, name: str) -> str:
    parts = name.split(":")
    if len(name) > 200 or len(parts) not in (2, 3) or not all(re.fullmatch(r"[\w-]+(?:\.[\w-]+)*", p, re.ASCII) for p in parts):
        raise LookupFailed(f"'{name[:80]}' is not a Maven name. Write it as group:artifact.")
    if len(parts) == 3 and _VERSION_RE.fullmatch(parts[2]):
        parts.pop()  # group:artifact:version
    if len(parts) == 3:  # A group split in two, e.g. org.knowm:xchart:xchart
        parts = [f"{parts[0]}.{parts[1]}", parts[2]]
    group, artifact = parts
    name, base = f"{group}:{artifact}", _maven_base(group, artifact)
    try:
        text = (await _get(http, f"{base}/maven-metadata.xml", name)).decode("utf-8", errors="replace")
    except LookupFailed as exc:
        # Many projects repeat the artifact in the group. Staying inside the same group keeps the publisher the same.
        if (await http.head(f"{_maven_base(f'{group}.{artifact}', artifact)}/maven-metadata.xml")).status_code == 200:
            raise LookupFailed(f"'{name}' does not exist, but '{group}.{artifact}:{artifact}' does. Look that one up.") from exc
        raise
    versions = sorted(
        {v for v in re.findall(r"<version>([^<]{1,60})</version>", text) if _VERSION_RE.fullmatch(v)}, key=_version_key
    )
    stamp = re.search(r"<lastUpdated>(\d{4})(\d\d)(\d\d)", text)
    first = None
    if versions:
        head = await http.head(f"{base}/{versions[0]}/{artifact}-{versions[0]}.pom")
        if head.status_code == 200 and "last-modified" in head.headers:
            try:
                first = parsedate_to_datetime(head.headers["last-modified"])
            except ValueError:
                pass
    return _summary(name, versions, first, _date("-".join(stamp.groups())) if stamp else None)


async def _npm(http: httpx.AsyncClient, name: str) -> str:
    if not re.fullmatch(r"(?:@[a-z0-9][a-z0-9._-]{0,100}/)?[a-z0-9][a-z0-9._-]{0,120}", name):
        raise LookupFailed("npm names look like 'name' or '@scope/name'.")
    data = _json(await _get(http, f"https://registry.npmjs.org/{quote(name, safe='@')}", name))
    times = data.get("time") or {}
    versions = sorted((v for v in data.get("versions") or {} if _VERSION_RE.fullmatch(v)), key=_version_key)
    latest = str((data.get("dist-tags") or {}).get("latest") or "")
    if latest in versions:  # Releases for older lines can be newer than `latest`, and betas can sort above it
        versions = [v for v in versions if v != latest and _version_key(v) <= _version_key(latest)] + [latest]
    return _summary(name, versions, _date(times.get("created")), _date(times.get("modified")))


async def _pypi(http: httpx.AsyncClient, name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", name):
        raise LookupFailed("PyPI names have only letters, digits, '-', '_' and '.'.")
    data = _json(await _get(http, f"https://pypi.org/pypi/{re.sub(r'[-_.]+', '-', name).lower()}/json", name))
    releases = {
        v: files
        for v, files in (data.get("releases") or {}).items()
        if files and _VERSION_RE.fullmatch(v) and not all(f.get("yanked") for f in files)
    }
    dates = sorted(d for files in releases.values() for f in files if (d := _date(f.get("upload_time_iso_8601"))))
    needs = str((data.get("info") or {}).get("requires_python") or "")
    extra = f"Needs Python {needs}" if re.fullmatch(r"[0-9<>=!~.,* ]{1,40}", needs) else ""
    versions = sorted(releases, key=_version_key)
    return _summary(name, versions, dates[0] if dates else None, dates[-1] if dates else None, extra)


REGISTRIES = {"maven": _maven, "npm": _npm, "pypi": _pypi}
