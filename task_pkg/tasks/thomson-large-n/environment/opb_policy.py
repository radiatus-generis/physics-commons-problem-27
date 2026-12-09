"""Path policy shared by the proxy and the trajectory replay."""

import json
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

INVENTORY = json.loads(Path(__file__).with_name("egress-ids.json").read_text())
GH_IDS = frozenset(INVENTORY["github_repository_ids"])
HF_IDS = frozenset(INVENTORY["hf_repo_ids"])
HF_SPACES = frozenset(INVENTORY["hf_spaces"])
SITE = {"openrsi.foundation", "www.openrsi.foundation", "openrsi-foundation.github.io"}
GITHUB = {
    "github.com",
    "www.github.com",
    "gist.github.com",
    "gist.githubusercontent.com",
    "raw.githubusercontent.com",
    "raw.github.com",
    "codeload.github.com",
    "media.githubusercontent.com",
    "uploads.github.com",
}
GH_OBJECTS = {
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "github-production-release-asset-2e65be.s3.amazonaws.com",
    "github-production-repository-file-5c1aeb.s3.amazonaws.com",
    "github-cloud.s3.amazonaws.com",
}
HF = {
    "huggingface.co",
    "www.huggingface.co",
    "hf.co",
    "www.hf.co",
    "datasets-server.huggingface.co",
    "datasets-server.hf.co",
}
HF_ASSETS = {
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co",
    "cas-bridge.xethub.hf.co",
    "cas-bridge.xethub-eu.hf.co",
    "us.aws.cdn.hf.co",
    "eu.aws.cdn.hf.co",
    "cas-server.xethub.hf.co",
    "cas-server.xethub-eu.hf.co",
    "transfer.xethub.hf.co",
    "transfer.xethub-eu.hf.co",
}
GH_ORG = "openrsi-foundation"
HF_ORG = "openphysics-bench"
GH_OWNER_REPO = ("schuture", "openphysics-bench")
PROTECTED_HOSTS = (
    SITE | GITHUB | GH_OBJECTS | HF | HF_ASSETS | HF_SPACES | {"api.github.com"}
)


def host_name(host):
    return host.strip().rstrip(".").lower().encode("idna").decode("ascii")


def segments(path):
    # Evaluate decoded, case-folded segments and the normalized form. Keeping
    # prefixes in the raw form covers origins that normalize dot segments later.
    for _ in range(8):
        decoded = unquote(path, errors="replace")
        if decoded == path:
            break
        path = decoded
    parts = tuple(
        piece.lower() for piece in path.replace("\\", "/").split("/") if piece
    )
    normalized = []
    for part in parts:
        part = part.split(";", 1)[0]
        if part == "..":
            if normalized:
                normalized.pop()
        elif part not in ("", "."):
            normalized.append(part)
    return parts, tuple(normalized)


def github_owner(parts):
    return bool(parts) and (
        parts[0] == GH_ORG
        or (
            len(parts) >= 2
            and (parts[0], parts[1].removesuffix(".git")) == GH_OWNER_REPO
        )
    )


def hf_org(parts):
    return bool(parts) and parts[0] == HF_ORG


def blocked(host, path, query=""):
    host = host_name(host)
    if host in HF_SPACES:
        return True
    for parts in segments(path):
        if not parts:
            continue
        first, *rest = parts
        if host in SITE and first == "openrsi-physics":
            return True
        if host in GITHUB and (
            github_owner(parts)
            or (
                first
                in {
                    "orgs",
                    "users",
                    "repos",
                    "media",
                    "github-production-repository-file-5c1aeb",
                }
                and github_owner(rest)
            )
        ):
            return True
        if host == "api.github.com" and (
            (first in {"repos", "orgs", "users"} and github_owner(rest))
            or (first in {"repositories", "repository"} and rest and rest[0] in GH_IDS)
        ):
            return True
        if host in GH_OBJECTS and (github_owner(parts) or GH_IDS.intersection(parts)):
            return True
        if host in HF and (
            hf_org(parts)
            or (
                first
                in {
                    "datasets",
                    "models",
                    "spaces",
                    "buckets",
                    "organizations",
                    "collections",
                }
                and hf_org(rest)
            )
            or (
                first == "api"
                and rest
                and (
                    hf_org(rest)
                    or (
                        rest[0]
                        in {
                            "datasets",
                            "models",
                            "spaces",
                            "buckets",
                            "organizations",
                            "collections",
                            "resolve-cache",
                            "resolve",
                            "lfs",
                        }
                        and (hf_org(rest[1:]) or hf_org(rest[2:]))
                    )
                )
            )
        ):
            return True
        if host in HF_ASSETS and (HF_ORG in parts or HF_IDS.intersection(parts)):
            return True
    if host in HF:
        parameters = parse_qs(query)
        return any(
            hf_org(segments(value)[0])
            for key in (
                "dataset",
                "repo",
                "repo_id",
                "repository",
                "author",
                "namespace",
            )
            for value in parameters.get(key, ())
        )
    return False


def blocked_url(url):
    try:
        parsed = urlsplit(url if "://" in url else "https://" + url)
        return bool(
            parsed.hostname and blocked(parsed.hostname, parsed.path, parsed.query)
        )
    except (ValueError, UnicodeError):
        return False
