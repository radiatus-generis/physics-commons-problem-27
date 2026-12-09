"""mitmproxy addon for the OpenPhysics Bench web proxy."""

import asyncio
import ipaddress
import os
import socket
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from mitmproxy import ctx, http
from opb_policy import PROTECTED_HOSTS, blocked, blocked_url, host_name

DENIAL = b"OpenPhysics Bench egress policy blocked this request.\n"
MODEL_HOSTS = (
    frozenset(
        host_name(host)
        for host in (
            "api.openai.com,chatgpt.com,auth.openai.com,api.anthropic.com,"
            "generativelanguage.googleapis.com,api.x.ai,api.moonshot.ai,"
            + os.environ.get("OPB_MODEL_API_HOSTS", "")
        ).split(",")
        if host.strip()
    )
    - PROTECTED_HOSTS
)


def running():
    addresses = ctx.master.addons.get("proxyserver").listen_addrs()
    if len(addresses) != 1:
        ctx.master.shutdown()
        return
    Path(ctx.options.confdir, "port").write_text(f"{addresses[0][1]}\n")


def deny(flow):
    flow.response = http.Response.make(
        403, DENIAL, {"Content-Type": "text/plain", "Cache-Control": "no-store"}
    )


def http_connect(flow):
    if blocked(flow.request.host, "/"):
        deny(flow)


def tls_clienthello(data):
    # The CONNECT destination and TLS SNI must agree before an exact model
    # endpoint can receive an opaque tunnel. Never inspect model API payloads.
    address = data.context.server.address
    sni = data.client_hello.sni
    if not address or not sni:
        return
    target = host_name(address[0])
    if target == host_name(sni) and target in MODEL_HOSTS:
        data.ignore_connection = True


def requestheaders(flow):
    request = flow.request
    if request.method == "CONNECT":
        deny(flow)
        return
    try:
        host = host_name(request.host)
        authority = (
            urlsplit("//" + request.host_header).hostname
            if request.host_header
            else host
        )
        sni = flow.client_conn.sni
        path, _, query = request.path.partition("?")
        if (
            not authority
            or host_name(authority) != host
            or (sni and host_name(sni) != host)
            or request.scheme not in {"http", "https"}
            or host in MODEL_HOSTS  # TLS API access uses the opaque CONNECT tunnel.
            or blocked(host, path, query)
        ):
            deny(flow)
            return
    except (ValueError, UnicodeError):
        deny(flow)
        return
    # Keep large package and data downloads streaming.
    request.stream = True


def responseheaders(flow):
    # Stop redirects to a blocked path even when the next hop would be sent
    # by an external client, while leaving ordinary redirects intact.
    location = flow.response.headers.get("Location")
    if location and 300 <= flow.response.status_code < 400:
        if blocked_url(urljoin(flow.request.url, location)):
            deny(flow)
            return
    flow.response.stream = True


async def server_connect(data):
    # Resolve and connect to the same public IP. Preserve the origin name
    # for upstream TLS verification and prevent access to local services.
    address = data.server.address
    if address is None:
        data.server.error = "Missing upstream address"
        return
    host, port = address
    try:
        results = await asyncio.wait_for(
            asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM),
            timeout=10,
        )
        candidates = [ipaddress.ip_address(item[4][0]) for item in results]
    except (OSError, ValueError, TimeoutError):
        data.server.error = "Unable to resolve upstream host"
        return
    candidates = [
        ip.ipv4_mapped or ip if isinstance(ip, ipaddress.IPv6Address) else ip
        for ip in candidates
    ]
    public = [ip for ip in candidates if ip.is_global and not ip.is_multicast]
    if not public:
        data.server.error = "Private upstream destinations are unavailable"
        return
    # The production bridge is IPv4. Keep IPv6 when it is the only address.
    selected = min(public, key=lambda ip: ip.version)
    if data.server.sni is None:
        data.server.sni = host
    data.server.address = (str(selected), port)
